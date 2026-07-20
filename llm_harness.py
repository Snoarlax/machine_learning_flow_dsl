"""
llm_harness.py

A human-in-the-loop harness that operationalises the workflow documented in
docs/CURSOR.md: turn a natural-language goal into a validated
`examples/<slug>_workflow.yaml` for dsl_runner.py, using a *local* Ollama
model to make the judgment calls (query, dataset choice, feature choice)
that CURSOR.md otherwise asks a human/AI coding agent to make by hand.

Pipeline (mirrors CURSOR.md's stages 0-5):

    goal (NL)
      │  plan_goal()        -> category + query + slug            (LLM)
      ▼
    dataset_discovery.py index    -> fetch + score + embed candidates
      │
      ▼
    dataset_discovery.py search --json -> ranked candidates
      │  choose_dataset()   -> pick one, from the list only        (LLM)
      ▼
    dataset_discovery.py inspect --json -> schema + example CSV
      │  choose_features()  -> input/output features + splits      (LLM)
      ▼
    render_workflow_yaml() -> examples/<slug>_workflow.yaml
      │
      ▼
    dsl_runner.py --dry-run  -> on [error], feed it back and ask the
      │                          LLM to repair the YAML (bounded retries)
      ▼
    optional real run (asks for confirmation unless --yes)

At each checkpoint the harness prints the LLM's decision and asks the human
to accept, redo with feedback, or abort - nothing trains without a human
saying so. Talks to Ollama over its local HTTP API only (stdlib `urllib`,
no extra dependency), so any model you've already `ollama pull`ed works.

Usage:
    uv run llm_harness.py "map a grocery store item to its expected price in the UK"
    uv run llm_harness.py "classify network traffic as malicious or benign" \\
        --model qwen2.5:14b --category tabular-classification --yes --run
"""

import argparse
import json
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent
DISCOVERY = REPO_ROOT / "dataset_discovery.py"
RUNNER = REPO_ROOT / "dsl_runner.py"
EXAMPLES_DIR = REPO_ROOT / "examples"

sys.path.insert(0, str(REPO_ROOT))
from dataset_discovery import _safe_stem  # noqa: E402  (stdlib-only at import time)

_TTY = sys.stdout.isatty()
_C = {
    "red": "\033[0;31m", "green": "\033[0;32m", "yellow": "\033[0;33m",
    "blue": "\033[0;34m", "cyan": "\033[0;36m", "bold": "\033[1m", "reset": "\033[0m",
} if _TTY else {k: "" for k in ("red", "green", "yellow", "blue", "cyan", "bold", "reset")}


def log_info(msg): print(f"{_C['blue']}[info]{_C['reset']} {msg}")
def log_ok(msg):   print(f"{_C['green']}[ok]{_C['reset']} {msg}")
def log_warn(msg): print(f"{_C['yellow']}[warn]{_C['reset']} {msg}")
def log_err(msg):  print(f"{_C['red']}[error]{_C['reset']} {msg}", file=sys.stderr)
def log_llm(msg):  print(f"{_C['cyan']}[llm]{_C['reset']} {msg}")


# ---------------------------------------------------------------
# Ollama client - stdlib HTTP only, so this needs nothing beyond a running
# `ollama serve` (or the Ollama desktop app) on the configured host.
# ---------------------------------------------------------------
class OllamaError(RuntimeError):
    pass


class Ollama:
    def __init__(self, host, model, temperature=0.2, num_ctx=None,
                 num_predict=4096, stall_timeout=120):
        self.host = host.rstrip("/")
        self.model = model
        self.temperature = temperature
        self.num_ctx = num_ctx
        # num_predict caps how many tokens a single call may emit: a bounded
        # backstop against a model that gets stuck generating (e.g. never closes
        # the JSON object under `format: json`) and pins the GPU for minutes.
        self.num_predict = num_predict
        # Per-read inactivity timeout: because we stream token-by-token, this
        # fires when *no* output has arrived for this long - a true stall -
        # rather than after a fixed total budget a slow-but-alive model would trip.
        self.stall_timeout = stall_timeout

    def list_models(self):
        try:
            data = self._post_get("/api/tags")
        except OllamaError:
            raise
        return [m["name"] for m in data.get("models", [])]

    def _post_get(self, path, timeout=30):
        req = urllib.request.Request(f"{self.host}{path}", method="GET")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.URLError as e:
            raise OllamaError(
                f"could not reach Ollama at {self.host} ({e}). "
                f"Is `ollama serve` running?") from e

    def _chat_stream(self, messages):
        """One streaming /api/chat turn. Returns the full assistant content.
        Streaming buys two things over stream=False: a live heartbeat so the
        human can tell the model is working rather than hung, and a per-token
        read timeout that distinguishes a genuine stall from slow-but-alive
        generation. Raises OllamaError on transport failure or a stall."""
        payload = {
            "model": self.model,
            "messages": messages,
            "format": "json",
            "stream": True,
            "options": {"temperature": self.temperature, "num_predict": self.num_predict},
        }
        if self.num_ctx:
            payload["options"]["num_ctx"] = self.num_ctx
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.host}/api/chat", data=data,
            headers={"Content-Type": "application/json"}, method="POST")

        parts, started, last_beat = [], False, 0.0
        try:
            with urllib.request.urlopen(req, timeout=self.stall_timeout) as resp:
                for raw in resp:                       # newline-delimited JSON
                    raw = raw.strip()
                    if not raw:
                        continue
                    obj = json.loads(raw)
                    if "error" in obj:
                        if started:
                            sys.stderr.write("\n")
                        raise OllamaError(f"Ollama returned an error: {obj['error']}")
                    chunk = obj.get("message", {}).get("content", "")
                    if chunk:
                        if not started:
                            sys.stderr.write(f"{_C['cyan']}[llm]{_C['reset']} generating")
                            started = True
                        parts.append(chunk)
                        now = time.monotonic()
                        if now - last_beat >= 1.0:      # at most one dot/second
                            sys.stderr.write("."); sys.stderr.flush()
                            last_beat = now
                    if obj.get("done"):
                        break
        except (TimeoutError, urllib.error.URLError) as e:
            if started:
                sys.stderr.write("\n")
            reason = getattr(e, "reason", e)
            raise OllamaError(
                f"lost contact with Ollama at {self.host} after {self.stall_timeout}s "
                f"of silence ({reason}). The model {self.model!r} may be stuck or too "
                f"slow, or `ollama serve` may be down.") from e
        if started:
            sys.stderr.write("\n"); sys.stderr.flush()
        return "".join(parts)

    def chat_json(self, system, user, retries=3):
        """Chat completion constrained to JSON output. Returns a parsed dict.
        Ollama's `format: json` keeps most models honest; small/instruction-
        weak local models sometimes still wrap the object in prose or a code
        fence, so this also falls back to extracting the outermost {...}."""
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": user}]
        last_err = None
        for attempt in range(1, retries + 1):
            content = self._chat_stream(messages)
            try:
                return _extract_json(content)
            except ValueError as e:
                last_err = e
                messages.append({"role": "assistant", "content": content})
                messages.append({"role": "user", "content":
                                  "That was not valid JSON. Reply with ONLY the "
                                  "JSON object, no prose, no markdown fences."})
        raise OllamaError(f"model never returned valid JSON after {retries} "
                           f"attempts ({last_err})")


def _extract_json(text):
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if fenced:
        try:
            return json.loads(fenced.group(1).strip())
        except json.JSONDecodeError:
            pass
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            return json.loads(text[start:end + 1])
        except json.JSONDecodeError:
            pass
    raise ValueError(f"no valid JSON found in model output: {text[:200]!r}")


def _loads_json_output(text):
    """Parse the JSON payload of a `--json` subprocess, tolerating a stray log
    preamble. dataset_discovery.py now sends diagnostics to stderr, so stdout is
    normally pure JSON; this stays defensive against libraries that print to
    stdout (progress bars, HF warnings) by falling back to the outermost
    array/object. Unlike _extract_json, this handles a top-level JSON array."""
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    # Fallback: scan for the line where the JSON value actually begins and let
    # raw_decode consume just that value, ignoring any trailing library chatter
    # (progress bars, HF warnings). Line-by-line rather than find('[') because a
    # log preamble like "[warn] ..." itself starts with a bracket.
    decoder = json.JSONDecoder()
    lines = text.splitlines()
    for i in range(len(lines)):
        candidate = "\n".join(lines[i:]).lstrip()
        if not candidate or candidate[0] not in "[{":
            continue
        try:
            obj, _ = decoder.raw_decode(candidate)
            return obj
        except json.JSONDecodeError:
            continue
    raise ValueError(f"no valid JSON payload in output: {text[:200]!r}")


# ---------------------------------------------------------------
# Subprocess helpers - shell out to the existing tools rather than
# reimplementing their logic, streaming output live for the human to watch.
# ---------------------------------------------------------------
def run_cmd(cmd, cwd=REPO_ROOT, capture=False):
    log_info(f"$ {' '.join(cmd)}")
    if capture:
        # Capture quietly. Captured stdout is a payload the caller parses (JSON),
        # not something worth dumping at the human; its stderr is subprocess
        # chatter (model-loading bars, HF warnings). Surface stderr only when the
        # command actually failed, so a broken step is still diagnosable.
        proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
        if proc.returncode != 0 and proc.stderr:
            print(proc.stderr, file=sys.stderr, end="" if proc.stderr.endswith("\n") else "\n")
        return proc.returncode, proc.stdout, proc.stderr
    proc = subprocess.run(cmd, cwd=cwd)
    return proc.returncode, "", ""


def discovery_cmd(*args, store=None):
    cmd = [sys.executable, str(DISCOVERY)]
    if store:
        cmd += ["--store", store]
    cmd += list(args)
    return cmd


# ---------------------------------------------------------------
# Human checkpoints - accept / redo-with-feedback / abort.
# ---------------------------------------------------------------
class Aborted(Exception):
    pass


def checkpoint(prompt, auto_yes):
    """Returns (accepted: bool, feedback: str|None)."""
    if auto_yes:
        return True, None
    while True:
        choice = input(f"{prompt} [Y]es / [r]edo with feedback / [a]bort: ").strip().lower()
        if choice in ("", "y", "yes"):
            return True, None
        if choice in ("r", "redo"):
            fb = input("Feedback for the model: ").strip()
            return False, fb or "Try a different option."
        if choice in ("a", "abort"):
            raise Aborted()
        print("please answer y / r / a")


# ---------------------------------------------------------------
# Stage 0/1 - goal -> category/query, then run `index`
# ---------------------------------------------------------------
PLAN_SYSTEM = """You turn a plain-English machine-learning goal into search \
parameters for a dataset discovery tool over the Hugging Face Hub. \
Reply with ONLY a JSON object: \
{"slug": "short_snake_case_name", "category": "hf-task-category", \
"query": "free text search string", "task_type": "regression|classification|other", \
"metrics": ["ludwig_metric_name", ...]}. \
`category` must be a real Hugging Face task_categories tag such as \
tabular-classification, tabular-regression, text-classification, \
token-classification, question-answering, summarization, image-classification, \
image-segmentation, object-detection, audio-classification, time-series-forecasting. \
`metrics` must be valid Ludwig metric names for the output type - e.g. \
["mean_squared_error","mean_absolute_error","r2"] for regression, \
["accuracy","roc_auc"] for binary/category classification. Never invent a metric \
that doesn't fit the task type."""


def plan_goal(llm, goal, feedback=None):
    user = f"Goal: {goal}"
    if feedback:
        user += f"\n\nThe human rejected the previous plan and said: {feedback}"
    plan = llm.chat_json(PLAN_SYSTEM, user)
    for key in ("slug", "category", "query", "task_type"):
        if not plan.get(key):
            raise OllamaError(f"planning step: model response missing '{key}': {plan}")
    plan["slug"] = re.sub(r"[^a-z0-9_]+", "_", plan["slug"].lower()).strip("_") or "workflow"
    plan.setdefault("metrics", [])
    return plan


def run_index(plan, store, limit):
    cmd = discovery_cmd("index", "--category", plan["category"], "--query", plan["query"],
                         "--limit", str(limit), store=store)
    rc, _, _ = run_cmd(cmd)
    if rc != 0:
        raise RuntimeError(f"`dataset_discovery.py index` exited {rc}")


# ---------------------------------------------------------------
# Stage 2 - search --json, then let the LLM pick from that exact list
# ---------------------------------------------------------------
CHOOSE_DATASET_SYSTEM = """You choose the single best dataset for a machine \
learning goal from a JSON list of candidates already ranked by a hybrid \
relevance+quality score. Prefer datasets with "runner_ready": true (a direct \
CSV the training pipeline can actually download); only pick a non-runner-ready \
one if nothing runner-ready is relevant. Prefer higher scores, real \
descriptions, and non-trivial downloads/likes over near-duplicates. If NONE of \
the candidates are genuinely relevant to the goal, do not force a pick - reply \
with {"dataset_id": null, "reason": "why none fit"}. Otherwise reply with ONLY a \
JSON object: {"dataset_id": "<exact id from the list>", "reason": "..."}."""


def search_candidates(plan, store, limit):
    def _search(runner_ready):
        cmd = discovery_cmd("search", plan["query"], "--category", plan["category"],
                             "--limit", str(limit), "--json", store=store)
        if runner_ready:
            cmd.insert(cmd.index("--json"), "--runner-ready")
        rc, out, _ = run_cmd(cmd, capture=True)
        if rc != 0:
            raise RuntimeError(f"`dataset_discovery.py search` exited {rc}")
        try:
            return _loads_json_output(out)
        except ValueError as e:
            # An empty result is a clean `[]`; reaching here means the tool
            # emitted something unparseable - surface it instead of masquerading
            # as "no datasets found", which sends debugging down the wrong path.
            raise RuntimeError(
                f"could not parse `dataset_discovery.py search --json` output: {e}") from e

    hits = _search(runner_ready=True)
    if not hits:
        log_warn("no runner-ready candidates; widening to all candidates")
        hits = _search(runner_ready=False)
    return hits


class NoRelevantDataset(RuntimeError):
    """Raised when no candidate clears the relevance gate (or the model declines),
    so the workflow doesn't train on an off-topic dataset."""


def choose_dataset(llm, goal, plan, candidates, feedback=None, min_score=0.45):
    if not candidates:
        raise RuntimeError("no candidates to choose from - try a different --category/query")
    # Relevance gate: don't force a pick when nothing is genuinely on-topic.
    best_sim = max((float(c.get("sim") or 0.0) for c in candidates), default=0.0)
    if best_sim < min_score:
        raise NoRelevantDataset(
            f"no candidate clears the relevance floor (best sim={best_sim:.2f} < "
            f"{min_score:.2f}); top is {candidates[0]['id']!r}. Refine the query/"
            f"category, widen the search, or supply your own dataset.")
    user = (f"Goal: {goal}\nTask type: {plan['task_type']}\n\n"
            f"Candidates (JSON):\n{json.dumps(candidates, indent=2)}")
    if feedback:
        user += f"\n\nThe human rejected the previous choice and said: {feedback}"
    choice = llm.chat_json(CHOOSE_DATASET_SYSTEM, user)
    ids = {c["id"] for c in candidates}
    if not choice.get("dataset_id"):  # model declined
        raise NoRelevantDataset(
            f"the model judged no candidate relevant: {choice.get('reason', '')}")
    if choice.get("dataset_id") not in ids:
        log_warn(f"model picked an id not in the candidate list "
                 f"({choice.get('dataset_id')!r}); falling back to the top-ranked candidate")
        choice = {"dataset_id": candidates[0]["id"], "reason": "top-ranked fallback"}
    return choice


# ---------------------------------------------------------------
# Stage 3 - inspect --json, then let the LLM pick features + splits
# ---------------------------------------------------------------
FEATURES_SYSTEM = """You design the feature list for a Ludwig training config \
from a dataset's inspected schema. Croissant dataType -> Ludwig type: \
float/integer -> number (unless the integer is really an id/label, then \
category); boolean -> binary; low-cardinality/label-like text -> category; \
free-form text -> text; date/datetime -> date; image/audio/video -> the \
matching Ludwig type. Only use columns listed in `record_sets` (these are the \
real data columns; split-indicator and other derived columns have already been \
removed). NEVER put the output target in input_features (that leaks the answer), \
and exclude free-text ids. Pick a `train_file` and \
`test_file` from the dataset's `distribution` filenames (exact match); if only \
one usable file exists, use it for both (optimistic smoke-test eval) - say so \
in `notes`. Reply with ONLY this JSON object: {"input_features": \
[{"name": "...", "type": "..."}], "output_features": [{"name": "...", \
"type": "..."}], "train_file": "...", "test_file": "...", "notes": "..."}."""


def run_inspect(dataset_id, store):
    cmd = discovery_cmd("inspect", dataset_id, "--json", store=store)
    rc, out, _ = run_cmd(cmd, capture=True)
    if rc != 0:
        raise RuntimeError(f"`dataset_discovery.py inspect` exited {rc}")
    try:
        return _loads_json_output(out)
    except ValueError as e:
        raise RuntimeError(
            f"could not parse `dataset_discovery.py inspect --json` output: {e}") from e


def _data_column_record_sets(inspect_report):
    """record_sets carrying real data columns only: drop split-listing record
    sets (is_split) wholesale, and within the rest drop split/derived fields -
    so the LLM never sees a non-column like `plain_text/split` or `split_name`
    as a candidate feature."""
    out = []
    for rs in (inspect_report.get("record_sets") or []):
        if rs.get("is_split"):
            continue
        kept = [f for f in rs.get("fields", []) if f.get("is_data_column", True)]
        if kept:
            out.append({**rs, "fields": kept})
    return out


def choose_features(llm, goal, plan, inspect_report, feedback=None):
    record_sets = _data_column_record_sets(inspect_report)
    data_columns = {f["name"] for rs in record_sets for f in rs["fields"]}
    trimmed = {
        "id": inspect_report.get("id"),
        "description": (inspect_report.get("description") or "")[:1000],
        "runner_ready": inspect_report.get("runner_ready"),
        "distribution": inspect_report.get("distribution"),
        "primary_record_set": inspect_report.get("primary_record_set"),
        "record_sets": record_sets,
    }
    user = (f"Goal: {goal}\nTask type: {plan['task_type']}\n\n"
            f"Inspected dataset (JSON):\n{json.dumps(trimmed, indent=2)}")
    if feedback:
        user += f"\n\nThe human rejected the previous feature choice and said: {feedback}"
    features = llm.chat_json(FEATURES_SYSTEM, user)
    for key in ("input_features", "output_features", "train_file", "test_file"):
        if not features.get(key):
            raise OllamaError(f"feature step: model response missing '{key}': {features}")

    # Every feature must name a real data column - not just any schema field.
    for group in ("input_features", "output_features"):
        bad = [f["name"] for f in features[group] if f["name"] not in data_columns]
        if bad:
            raise OllamaError(f"{group} names not real data columns "
                              f"{sorted(data_columns)}: {bad}")

    # Leakage guard: the output target must never also be an input feature.
    output_names = {f["name"] for f in features["output_features"]}
    leaked = [f for f in features["input_features"] if f["name"] in output_names]
    if leaked:
        log_warn(f"dropping output target(s) from input_features (leakage): "
                 f"{[f['name'] for f in leaked]}")
        features["input_features"] = [f for f in features["input_features"]
                                      if f["name"] not in output_names]
    if not features["input_features"]:
        raise OllamaError("no input_features left after removing the output target; "
                          "the model must pick a real input column")

    valid_files = {Path(d["name"]).name for d in (inspect_report.get("distribution") or [])
                   if d.get("name")}
    for key in ("train_file", "test_file"):
        if valid_files and features[key] not in valid_files:
            raise OllamaError(f"{key} {features[key]!r} not among distribution "
                               f"files {sorted(valid_files)}")
    return features


# ---------------------------------------------------------------
# Stage 4 - render the workflow YAML (keeps CURSOR.md's 6-stage comment
# header convention so the file stays self-documenting either way it's made).
# ---------------------------------------------------------------
def _dump(obj):
    return yaml.safe_dump(obj, sort_keys=False, default_flow_style=False).rstrip("\n")


def render_workflow_yaml(plan, dataset_id, metadata_path, features):
    dataset_block = {
        "format": "croissant",
        "source": metadata_path,
        "splits": {"train": features["train_file"], "test": features["test_file"]},
        "validation_split": 0.1,  # held out from train so early_stop works
        "cache_dir": "./dataset/",
    }
    trainer_block = {"epochs": 20, "batch_size": 64, "learning_rate": 0.001, "early_stop": 5}
    combiner_block = {"type": "concat", "num_fc_layers": 2, "output_size": 64, "dropout": 0.1}
    evaluation_block = {"metrics": plan.get("metrics") or []}
    output_block = {"dir": f"./output/{plan['slug'].replace('_', '-')}", "save_model": True}

    parts = [
        f"name: {plan['slug']}\n",
        "# --- STAGE 1: retrieve (Croissant -> real download) ---------------------",
        "dataset:\n" + _indent(_dump(dataset_block)),
        f"\n# generated by llm_harness.py for dataset {dataset_id!r}\n"
        "# --- STAGE 2: features (chosen by the LLM from the inspected schema) -----",
        "input_features:\n" + _indent(_dump(features["input_features"])),
        "\noutput_features:\n" + _indent(_dump(features["output_features"])),
        "\n# --- STAGE 3: architecture (optional Ludwig block) ----------------------",
        "combiner:\n" + _indent(_dump(combiner_block)),
        "\n# --- STAGE 4: training hyperparameters ----------------------------------",
        "trainer:\n" + _indent(_dump(trainer_block)),
        "\n# --- STAGE 5: evaluate --------------------------------------------------",
        "evaluation:\n" + _indent(_dump(evaluation_block)),
        "\n# --- STAGE 6: outputs ---------------------------------------------------",
        "output:\n" + _indent(_dump(output_block)),
    ]
    if features.get("notes"):
        parts.append(f"\n# notes from the LLM: {features['notes']}")
    return "\n".join(parts) + "\n"


def _indent(block, n=2):
    pad = " " * n
    return "\n".join(pad + line if line else line for line in block.splitlines())


# ---------------------------------------------------------------
# Stage 5 - dry-run, with a bounded LLM repair loop on failure
# ---------------------------------------------------------------
REPAIR_SYSTEM = """You fix a dsl_runner.py workflow YAML file that failed \
validation. You are given the current YAML and the exact [error] output. Fix \
only what's needed to clear the error(s) - keep everything else the same. \
Reply with ONLY a JSON object: {"workflow_yaml": "<the full corrected YAML \
file as a string>"}."""


def dry_run(workflow_path):
    rc, out, err = run_cmd(
        [sys.executable, str(RUNNER), str(workflow_path), "--dry-run"], capture=True)
    return rc, out + err


def validate_with_repair(llm, workflow_path, max_repairs):
    for attempt in range(max_repairs + 1):
        rc, log = dry_run(workflow_path)
        if rc == 0:
            log_ok(f"dry-run clean ({workflow_path.relative_to(REPO_ROOT)})")
            return True
        errors = "\n".join(l for l in log.splitlines() if "[error]" in l) or log.strip()
        if attempt == max_repairs:
            log_err(f"dry-run still failing after {max_repairs} repair attempt(s); giving up:")
            for line in errors.splitlines():
                log_err(f"  {line}")
            return False
        log_warn(f"dry-run failed (attempt {attempt + 1}/{max_repairs + 1}); asking the model to repair it")
        current_yaml = workflow_path.read_text()
        user = f"Current YAML:\n```yaml\n{current_yaml}```\n\ndsl_runner.py --dry-run output:\n{errors}"
        fix = llm.chat_json(REPAIR_SYSTEM, user)
        new_yaml = fix.get("workflow_yaml")
        if not new_yaml:
            log_err("repair step: model response missing 'workflow_yaml'")
            return False
        try:
            yaml.safe_load(new_yaml)
        except yaml.YAMLError as e:
            log_err(f"repair step: model produced invalid YAML: {e}")
            return False
        workflow_path.write_text(new_yaml)
    return False


# ---------------------------------------------------------------
# Main
# ---------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Human-in-the-loop harness: NL goal -> validated dsl_runner "
                    "workflow.yaml, using a local Ollama model.")
    parser.add_argument("goal", nargs="+", help="Natural-language goal, e.g. "
                        "'map a grocery store item to its expected price in the UK'")
    parser.add_argument("--host", default="http://localhost:11434",
                        help="Ollama server URL (default: http://localhost:11434)")
    parser.add_argument("--model", default=None,
                        help="Ollama model tag (e.g. llama3.1, qwen2.5:14b). "
                             "If omitted, auto-picks when exactly one model is installed.")
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--num-ctx", type=int, default=None)
    parser.add_argument("--num-predict", type=int, default=4096,
                        help="Max tokens the model may emit per call - bounds a "
                             "runaway/looping generation (default: 4096)")
    parser.add_argument("--stall-timeout", type=int, default=120,
                        help="Abort a model call if no output arrives for this many "
                             "seconds (default: 120)")
    parser.add_argument("--store", default=str(REPO_ROOT / "dataset"),
                        help="dataset_discovery.py --store dir (default: ./dataset)")
    parser.add_argument("--index-limit", type=int, default=25)
    parser.add_argument("--search-limit", type=int, default=8)
    parser.add_argument("--min-score", type=float, default=0.45,
                        help="Relevance gate: abort if the best candidate's semantic "
                             "similarity is below this (0 disables; default 0.45)")
    parser.add_argument("--max-repair", type=int, default=3,
                        help="Max dry-run repair attempts (default: 3)")
    parser.add_argument("-y", "--yes", action="store_true",
                        help="Accept every LLM decision without asking (non-interactive)")
    parser.add_argument("--run", action="store_true",
                        help="After a clean --dry-run, also do (or offer) a real training run")
    args = parser.parse_args()
    goal = " ".join(args.goal)

    model = args.model
    try:
        probe = Ollama(args.host, model or "")
        installed = probe.list_models()
    except OllamaError as e:
        log_err(str(e))
        return 1
    if not model:
        if len(installed) == 1:
            model = installed[0]
            log_info(f"no --model given; using the only installed model: {model}")
        else:
            log_err("no --model given and Ollama has "
                     f"{'no models' if not installed else 'multiple models'} installed: "
                     f"{installed}. Pass --model <tag>.")
            return 1
    elif model not in installed:
        log_warn(f"'{model}' not in `ollama list` ({installed or 'none installed'}); "
                 f"trying anyway - Ollama will error if it can't find/pull it.")

    llm = Ollama(args.host, model, temperature=args.temperature, num_ctx=args.num_ctx,
                 num_predict=args.num_predict, stall_timeout=args.stall_timeout)
    log_info(f"goal: {goal!r}  model: {model}  host: {args.host}")

    try:
        feedback = None
        while True:
            plan = plan_goal(llm, goal, feedback)
            log_llm(f"plan: category={plan['category']!r} query={plan['query']!r} "
                    f"slug={plan['slug']!r} task_type={plan['task_type']!r} "
                    f"metrics={plan['metrics']}")
            accepted, feedback = checkpoint("Accept this plan?", args.yes)
            if accepted:
                break

        run_index(plan, args.store, args.index_limit)

        feedback = None
        while True:
            candidates = search_candidates(plan, args.store, args.search_limit)
            log_info(f"{len(candidates)} candidate(s) from search")
            choice = choose_dataset(llm, goal, plan, candidates, feedback,
                                    min_score=args.min_score)
            log_llm(f"chosen dataset: {choice['dataset_id']}  ({choice.get('reason', '')})")
            accepted, feedback = checkpoint("Accept this dataset?", args.yes)
            if accepted:
                break

        inspect_report = run_inspect(choice["dataset_id"], args.store)
        # inspect --json doesn't echo its source path; the search hit already
        # carries the on-disk metadata_path dataset_discovery.py wrote it to.
        metadata_path = next(
            (c.get("metadata_path") for c in candidates if c["id"] == choice["dataset_id"]),
            f"./dataset/metadata/{_safe_stem(choice['dataset_id'])}.croissant.json")

        feedback = None
        while True:
            features = choose_features(llm, goal, plan, inspect_report, feedback)
            log_llm("input_features: " + ", ".join(f"{f['name']}:{f.get('type')}"
                    for f in features["input_features"]))
            log_llm("output_features: " + ", ".join(f"{f['name']}:{f.get('type')}"
                    for f in features["output_features"]))
            log_llm(f"splits: train={features['train_file']} test={features['test_file']}")
            if features.get("notes"):
                log_llm(f"notes: {features['notes']}")
            accepted, feedback = checkpoint("Accept these features?", args.yes)
            if accepted:
                break

        EXAMPLES_DIR.mkdir(exist_ok=True)
        workflow_path = EXAMPLES_DIR / f"{plan['slug']}_workflow.yaml"
        workflow_text = render_workflow_yaml(plan, choice["dataset_id"], metadata_path, features)
        workflow_path.write_text(workflow_text)
        log_ok(f"wrote {workflow_path.relative_to(REPO_ROOT)}")

        if not validate_with_repair(llm, workflow_path, args.max_repair):
            log_err("could not produce a passing dry-run; inspect the file by hand:")
            print(workflow_path.read_text())
            return 1

        if args.run:
            accepted, _ = checkpoint("Dry-run passed. Start a real training run now?", args.yes)
            if accepted:
                rc, _, _ = run_cmd([sys.executable, str(RUNNER), str(workflow_path)])
                return rc
        else:
            log_ok(f"done. Train it with: uv run dsl_runner.py "
                   f"{workflow_path.relative_to(REPO_ROOT)}")
        return 0
    except Aborted:
        log_warn("aborted by user")
        return 130
    except (OllamaError, RuntimeError) as e:
        log_err(str(e))
        return 1


if __name__ == "__main__":
    sys.exit(main())
