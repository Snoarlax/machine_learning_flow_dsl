"""
_pipeline_common.py

Shared helpers for the Langflow "Ludwig pipeline" components. This is NOT a
Langflow component itself - it centralises:

  * the Langflow API import fallback (`lfx.*` on newer builds, `langflow.*` on
    older ones), re-exported so each component imports the classes from here,
  * a stdlib-only Ollama JSON client (no langchain / no extra deps),
  * subprocess helpers that shell out to the ROCm ML env's dataset_discovery.py
    (so Langflow never imports torch / ludwig / lancedb), and
  * the YAML rendering + feature-validation logic, ported verbatim from
    llm_harness.py so the two front-ends produce identical workflows.

Design: Langflow runs in its own environment; the heavy dataset/ML work happens
in the existing repo via `subprocess`. Point the components at that env with:

    LUDWIG_PIPELINE_REPO    (default /workspace)         - repo dir on disk
    LUDWIG_PIPELINE_PYTHON  (default <repo>/.venv/bin/python) - ML-env python
    OLLAMA_HOST             (default http://localhost:11434)
    OLLAMA_MODEL            (default "" - must be set on the component)
"""

import json
import os
import re
import subprocess
import urllib.error
import urllib.request

import yaml

# ---------------------------------------------------------------
# Langflow API - new (lfx) path first, fall back to the older langflow path.
# Re-exported so components do `from _pipeline_common import Component, ...`.
# ---------------------------------------------------------------
try:  # Langflow >= 1.5 (decoupled `lfx` core)
    from lfx.custom.custom_component.component import Component
    from lfx.io import (
        StrInput, MultilineInput, IntInput, BoolInput, DataInput, Output,
    )
    from lfx.schema import Data
    try:
        from lfx.schema.message import Message
    except Exception:  # pragma: no cover
        from lfx.schema import Message
except Exception:  # older Langflow
    from langflow.custom import Component
    from langflow.io import (
        StrInput, MultilineInput, IntInput, BoolInput, DataInput, Output,
    )
    from langflow.schema import Data
    from langflow.schema.message import Message

__all__ = [
    "Component", "StrInput", "MultilineInput", "IntInput", "BoolInput",
    "DataInput", "Output", "Data", "Message",
    "env_default", "as_dict", "slugify", "ollama_chat_json",
    "discovery_cmd", "run_capture", "loads_json_output",
    "render_workflow_yaml", "data_column_record_sets", "validate_features",
    "LUDWIG_METRICS", "REGRESSION_METRICS", "CLASSIFICATION_METRICS",
    "invalid_metrics", "mismatched_metrics",
    "PLAN_SYSTEM", "CHOOSE_DATASET_SYSTEM", "FEATURES_SYSTEM",
]


# ---------------------------------------------------------------
# Ludwig metric validation - reject hallucinated metric names (e.g.
# "mean_absolute_regression_error", or a stray integer) before they reach a
# workflow YAML and blow up at eval time.
# ---------------------------------------------------------------
REGRESSION_METRICS = {
    "mean_squared_error", "mean_absolute_error", "mean_absolute_percentage_error",
    "root_mean_squared_error", "root_mean_squared_percentage_error", "r2",
    "pearson_r", "explained_variance",
}
CLASSIFICATION_METRICS = {
    "accuracy", "accuracy_micro", "balanced_accuracy", "hits_at_k", "roc_auc",
    "precision", "recall", "specificity", "sensitivity",
}
# `loss` is valid for every output type.
LUDWIG_METRICS = REGRESSION_METRICS | CLASSIFICATION_METRICS | {"loss"}


def invalid_metrics(metrics):
    """Return the entries of `metrics` that are not valid Ludwig metric names
    (non-strings included, e.g. a stray `1`)."""
    return [m for m in (metrics or [])
            if not isinstance(m, str) or m not in LUDWIG_METRICS]


def mismatched_metrics(metrics, task_type):
    """Valid metric names that don't fit the task type (regression vs
    classification). `loss` fits both. Ignores names that are outright invalid -
    those are `invalid_metrics`' job."""
    tt = (task_type or "").lower()
    if tt == "regression":
        allowed = REGRESSION_METRICS | {"loss"}
    elif tt == "classification":
        allowed = CLASSIFICATION_METRICS | {"loss"}
    else:
        return []  # unknown task type: don't second-guess
    return [m for m in (metrics or [])
            if isinstance(m, str) and m in LUDWIG_METRICS and m not in allowed]


# ---------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------
def env_default(name, fallback):
    val = os.environ.get(name)
    return val if val else fallback


def as_dict(value):
    """Normalise a Langflow DataInput value to a plain dict.
    A DataInput may arrive as a Data object, a bare dict, or a 1-element list."""
    if value is None:
        return {}
    if isinstance(value, list):
        value = value[0] if value else None
    data = getattr(value, "data", None)
    if isinstance(data, dict):
        return data
    if isinstance(value, dict):
        return value
    return {}


def slugify(text):
    return re.sub(r"[^a-z0-9_]+", "_", (text or "").lower()).strip("_") or "workflow"


# ---------------------------------------------------------------
# Ollama - stdlib HTTP, JSON-constrained, with a tolerant JSON extractor.
# ---------------------------------------------------------------
def _extract_json(text):
    text = (text or "").strip()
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
    raise ValueError(f"no valid JSON in model output: {text[:200]!r}")


def ollama_chat_json(host, model, system, user, temperature=0.2,
                     num_predict=4096, timeout=600, retries=3):
    """Chat completion constrained to JSON; returns a parsed dict. Non-streaming
    (a Langflow node runs to completion anyway) with a bounded reprompt loop for
    instruction-weak local models that wrap the object in prose."""
    if not model:
        raise ValueError("no Ollama model set - fill in the 'model' field "
                         "(or set OLLAMA_MODEL).")
    host = host.rstrip("/")
    messages = [{"role": "system", "content": system},
                {"role": "user", "content": user}]
    last_err = None
    for _ in range(retries):
        payload = {
            "model": model, "messages": messages, "format": "json", "stream": False,
            "options": {"temperature": temperature, "num_predict": num_predict},
        }
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{host}/api/chat", data=data,
            headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except urllib.error.URLError as e:
            raise RuntimeError(f"could not reach Ollama at {host} ({e}). "
                               f"Is `ollama serve` running and reachable?") from e
        if "error" in body:
            raise RuntimeError(f"Ollama returned an error: {body['error']}")
        content = body.get("message", {}).get("content", "")
        try:
            return _extract_json(content)
        except ValueError as e:
            last_err = e
            messages.append({"role": "assistant", "content": content})
            messages.append({"role": "user", "content":
                             "That was not valid JSON. Reply with ONLY the JSON "
                             "object, no prose, no markdown fences."})
    raise RuntimeError(f"model never returned valid JSON after {retries} "
                       f"attempts ({last_err})")


# ---------------------------------------------------------------
# Subprocess into the ML env (dataset_discovery.py)
# ---------------------------------------------------------------
def discovery_cmd(ml_python, repo_dir, *args, store=None):
    cmd = [ml_python, os.path.join(repo_dir, "dataset_discovery.py")]
    if store:
        cmd += ["--store", store]
    cmd += [str(a) for a in args]
    return cmd


def run_capture(cmd, cwd):
    """Run a command, capturing stdout/stderr. Returns (rc, stdout, stderr).
    dataset_discovery.py sends diagnostics to stderr, so stdout is clean JSON."""
    proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    return proc.returncode, proc.stdout, proc.stderr


def loads_json_output(text):
    """Parse the JSON payload of a `--json` subprocess, tolerating a stray log
    preamble / trailing library chatter (mirrors llm_harness._loads_json_output)."""
    text = (text or "").strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    decoder = json.JSONDecoder()
    for i, _ in enumerate(text.splitlines()):
        candidate = "\n".join(text.splitlines()[i:]).lstrip()
        if not candidate or candidate[0] not in "[{":
            continue
        try:
            obj, _ = decoder.raw_decode(candidate)
            return obj
        except json.JSONDecodeError:
            continue
    raise ValueError(f"no valid JSON payload in output: {text[:200]!r}")


# ---------------------------------------------------------------
# System prompts (verbatim from llm_harness.py so both front-ends agree)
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

CHOOSE_DATASET_SYSTEM = """You choose the single best dataset for a machine \
learning goal from a JSON list of candidates already ranked by a hybrid \
relevance+quality score. Prefer datasets with "runner_ready": true (a direct \
CSV the training pipeline can actually download); only pick a non-runner-ready \
one if nothing runner-ready is relevant. Prefer higher scores, real \
descriptions, and non-trivial downloads/likes over near-duplicates. Reply with \
ONLY a JSON object: {"dataset_id": "<exact id from the list>", "reason": "..."}."""

FEATURES_SYSTEM = """You design the feature list for a Ludwig training config \
from a dataset's inspected schema. Croissant dataType -> Ludwig type: \
float/integer -> number (unless the integer is really an id/label, then \
category); boolean -> binary; low-cardinality/label-like text -> category; \
free-form text -> text; date/datetime -> date; image/audio/video -> the \
matching Ludwig type. Only use columns listed in `record_sets` (these are the \
real data columns; split-indicator and other derived columns have already been \
removed). NEVER put the output target in input_features (that leaks the answer), \
and exclude free-text ids. Pick a `train_file` and `test_file` from the \
dataset's `distribution` filenames (exact match); if only one usable file \
exists, use it for both (optimistic smoke-test eval) - say so in `notes`. Reply \
with ONLY this JSON object: {"input_features": [{"name": "...", "type": "..."}], \
"output_features": [{"name": "...", "type": "..."}], "train_file": "...", \
"test_file": "...", "notes": "..."}."""


# ---------------------------------------------------------------
# Feature validation + guards (ported from llm_harness.choose_features)
# ---------------------------------------------------------------
def data_column_record_sets(inspect_report):
    """record_sets carrying real data columns only: drop split-listing record
    sets and derived (non-data-column) fields, so a non-column like
    `plain_text/split` is never offered as a feature."""
    out = []
    for rs in (inspect_report.get("record_sets") or []):
        if rs.get("is_split"):
            continue
        kept = [f for f in rs.get("fields", []) if f.get("is_data_column", True)]
        if kept:
            out.append({**rs, "fields": kept})
    return out


def validate_features(features, inspect_report):
    """Enforce the same guards as the CLI harness: required keys, real data
    columns only, no target leakage, valid split filenames. Mutates+returns
    `features`; raises ValueError on an unfixable problem."""
    for key in ("input_features", "output_features", "train_file", "test_file"):
        if not features.get(key):
            raise ValueError(f"feature step missing '{key}': {features}")

    record_sets = data_column_record_sets(inspect_report)
    data_columns = {f["name"] for rs in record_sets for f in rs["fields"]}
    for group in ("input_features", "output_features"):
        bad = [f["name"] for f in features[group] if f["name"] not in data_columns]
        if bad:
            raise ValueError(f"{group} names not real data columns "
                             f"{sorted(data_columns)}: {bad}")

    output_names = {f["name"] for f in features["output_features"]}
    features["input_features"] = [f for f in features["input_features"]
                                  if f["name"] not in output_names]
    if not features["input_features"]:
        raise ValueError("no input_features left after removing the output "
                         "target; pick at least one real input column")

    valid_files = {os.path.basename(str(d["name"]))
                   for d in (inspect_report.get("distribution") or []) if d.get("name")}
    for key in ("train_file", "test_file"):
        if valid_files and features[key] not in valid_files:
            raise ValueError(f"{key} {features[key]!r} not among distribution "
                             f"files {sorted(valid_files)}")
    return features


# ---------------------------------------------------------------
# YAML rendering (verbatim from llm_harness.render_workflow_yaml)
# ---------------------------------------------------------------
def _dump(obj):
    return yaml.safe_dump(obj, sort_keys=False, default_flow_style=False).rstrip("\n")


def _indent(block, n=2):
    pad = " " * n
    return "\n".join(pad + line if line else line for line in block.splitlines())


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
        f"\n# generated by Langflow ludwig_pipeline for dataset {dataset_id!r}\n"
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
