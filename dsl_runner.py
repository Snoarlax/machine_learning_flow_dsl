"""
dsl_runner.py

Executes an end-to-end "fetch a dataset, train a model" workflow from a
single declarative DSL YAML file.

The DSL is a *superset of Ludwig*: Ludwig's own config blocks
(input_features / output_features / combiner / trainer / ...) are written
verbatim and passed through untouched, while a handful of orchestration
blocks wrap around them:

    name:        optional run label (the run dir still gets a random codename)
    dataset:     STAGE 1 - where to fetch train/test data from
    <ludwig ...> STAGES 2-4 - native Ludwig, sliced out and handed to Ludwig
    evaluation:  STAGE 5 - what to score + optional visualizations
    output:      STAGE 6 - where artifacts land

For each run the script:
  1. parses the DSL,
  2. creates a run directory with a random codename,
  3. downloads the train + test files into it,
  4. writes the sliced Ludwig config into it,
  5. trains the model,
  6. evaluates it and prints a report to the terminal,
  7. stores a JSON of the relevant evaluation data, and
  8. saves the trained model into the `model/` subdirectory.

No feature inference happens here - the DSL states every feature explicitly
and is the single source of truth. (This deliberately does NOT reuse
croissant_to_ludwig.py's DTYPE_MAP; it only mirrors its logging conventions.)

Usage:
    uv run dsl_runner.py path/to/workflow.yaml [--base-dir DIR] [--dry-run]
"""

import argparse
import json
import logging
import os
import re
import secrets
import shutil
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import yaml

# ---------------------------------------------------------------
# Logging helpers - mirror the [info]/[ok]/[warn]/[error] convention
# used by run_ludwig.sh and croissant_to_ludwig.py (CURSOR.md rule #2:
# every heuristic/unsupported case is a visible message, never silent).
# ---------------------------------------------------------------
_TTY = sys.stdout.isatty()
_C = {
    "red": "\033[0;31m", "green": "\033[0;32m", "yellow": "\033[0;33m",
    "blue": "\033[0;34m", "bold": "\033[1m", "reset": "\033[0m",
} if _TTY else {k: "" for k in ("red", "green", "yellow", "blue", "bold", "reset")}


def log_info(msg): print(f"{_C['blue']}[info]{_C['reset']} {msg}")
def log_ok(msg):   print(f"{_C['green']}[ok]{_C['reset']} {msg}")
def log_warn(msg): print(f"{_C['yellow']}[warn]{_C['reset']} {msg}")
def log_err(msg):  print(f"{_C['red']}[error]{_C['reset']} {msg}", file=sys.stderr)


# Keys the runner interprets itself; everything else is native Ludwig
# config and is passed through verbatim (denylist, not allowlist, so
# future Ludwig blocks keep working with no change here).
ORCHESTRATION_KEYS = {"name", "dataset", "evaluation", "output"}

# Small wordlists for run-directory codenames (no external dependency).
_ADJECTIVES = [
    "amber", "brave", "calm", "dapper", "eager", "fuzzy", "gentle", "hardy",
    "ivory", "jolly", "keen", "lucky", "mellow", "nimble", "olive", "plucky",
    "quiet", "rusty", "sunny", "tidy", "usual", "vivid", "witty", "zesty",
]
_NOUNS = [
    "otter", "falcon", "maple", "quail", "cedar", "heron", "lynx", "moth",
    "newt", "orca", "pika", "raven", "sable", "tapir", "urial", "vole",
    "wren", "yak", "zebu", "finch", "gecko", "koala", "lemur", "mink",
]


def make_codename():
    """adjective-noun-<4 hex> - short, human-readable, low collision."""
    adj = secrets.choice(_ADJECTIVES)
    noun = secrets.choice(_NOUNS)
    return f"{adj}-{noun}-{secrets.token_hex(2)}"


def create_run_dir(base_dir):
    """Create <base_dir>/<codename>, regenerating on the rare collision."""
    base = Path(base_dir)
    base.mkdir(parents=True, exist_ok=True)
    for _ in range(10):
        codename = make_codename()
        run_dir = base / codename
        try:
            run_dir.mkdir()
            return codename, run_dir
        except FileExistsError:
            continue
    raise RuntimeError("could not allocate a unique codename run directory")


# ---------------------------------------------------------------
# Stage 1: dataset resolution
# ---------------------------------------------------------------
def _is_url(value):
    return isinstance(value, str) and (
        value.startswith("http://") or value.startswith("https://")
    )


def _fetch_to(dest, src, cache_dir=None):
    """Download a URL or copy a local file to `dest`. Uses cache_dir if given."""
    if cache_dir:
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        cached = cache_dir / dest.name
        if cached.exists():
            log_info(f"cache hit: {cached}")
            shutil.copy(cached, dest)
            return

    if _is_url(src):
        log_info(f"downloading {src}")
        urllib.request.urlretrieve(src, dest)
    else:
        src_path = Path(src)
        if not src_path.is_file():
            raise FileNotFoundError(f"local dataset file not found: {src}")
        log_info(f"copying {src_path}")
        shutil.copy(src_path, dest)

    if cache_dir:
        shutil.copy(dest, cache_dir / dest.name)


def _load_croissant(source):
    """Fetch a Croissant JSON-LD file from a URL or local path (stdlib only)."""
    if _is_url(source):
        with urllib.request.urlopen(source) as resp:
            return json.loads(resp.read())
    with open(source) as f:
        return json.load(f)


class _FileSetSplit(Exception):
    """Signal from _croissant_content_url that a split maps to a parquet FileSet
    (no direct FileObject), so it must be resolved via HF's parquet API instead.
    Carries the FileSet id (to map columns) and a config hint (from its name)."""
    def __init__(self, fileset_id, config_hint):
        super().__init__(fileset_id)
        self.fileset_id = fileset_id
        self.config_hint = config_hint


_FILESET_CONFIG_PREFIX = "parquet-files-for-config-"


def _config_from_fileset_name(name):
    """HF names parquet FileSets 'parquet-files-for-config-<config>'."""
    name = str(name or "")
    if name.startswith(_FILESET_CONFIG_PREFIX):
        return name[len(_FILESET_CONFIG_PREFIX):] or None
    return None


def _hf_dataset_id(metadata):
    """Extract 'owner/name' from Croissant metadata (its url, or any HF URL)."""
    url = metadata.get("url") or ""
    pat = r"huggingface\.co/datasets/([^/\s\"?#]+/[^/\s\"?#]+)"
    m = re.search(pat, url) or re.search(pat, json.dumps(metadata))
    if not m:
        raise ValueError("could not determine the Hugging Face dataset id from "
                         "Croissant metadata (no huggingface.co/datasets/<owner>/"
                         "<name> URL found)")
    return m.group(1)


def _parquet_index(dataset_id):
    """HF's auto-converted-parquet index: {config: {split: [url, ...]}}."""
    url = f"https://huggingface.co/api/datasets/{dataset_id}/parquet"
    try:
        with urllib.request.urlopen(url, timeout=30) as resp:
            return json.loads(resp.read())
    except urllib.error.URLError as e:
        raise ValueError(f"could not query the HF parquet API for "
                         f"{dataset_id!r} ({e}).") from e


def _resolve_parquet_urls(dataset_id, split_key, config_hint=None):
    """Return (config, [parquet_url, ...]) for a split, via the parquet index."""
    idx = _parquet_index(dataset_id)
    if not isinstance(idx, dict) or not idx:
        raise ValueError(f"HF parquet API returned no configs for {dataset_id!r}")
    if config_hint and config_hint in idx:
        config = config_hint
    elif "default" in idx:
        config = "default"
    else:
        config = next(iter(idx))
    splits = idx.get(config) or {}
    urls = splits.get(split_key)
    if not urls:
        raise ValueError(f"split {split_key!r} not available for {dataset_id!r} "
                         f"config {config!r}; available: {sorted(splits)}")
    return config, list(urls)


def _croissant_column_renames(metadata, fileset_id):
    """Map real parquet column -> Croissant field name, for fields sourced from
    `fileset_id`. HF names fields '<recordSet>/<col>' while the parquet columns
    are bare ('<col>'), so renaming makes the data match the config's features."""
    renames = {}
    record_sets = metadata.get("recordSet", [])
    for rs in (record_sets if isinstance(record_sets, list) else [record_sets]):
        for field in (rs.get("field") or []):
            src = field.get("source") or {}
            if (src.get("fileSet") or {}).get("@id") != fileset_id:
                continue
            column = (src.get("extract") or {}).get("column")
            fname = field.get("name") or field.get("@id")
            if column and fname and column != fname:
                renames[column] = fname
    return renames


def _materialize_parquet(urls, dest, renames, cache_dir=None):
    """Download the split's parquet shard(s) into `dest`, renaming columns per
    `renames` and concatenating multiple shards into one file. pyarrow is a
    Ludwig dependency, imported lazily so --dry-run never needs it."""
    if cache_dir:
        cached = Path(cache_dir) / dest.name
        if cached.exists():
            log_info(f"cache hit: {cached}")
            shutil.copy(cached, dest)
            return

    import pyarrow.parquet as pq

    shard_paths = []
    for i, url in enumerate(urls):
        shard = dest.parent / f".{dest.stem}.shard{i}.parquet"
        tag = f"shard {i + 1}/{len(urls)}: " if len(urls) > 1 else ""
        log_info(f"downloading {tag}{url}")
        urllib.request.urlretrieve(url, shard)
        shard_paths.append(shard)

    writer = None
    try:
        for shard in shard_paths:
            pf = pq.ParquetFile(shard)
            for rg in range(pf.num_row_groups):
                table = pf.read_row_group(rg)
                if renames:
                    table = table.rename_columns(
                        [renames.get(n, n) for n in table.schema.names])
                if writer is None:
                    writer = pq.ParquetWriter(dest, table.schema)
                writer.write_table(table)
    finally:
        if writer is not None:
            writer.close()
        for shard in shard_paths:
            shard.unlink(missing_ok=True)

    if cache_dir:
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        shutil.copy(dest, Path(cache_dir) / dest.name)


def _croissant_content_url(metadata, wanted_filename):
    """
    Walk the Croissant `distribution` array and return the contentUrl of the
    FileObject whose filename (or @id/name) matches `wanted_filename`.

    Deliberately conservative: only direct FileObject contentUrls are
    resolved. FileSets / archives (which need extraction) and unmatched
    names raise, rather than guessing - a visible failure, per CURSOR.md.
    """
    distribution = metadata.get("distribution", [])
    if isinstance(distribution, dict):
        distribution = [distribution]

    for entry in distribution:
        etype = entry.get("@type", "")
        etype_short = etype.split("/")[-1].split(":")[-1].lower()
        name = entry.get("name") or entry.get("@id") or ""
        content_url = entry.get("contentUrl") or entry.get("contentURL")

        # match on the basename of the declared name or the contentUrl
        candidates = {
            os.path.basename(str(name)),
            os.path.basename(str(content_url)) if content_url else "",
            str(name),
        }
        if wanted_filename in candidates:
            if etype_short == "fileset":
                # Not a dead end anymore: resolve_dataset catches this and
                # fetches the split from HF's auto-converted parquet instead.
                raise _FileSetSplit(name, _config_from_fileset_name(name))
            if not content_url:
                raise ValueError(
                    f"Croissant entry '{wanted_filename}' has no contentUrl."
                )
            return content_url

    raise ValueError(
        f"no distribution entry matching '{wanted_filename}' found in "
        f"Croissant metadata. Available: "
        f"{[e.get('name') or e.get('@id') for e in distribution]}"
    )


def resolve_dataset(dataset_block, run_dir, download=True):
    """
    Resolve the DSL `dataset:` block into concrete train/test file paths
    inside `run_dir`. Returns (train_path, test_path).

    With download=False it only *resolves and validates* the splits (fetching
    parquet URLs, checking local files exist) without downloading anything -
    used by --dry-run so an unresolvable dataset fails there, not mid-training.
    """
    fmt = (dataset_block.get("format") or "auto").lower()
    source = dataset_block.get("source")
    splits = dataset_block.get("splits") or {}
    cache_dir = dataset_block.get("cache_dir")

    train_name = splits.get("train")
    test_name = splits.get("test")
    if not train_name or not test_name:
        raise ValueError("dataset.splits must define both 'train' and 'test'")

    train_path = run_dir / os.path.basename(str(train_name))
    test_path = run_dir / os.path.basename(str(test_name))

    if fmt == "croissant":
        if not source:
            raise ValueError("format 'croissant' requires dataset.source")
        log_info(f"loading Croissant metadata: {source}")
        metadata = _load_croissant(source)
        resolved = {}
        for split_key, wanted, dest in (("train", train_name, train_path),
                                        ("test", test_name, test_path)):
            try:
                url = _croissant_content_url(metadata, os.path.basename(str(wanted)))
            except _FileSetSplit as fs:
                # Split lives in a parquet FileSet: resolve via HF's parquet API,
                # keyed by the split *name* (the FileSet itself is split-agnostic).
                dataset_id = _hf_dataset_id(metadata)
                config, urls = _resolve_parquet_urls(dataset_id, split_key, fs.config_hint)
                renames = _croissant_column_renames(metadata, fs.fileset_id)
                # Name by dataset+config+split: train/test are distinct parquet
                # files (the harness may point both splits at the same FileSet),
                # and the shared cache_dir must not collide across datasets.
                safe_id = dataset_id.replace("/", "__")
                dest = run_dir / f"{safe_id}.{config}.{split_key}.parquet"
                log_info(f"{split_key}: parquet FileSet -> {dataset_id} "
                         f"config={config!r}, {len(urls)} file(s)"
                         + (f", rename {renames}" if renames else ""))
                if download:
                    _materialize_parquet(urls, dest, renames, cache_dir)
                resolved[split_key] = dest
                continue
            if download:
                _fetch_to(dest, url, cache_dir)
            resolved[split_key] = dest
        train_path, test_path = resolved["train"], resolved["test"]

    elif fmt in ("csv", "local", "auto"):
        # Splits are direct paths/URLs. If they are bare filenames and a
        # local `source` directory is given, resolve them relative to it.
        base = None
        if source and not _is_url(source):
            src_path = Path(source)
            base = src_path if src_path.is_dir() else src_path.parent
        for wanted, dest in ((train_name, train_path), (test_name, test_path)):
            src = wanted
            if base is not None and not _is_url(wanted) and not Path(wanted).is_absolute():
                candidate = base / wanted
                if candidate.is_file():
                    src = str(candidate)
            if download:
                _fetch_to(dest, src, cache_dir)
            elif not _is_url(src) and not Path(src).is_file():
                raise FileNotFoundError(f"local dataset file not found: {src}")

    else:
        raise ValueError(f"unknown dataset.format '{fmt}'")

    log_ok(f"train -> {train_path.name}, test -> {test_path.name}")
    return train_path, test_path


def make_validation_split(train_path, run_dir, fraction, stratify_col=None, seed=42):
    """Hold out `fraction` of the training file as a validation set.

    Ludwig's early stopping (and its best-checkpoint selection) monitor the
    *validation* metric; a workflow that supplies only train + test therefore
    has early stopping silently disabled and trains to `epochs`, straight into
    overfitting. Carving a validation split here makes `trainer.early_stop`
    actually work. Returns (train_split_path, validation_path); preserves the
    input file format and stratifies on `stratify_col` when it's low-cardinality
    (e.g. the class label), so the split keeps class balance."""
    import pandas as pd

    suffix = train_path.suffix.lower()
    reader = pd.read_parquet if suffix == ".parquet" else pd.read_csv
    df = reader(train_path)
    n = len(df)
    val_n = int(round(n * fraction))
    if not 0 < val_n < n:
        raise ValueError(f"validation_split={fraction} yields {val_n} rows from "
                         f"{n} training rows - pick a fraction in (0, 1).")

    can_stratify = (stratify_col and stratify_col in df.columns
                    and 2 <= df[stratify_col].nunique() <= max(2, n // 100))
    if can_stratify:
        val_df = df.groupby(stratify_col, group_keys=False, observed=True).sample(
            frac=fraction, random_state=seed)
    if not can_stratify or val_df.empty:
        val_df = df.sample(n=val_n, random_state=seed)
    train_df = df.drop(val_df.index)

    train_split_path = run_dir / f"{train_path.stem}.trainsplit{suffix}"
    val_path = run_dir / f"{train_path.stem}.validation{suffix}"
    if suffix == ".parquet":
        train_df.to_parquet(train_split_path, index=False)
        val_df.to_parquet(val_path, index=False)
    else:
        train_df.to_csv(train_split_path, index=False)
        val_df.to_csv(val_path, index=False)

    log_ok(f"validation split: held out {len(val_df)} rows ({fraction:.0%}) "
           f"from train{' (stratified on ' + stratify_col + ')' if can_stratify else ''} "
           f"-> {val_path.name}")
    return train_split_path, val_path


# ---------------------------------------------------------------
# Config slicing
# ---------------------------------------------------------------
def slice_ludwig_config(dsl):
    """Return only the native-Ludwig portion of the DSL (drop orchestration)."""
    return {k: v for k, v in dsl.items() if k not in ORCHESTRATION_KEYS}


def write_ludwig_config(config, run_dir, source_file, codename):
    config_path = run_dir / "config.yaml"
    with open(config_path, "w") as f:
        f.write(f"# Auto-generated by dsl_runner.py from {source_file}\n")
        f.write(f"# Run codename: {codename}\n\n")
        yaml.dump(config, f, sort_keys=False, default_flow_style=False)
    return config_path


# ---------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------
def _output_feature_names(config):
    return [f["name"] for f in config.get("output_features", []) if "name" in f]


def collect_report(eval_stats, requested_metrics, output_features):
    """
    Pull the relevant metrics out of Ludwig's eval_stats (a dict keyed by
    output-feature name). If `requested_metrics` is given, keep only those
    (when present); otherwise keep the whole per-feature stats block.
    """
    report = {}
    for feat in output_features:
        feat_stats = eval_stats.get(feat, {})
        if not isinstance(feat_stats, dict):
            report[feat] = feat_stats
            continue
        if requested_metrics:
            report[feat] = {
                m: feat_stats[m] for m in requested_metrics if m in feat_stats
            }
        else:
            report[feat] = feat_stats
    return report


def print_report(report):
    log_info(f"{_C['bold']}Evaluation report{_C['reset']}")
    for feat, metrics in report.items():
        print(f"  {_C['bold']}{feat}{_C['reset']}")
        if not isinstance(metrics, dict) or not metrics:
            print("    (no metrics)")
            continue
        width = max(len(str(k)) for k in metrics)
        for name, value in metrics.items():
            if isinstance(value, float):
                value_str = f"{value:.4f}"
            else:
                value_str = str(value)
            print(f"    {str(name):<{width}}  {value_str}")


# ---------------------------------------------------------------
# Main
# ---------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Run an end-to-end DSL workflow (fetch dataset -> train -> evaluate)."
    )
    parser.add_argument("workflow", help="Path to the DSL workflow YAML file")
    parser.add_argument("--base-dir", default=None,
                        help="Parent directory for the run dir (overrides output.dir; "
                             "default: output.dir or the current directory)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Resolve + slice + print stages, but do not download or train")
    args = parser.parse_args()

    # --- parse DSL ---
    with open(args.workflow) as f:
        dsl = yaml.safe_load(f)
    if not isinstance(dsl, dict):
        log_err("workflow file did not parse to a mapping")
        sys.exit(1)

    for required in ("dataset", "input_features", "output_features"):
        if required not in dsl:
            log_err(f"DSL is missing required block: '{required}'")
            sys.exit(1)

    dataset_block = dsl["dataset"]
    eval_block = dsl.get("evaluation") or {}
    output_block = dsl.get("output") or {}

    base_dir = args.base_dir or output_block.get("dir") or "."

    ludwig_config = slice_ludwig_config(dsl)
    output_features = _output_feature_names(ludwig_config)

    # --- codename run dir ---
    codename, run_dir = create_run_dir(base_dir)
    log_ok(f"run codename: {_C['bold']}{codename}{_C['reset']}  ({run_dir})")

    # --- write the sliced Ludwig config (always, so it's inspectable) ---
    config_path = write_ludwig_config(ludwig_config, run_dir, args.workflow, codename)
    log_ok(f"wrote Ludwig config: {config_path}")

    if args.dry_run:
        log_warn("dry run - validating dataset resolution, skipping download + training")
        log_info(f"dataset.format = {dataset_block.get('format')}, "
                 f"source = {dataset_block.get('source')}")
        log_info(f"splits = {dataset_block.get('splits')}")
        log_info(f"Ludwig config keys: {list(ludwig_config.keys())}")
        log_info(f"output features: {output_features}")
        try:
            resolve_dataset(dataset_block, run_dir, download=False)
        except Exception as e:
            log_err(f"dataset resolution failed: {e}")
            sys.exit(1)
        log_ok("dataset splits resolve OK")
        return

    # --- Stage 1: download data ---
    train_path, test_path = resolve_dataset(dataset_block, run_dir)

    # Hold out a validation split so trainer.early_stop actually works (Ludwig
    # monitors the validation metric). `dataset.validation_split: 0` opts out.
    validation_path = None
    val_fraction = dataset_block.get("validation_split", 0.1)
    if val_fraction and val_fraction > 0:
        stratify_col = output_features[0] if output_features else None
        train_path, validation_path = make_validation_split(
            train_path, run_dir, val_fraction, stratify_col=stratify_col)
    else:
        log_warn("no validation split (dataset.validation_split=0); early stopping "
                 "and best-checkpoint selection will be disabled.")

    # --- GPU visibility (CURSOR.md: no silent CPU fallback) ---
    try:
        import torch
        if torch.cuda.is_available():
            log_ok(f"GPU available: {torch.cuda.get_device_name(0)}")
        else:
            log_warn("no GPU detected by torch.cuda - training will run on CPU "
                     "(check ROCm env: rocminfo, /dev/kfd, wheel index).")
    except Exception as e:  # torch import shouldn't fail, but don't die on it
        log_warn(f"could not query torch for GPU status: {e}")

    # Import Ludwig lazily so --dry-run stays fast and dependency-light.
    from ludwig.api import LudwigModel

    # --- Stage 2-4: train ---
    log_info("training...")
    # LudwigModel defaults logging_level=ERROR, which hides the per-epoch
    # progress tables/bars; INFO restores Ludwig's native training output
    # (the same you'd see from the `ludwig train` CLI).
    model = LudwigModel(config=str(config_path), logging_level=logging.INFO)
    start = time.time()
    model.train(
        training_set=str(train_path),
        validation_set=str(validation_path) if validation_path else None,
        test_set=str(test_path),
        output_directory=str(run_dir / "_ludwig_train"),
        skip_save_processed_input=True,
    )
    log_ok(f"training finished in {time.time() - start:.1f}s")

    # --- Stage 5: evaluate ---
    log_info("evaluating on test split...")
    eval_stats, _, _ = model.evaluate(
        dataset=str(test_path),
        collect_overall_stats=True,
        collect_predictions=False,
    )

    requested_metrics = eval_block.get("metrics")
    report = collect_report(eval_stats, requested_metrics, output_features)
    print_report(report)

    # --- optional visualizations ---
    viz = eval_block.get("visualizations")
    if viz:
        log_info(f"requested visualizations: {viz} "
                 f"(render with run_ludwig.sh visualize on "
                 f"{run_dir / '_ludwig_train'}/**/test_statistics.json)")

    # --- Stage 6: persist artifacts ---
    report_payload = {
        "codename": codename,
        "workflow": os.path.abspath(args.workflow),
        "dataset_source": dataset_block.get("source"),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "requested_metrics": requested_metrics,
        "metrics": report,
    }
    eval_json = run_dir / "evaluation.json"
    with open(eval_json, "w") as f:
        json.dump(report_payload, f, indent=2, default=str)
    log_ok(f"wrote evaluation data: {eval_json}")

    if output_block.get("save_model", True):
        model_dir = run_dir / "model"
        model.save(str(model_dir))
        log_ok(f"saved model: {model_dir}")

    log_ok(f"workflow '{codename}' complete. Artifacts in: {run_dir}")


if __name__ == "__main__":
    main()
