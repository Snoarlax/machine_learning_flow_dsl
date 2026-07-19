# DSL Workflow Schema

Schema reference for the workflow files consumed by `dsl_runner.py`.

The DSL is a **superset of Ludwig**. A workflow file is a single YAML mapping.
Exactly four top-level keys are *orchestration* keys the runner interprets
itself; **every other top-level key is native Ludwig config and is passed
through to Ludwig verbatim.** This is a denylist, not an allowlist — any current
or future Ludwig block (`preprocessing`, `defaults`, `hyperopt`, …) works with no
change to the runner.

```
ORCHESTRATION_KEYS = { name, dataset, evaluation, output }   # stripped before Ludwig sees the config
everything else                                              # handed to Ludwig unchanged
```

Run it with:

```
uv run dsl_runner.py path/to/workflow.yaml [--base-dir DIR] [--dry-run]
```

> **Look in [`examples/`](./examples/) for complete, runnable workflow files** —
> start from `examples/iris_croissant_workflow.yaml` and adapt it, rather than
> writing a workflow from scratch. A machine-readable JSON Schema for validation
> lives in [`schema.json`](./schema.json).

---

## Top-level keys

| Key               | Owner   | Required | Purpose                                              |
|-------------------|---------|----------|------------------------------------------------------|
| `name`            | runner  | no       | Human label for the run (does **not** set the run dir name). |
| `dataset`         | runner  | **yes**  | Stage 1 — where to fetch train/test data.            |
| `input_features`  | Ludwig  | **yes**  | Passed through. Feature list; no inference is done.  |
| `output_features` | Ludwig  | **yes**  | Passed through. Also names the features scored in the report. |
| `combiner`        | Ludwig  | no       | Passed through (architecture).                       |
| `trainer`         | Ludwig  | no       | Passed through (training hyperparameters).           |
| `preprocessing` / `defaults` / `hyperopt` / … | Ludwig | no | Passed through unchanged. |
| `evaluation`      | runner  | no       | Stage 5 — which metrics to report + viz hints.       |
| `output`          | runner  | no       | Stage 6 — where artifacts land + what to save.       |

The runner hard-requires `dataset`, `input_features`, and `output_features`;
a missing one exits with an error.

---

## `dataset` (Stage 1 — retrieve)

Resolved by `resolve_dataset()`. Produces a concrete `train` and `test` file
inside the run directory before training.

```yaml
dataset:
  format: croissant        # croissant | csv | local | auto   (default: auto)
  source: ./meta.json      # see per-format meaning below
  splits:
    train: iris.csv        # REQUIRED — both train and test
    test:  iris.csv
  cache_dir: ./dataset/    # optional download cache
```

| Field       | Required | Notes                                                                 |
|-------------|----------|-----------------------------------------------------------------------|
| `format`    | no       | `croissant`, `csv`, `local`, `auto`. `csv`/`local`/`auto` behave identically. Unknown value → error. |
| `source`    | see notes| **Required for `croissant`** (the Croissant JSON-LD file). For `csv`/`local`/`auto` it is an optional base dir/file used to resolve bare split filenames. |
| `splits`    | **yes**  | Mapping that must define **both** `train` and `test`. |
| `cache_dir` | no       | If set, files are copied here on first fetch and served from here on subsequent runs (cache hit is keyed by destination filename). |

**Split resolution by format:**

- **`croissant`** — `source` is a Croissant JSON-LD file (URL or local path).
  Each split value is a *filename* matched against the `distribution` array by
  basename of `name` / `@id` / `contentUrl`. The matched `FileObject`'s
  `contentUrl` is downloaded. Conservative on purpose: `FileSet` entries
  (archives needing extraction) and unmatched names **raise** rather than guess.
- **`csv` / `local` / `auto`** — each split value is a direct path or URL. If it
  is a bare filename and `source` points at a local dir/file, it is resolved
  relative to that dir; otherwise used as-is (local copy or `http(s)` download).

> A single-file dataset can point both `train` and `test` at the same file (the
> eval is then optimistic — fine for smoke tests, not for real scoring).

---

## `evaluation` (Stage 5 — evaluate)

```yaml
evaluation:
  dataset: test            # informational only (see note)
  metrics: [accuracy]      # optional metric filter
  visualizations: [confusion_matrix]   # optional — logs a hint only
```

| Field            | Notes                                                                                     |
|------------------|-------------------------------------------------------------------------------------------|
| `metrics`        | List of metric names. If given, the report keeps only these (per output feature) when present. If omitted, the **entire** per-feature stats block is reported. |
| `visualizations` | The runner does **not** render these; it prints a hint telling you to run `run_ludwig.sh visualize` on the emitted `test_statistics.json`. |
| `dataset`        | Accepted but not acted on — the runner always evaluates on the resolved `test` split.      |

Metric names are Ludwig metric keys and depend on the output feature type
(e.g. `accuracy` for `category`, `loss`, `roc_auc`, `mean_squared_error`, …).

---

## `output` (Stage 6 — persist)

```yaml
output:
  dir: ./output/iris-species   # base dir for the run directory
  save_model: true             # default true
  save_report: true            # accepted but not read (see note)
```

| Field         | Default | Notes                                                                          |
|---------------|---------|--------------------------------------------------------------------------------|
| `dir`         | `.`     | Parent dir the run directory is created under. **Overridden by `--base-dir`.** |
| `save_model`  | `true`  | If true, the trained model is saved to `<run_dir>/model/`.                      |
| `save_report` | —       | Present in examples but **not read** by the runner; `evaluation.json` is always written. |

---

## Run directory & artifacts

Each run gets its own directory named with a random codename
(`adjective-noun-<4 hex>`, e.g. `amber-sable-145e`) under the resolved base dir.
Contents:

```
<base_dir>/<codename>/
├── config.yaml            # the sliced native-Ludwig config the runner generated
├── <train file>          # downloaded/copied training split
├── <test file>           # downloaded/copied test split
├── _ludwig_train/        # Ludwig's own training output (checkpoints, test_statistics.json, …)
├── evaluation.json        # run metadata + selected metrics
└── model/                # saved model (only if output.save_model)
```

`config.yaml` is written **before** training (even on `--dry-run`) so the exact
Ludwig config is always inspectable. `evaluation.json` carries: `codename`,
absolute `workflow` path, `dataset_source`, UTC `timestamp`, `requested_metrics`,
and the `metrics` report.

---

## CLI flags

| Flag         | Effect                                                                                  |
|--------------|-----------------------------------------------------------------------------------------|
| `--base-dir` | Parent dir for the run dir; **overrides** `output.dir` (default: `output.dir` or `.`).  |
| `--dry-run`  | Parse, slice, write `config.yaml`, and print the resolved stages — **no download, no training.** |

---

## Minimal valid workflow

```yaml
dataset:
  format: csv
  splits:
    train: ./data/train.csv
    test:  ./data/test.csv

input_features:
  - {name: x1, type: number}
  - {name: x2, type: number}

output_features:
  - {name: label, type: category}
```

Everything beyond these three required blocks — `combiner`, `trainer`,
`preprocessing`, `evaluation`, `output`, etc. — is optional. See
`examples/iris_croissant_workflow.yaml` for a full annotated example exercising
the Croissant download path.
