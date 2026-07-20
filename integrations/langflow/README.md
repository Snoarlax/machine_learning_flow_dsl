# Langflow orchestration — operator-in-the-loop YAML generation

A Langflow front-end for the "NL goal → validated `dsl_runner` workflow YAML"
pipeline. It reuses the exact logic from `llm_harness.py` / `dataset_discovery.py`
but exposes each stage as a **custom Langflow component**, so an operator can
watch the run on the canvas, **override** a bad pick, and **re-run just the
downstream** — the "operator-in-the-loop" model (vs. the CLI's blocking prompts).

Scope: this flow **generates and writes the initial workflow YAML**. Training
still runs through `dsl_runner.py` (unchanged), which keeps torch/ludwig/ROCm
out of Langflow entirely.

## Architecture

```
┌─ Langflow (its own venv/container) ─────────────┐
│  Plan Goal → Discover Datasets → Choose Dataset │
│      → Inspect Dataset → Choose Features         │
│      → Render Workflow YAML                       │
│                                                  │
│  • LLM steps call Ollama over HTTP (stdlib)      │
│  • data steps subprocess the ML env:             │
│      $LUDWIG_PIPELINE_PYTHON dataset_discovery.py│
└──────────────────────────────────────────────────┘
        │ writes examples/<slug>_workflow.yaml
        ▼
   dsl_runner.py  (ROCm ML venv — trains, unchanged)
```

Langflow **never imports** torch/ludwig/lancedb. The heavy work happens in the
existing repo via `subprocess`, so the two dependency trees stay isolated even
though they share a filesystem.

## Run it

Inside the ML container (shares the filesystem with the ROCm `.venv`):

```bash
OLLAMA_MODEL=qwen2.5:14b ./integrations/langflow/run_langflow.sh
```

First run creates a **separate** `.venv-langflow` and `pip install langflow`
into it (nothing touches the ROCm `.venv`). Then open http://localhost:7860.

Environment variables (all optional except where noted):

| var | default | purpose |
|-----|---------|---------|
| `OLLAMA_MODEL` | *(empty)* | default model for the LLM nodes — set it or fill the node's `model` field |
| `OLLAMA_HOST` | `http://localhost:11434` | Ollama endpoint |
| `LUDWIG_PIPELINE_PYTHON` | `<repo>/.venv/bin/python` | ML-env python that has lancedb/sentence-transformers |
| `LUDWIG_PIPELINE_REPO` | `<repo>` | repo dir holding `dataset_discovery.py` / `dsl_runner.py` |
| `LANGFLOW_COMPONENTS_PATH` | `integrations/langflow/components` | set by the launcher |
| `LANGFLOW_PORT` | `7860` | UI port |

> Separate-container instead of separate-venv: possible, but the components
> subprocess the ML python, so that container would need the ML deps too — or
> you expose `dataset_discovery.py` as a small HTTP service and have the
> components call it. The separate-venv-same-container path above is simplest.

## Build the flow (canvas wiring)

The components appear under the **"Ludwig Pipeline"** category. Drag them out and
connect each `Context` output to the next `Context` input, in order:

```
Plan Goal ─▶ Validate Metrics ─▶ Discover Datasets ─▶ Relevance Gate
          ─▶ Choose Dataset ─▶ Inspect Dataset ─▶ Choose Features
          ─▶ Render Workflow YAML
```

- **Plan Goal**: enter the `goal` and `model`. Run it; check the node status.
- **Validate Metrics** (guard): fails *at this node* if the planned metrics
  aren't valid Ludwig names or don't fit the task type — so a hallucinated
  metric can't reach the YAML. Passes the context through untouched otherwise.
- **Relevance Gate** (guard): fails *at this node* if the best candidate's
  semantic similarity is below `Min relevance (sim)` (default 0.45) — so you
  don't train on an off-topic dataset. Passes through otherwise.
- **Render Workflow YAML** emits the YAML as text (view it in the Playground)
  and, with *Write to examples/* on, writes `examples/<slug>_workflow.yaml`.

The two guard nodes are optional but recommended — omit either edge to skip that
check. Because they're separate nodes, a failure lights up the specific guard on
the canvas instead of a deep error inside another component.

Then train the result in the ML env as usual:

```bash
uv run dsl_runner.py examples/<slug>_workflow.yaml
```

## Operator-in-the-loop overrides

When a pick looks wrong, set the override on that node and re-run downstream —
no code, no restart:

- **Plan Goal** → `Override category` / `Override query` / `Override slug`
- **Choose Dataset** → `Override dataset id` (must be an id from the candidate
  list; the node validates it)
- **Choose Features** → `Override features (JSON)` — paste a full features
  object to bypass the LLM. The same guards still run (real data columns only,
  no target leakage, valid split files).

## Files

- `components/ludwig_pipeline/` — the Langflow category (one component per file)
  - `_pipeline_common.py` — shared helpers (Ollama client, subprocess bridge,
    YAML render, feature guards). **Not a component.**
  - `plan_goal.py`, `discover_datasets.py`, `choose_dataset.py`,
    `inspect_dataset.py`, `choose_features.py`, `render_yaml.py`
- `run_langflow.sh` — one-time venv setup + launch

## Tracing (next step)

Langflow's per-node status + Playground already give per-step I/O. For a full
trace tree (tokens/latency/inputs), wire a backend via env before launching —
e.g. self-hosted **Langfuse** (`LANGFUSE_HOST` / `LANGFUSE_PUBLIC_KEY` /
`LANGFUSE_SECRET_KEY`) or **LangSmith** (`LANGCHAIN_TRACING_V2=true` +
`LANGCHAIN_API_KEY`). Left unconfigured here pending your backend choice.

## Status / caveats

- The pipeline logic (prompts, YAML render, feature guards) is ported **verbatim**
  from the tested `llm_harness.py` / `dataset_discovery.py`, so it behaves
  identically to the CLI.
- The **Langflow wiring** (custom-component API, Data flow between nodes) was
  written against the current `lfx`/`langflow` API but **not yet run in a live
  Langflow instance** here — validate on first launch. If your Langflow build
  only loads one component per file, the split above already satisfies that; if
  it dislikes the underscore helper module, tell me and I'll inline the helpers.
