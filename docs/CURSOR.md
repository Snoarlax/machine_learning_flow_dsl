# CURSOR.md — AI workflow for authoring a DSL training workflow

This file tells an AI agent (Cursor, Claude Code, …) **how to generate a new
`examples/<name>_workflow.yaml`** from a natural-language goal such as *"map a
grocery store item to its expected price in the UK."*

The end product is a single YAML file, valid against [`schema.json`](./schema.json),
that [`dsl_runner.py`](./dsl_runner.py) can execute end-to-end (fetch data → train →
evaluate). **The agent's job is to produce that YAML and save it in `examples/`.**
It does *not* invent data or features — it discovers a real dataset, reads its
schema, and writes every feature explicitly.

---

## Operating conventions (read first)

1. **The DSL is a superset of Ludwig.** Four orchestration keys (`name`,
   `dataset`, `evaluation`, `output`) are interpreted by the runner; every other
   top-level key (`input_features`, `output_features`, `combiner`, `trainer`, …)
   is native Ludwig passed through verbatim. See [`SCHEMA.md`](./SCHEMA.md).
2. **Every heuristic or unsupported case is a visible message, never silent.**
   When you guess a feature type, note it in a YAML comment; when a dataset can't
   be used, say why. Mirror the `[info]/[ok]/[warn]/[error]` logging the tools use.
3. **The DSL is the single source of truth.** No feature inference happens at
   runtime — if a feature isn't listed, it isn't used. List every column you want.
4. **Prefer `runner_ready` datasets.** `dsl_runner`'s Croissant resolver only
   downloads *direct CSV `FileObject`s*; parquet `FileSet`s raise. The discovery
   index flags this per dataset (see Stage 2).

---

## The pipeline at a glance

```
goal (NL)
  │  Stage 0  understand the schema
  ▼
dataset_discovery.py index   → fetch + score + embed candidate Croissants
  │  Stage 1
  ▼
dataset_discovery.py search  → pick the best runner-ready dataset
  │  Stage 2
  ▼
dataset_discovery.py inspect → schema + description + example CSV
  │  Stage 3  choose input/output features from the schema
  ▼
write examples/<name>_workflow.yaml  (Stage 4)
  │
  ▼
dsl_runner.py --dry-run → then a real run  (Stage 5: verify)
```

---

## Stage 0 — Understand the schema

Before writing anything, load [`schema.json`](./schema.json) and
[`SCHEMA.md`](./SCHEMA.md). Key facts the YAML must honour:

- **Required top-level keys:** `dataset`, `input_features`, `output_features`.
- `dataset` needs `splits.train` **and** `splits.test`; for `format: croissant`
  it also needs `source` (the Croissant JSON-LD file).
- `input_features` / `output_features` items each need at least a `name`
  (a column in the data) and should carry a Ludwig `type`.
- Start from [`examples/iris_croissant_workflow.yaml`](./examples/iris_croissant_workflow.yaml)
  and adapt it — do **not** write from a blank file.

---

## Stage 1 — Discover datasets

Use [`dataset_discovery.py`](./dataset_discovery.py) to search the Hugging Face
Hub, score candidates by quality + popularity, fetch their Croissant metadata into
`dataset/metadata/`, and embed them into a local vector store.

Translate the goal into a category + keywords. Price prediction is a regression,
so scope to the `tabular-regression` task category and add keywords:

```bash
# Pull + score + embed candidate datasets (writes dataset/discovery_index.json
# and dataset/vector_store/, plus dataset/metadata/<id>.croissant.json).
uv run dataset_discovery.py index --category tabular-regression --query "grocery price uk" --limit 25
```

Useful `index` flags: `--min-downloads N` (quality floor), `--sort likes|downloads`,
`--refresh` (re-fetch + re-embed), `--embed-model`, `--no-embed` (skip vectors).

---

## Stage 2 — Choose a dataset

`search` is **semantic by default** (embeds the query, ANN over the vector store,
then re-ranks with `alpha*semantic + (1-alpha)*quality_score`). Filter to datasets
the runner can actually consume:

```bash
uv run dataset_discovery.py search "expected retail price of a UK grocery item" \
    --category tabular-regression --runner-ready --limit 10
```

If you populated `dataset/metadata/` with `crawl` (which does **not** embed), run
`search --refresh` once to embed the new metadata into the vector store before
searching (`--refresh` with no query only builds embeddings, then exits).

Read the ranked output and pick a dataset that is:

- **`runner_ready`** — has a direct CSV `FileObject` (`[runner-ready]` tag). This
  is the strongest signal it will train without extra work.
- **relevant** — high semantic `sim` and a schema with a price-like target.
- **reputable** — non-trivial `dl`/`likes` and a real description.

> **If nothing is `runner_ready`** (common — HF mostly ships parquet `FileSet`s):
> either drop `--runner-ready` and pick the most relevant dataset, then author a
> small Croissant metadata file pointing at a **direct CSV** mirror (exactly like
> [`dataset/metadata/iris_croissant.json`](./dataset/metadata/iris_croissant.json),
> whose `distribution` points at a raw GitHub CSV) and reference *that* from the
> workflow. Note the substitution in a comment.

The chosen dataset's metadata lives at the `source:` path printed in the result
(`dataset/metadata/<id>.croissant.json`).

---

## Stage 3 — Choose input/output features

`inspect` the chosen dataset to read its schema without opening the raw JSON-LD.
It resolves an id via the local index → on-disk metadata → a live Hub fetch, or
takes a Croissant file path directly:

```bash
uv run dataset_discovery.py inspect AlicanKiraz0/Cybersecurity-Dataset-Fenrir-v2.1
```

It prints the description, keywords, `runner_ready`, the per-recordSet schema
(the largest non-split recordSet is marked `*primary`), the distribution files,
and an example CSV. Column names come from each `field`'s `name`, else its
`source.extract.column`, else the `@id` tail — most HF fields have `name: null`
and carry the real column in `source.extract.column`. Add `--json` for a
machine-readable report or `--csv`/`--csv-rows N` for just the example CSV.

Each `field` has a column name and a `dataType`. The middle column is the compact
label `inspect` prints; map it (or the raw `dataType`) to a Ludwig type:

| Croissant `dataType`            | `inspect` type | Ludwig `type` | Notes                                  |
|---------------------------------|----------------|---------------|----------------------------------------|
| `sc:Float`, `cr:Float{16,32,64}`| `float`        | `number`      | prices, weights, quantities            |
| `sc:Integer`, `cr:Int{8..64}`   | `integer`      | `number`      | counts; `category` if it's an ID/label |
| `sc:Boolean`                    | `boolean`      | `binary`      |                                        |
| `sc:Text`                       | `string`       | `category`    | low-cardinality labels (store, brand)  |
| `sc:Text` (free-form)           | `string`       | `text`        | product descriptions / names           |
| `sc:Date`, `sc:DateTime`        | `date`/`datetime` | `date`     |                                        |
| `sc:ImageObject`/`AudioObject`/`VideoObject` | `image`/`audio`/`video` | `image`/`audio` | media columns; often a file ref |

Note `inspect` collapses `sc:Text` to `string` for both label-like and free-form
columns, so the `category` vs `text` call is still yours (see below).

Then decide:

- **`output_features`** — the prediction target. For "expected price" pick the
  price column as a single `number` output.
- **`input_features`** — the predictive columns (item name, category, brand,
  store, size/weight, …). **Exclude** the target, free-text IDs, and anything
  that leaks the answer.
- When a type is ambiguous (e.g. a high-cardinality text column that could be
  `category` *or* `text`), pick one and **leave a comment** explaining the choice.

---

## Stage 4 — Write the workflow YAML

Author `examples/<goal-slug>_workflow.yaml` following the schema and the iris
example's stage structure. For the grocery-price goal:

```yaml
name: uk_grocery_price

# ─── STAGE 1: retrieve (Croissant → real download) ───────────────────
dataset:
  format: croissant
  source: ./dataset/metadata/<chosen-dataset>.croissant.json
  splits:
    train: <train-file>.csv      # a filename matched against the distribution
    test:  <test-file>.csv       # same file is OK for a smoke test (optimistic eval)
  cache_dir: ./dataset/

# ─── STAGE 2: features (explicit — chosen in Stage 3) ────────────────
input_features:
  - name: item_name
    type: text
  - name: category
    type: category
  - name: store
    type: category
  - name: pack_size_g
    type: number

output_features:
  - name: price_gbp
    type: number                 # regression target: expected price in £

# ─── STAGE 3: architecture (optional Ludwig block) ───────────────────
combiner:
  type: concat
  num_fc_layers: 2
  output_size: 64
  dropout: 0.1

# ─── STAGE 4: training hyperparameters ───────────────────────────────
trainer:
  epochs: 20
  batch_size: 64
  learning_rate: 0.001
  early_stop: 5

# ─── STAGE 5: evaluate ───────────────────────────────────────────────
evaluation:
  metrics: [mean_squared_error, mean_absolute_error, r2]   # number-feature metrics

# ─── STAGE 6: outputs ────────────────────────────────────────────────
output:
  dir: ./output/uk-grocery-price
  save_model: true
```

Rules for this stage:

- Replace every `<placeholder>` with real values from the chosen Croissant.
- Feature `name`s must match the dataset columns **exactly**.
- Pick metrics valid for the output type — regression uses
  `mean_squared_error` / `mean_absolute_error` / `r2`, *not* `accuracy`.
- Keep the six-stage comment headers so the file stays self-documenting.

---

## Stage 5 — Verify

Always dry-run first (parses, slices the Ludwig config, resolves paths — no
download, no training):

```bash
uv run dsl_runner.py examples/<goal-slug>_workflow.yaml --dry-run
```

Fix any `[error]` (missing block, bad split name, unmatched Croissant filename),
then do a real run to confirm it trains and evaluates:

```bash
uv run dsl_runner.py examples/<goal-slug>_workflow.yaml
```

A run writes a codename directory under `output.dir` containing `config.yaml`,
the downloaded splits, `_ludwig_train/`, `evaluation.json`, and `model/`.

**Done when:** the YAML is saved in `examples/`, `--dry-run` is clean, and a real
run produces an `evaluation.json` with sensible regression metrics.

---

## Definition of done (checklist)

- [ ] Goal mapped to a category + query; `index` run populated the local store.
- [ ] A relevant, reputable, preferably `runner_ready` dataset chosen via `search`.
- [ ] Input/output features taken from the Croissant `recordSet`, target excluded
      from inputs, ambiguous types commented.
- [ ] `examples/<slug>_workflow.yaml` written, schema-valid, columns matched exactly.
- [ ] `dsl_runner.py --dry-run` clean; a real run yields `evaluation.json`.
