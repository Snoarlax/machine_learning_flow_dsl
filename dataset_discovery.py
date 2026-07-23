"""
dataset_discovery.py

Discovery layer for the dsl_runner workflow: search the public dataset
ecosystem for Croissant metadata, score each candidate by quality +
popularity, and store the metadata locally in a searchable index so a
workflow's `dataset.source` can point at an indexed Croissant file.

Source of truth is the Hugging Face Hub. Every dataset there exposes:

    list API       https://huggingface.co/api/datasets?search=...&filter=...
                   -> id, downloads, likes, tags, cardData, lastModified
    croissant view https://huggingface.co/api/datasets/<id>/croissant
                   -> Croissant JSON-LD (the same shape dsl_runner consumes)

The list API's `filter=task_categories:<cat>` and `search=<q>` parameters give
category-scoped indexing; `downloads`/`likes` give popularity; the card
metadata (description/license/task_categories) plus recency give quality. Each
indexed record also records whether it is *runner_ready* - i.e. its Croissant
distribution has a direct CSV FileObject that dsl_runner can actually download
(HF often exposes only auto-converted parquet FileSets, which the runner's
conservative resolver rejects).

Subcommands:

    index    search the Hub, fetch + store Croissant metadata, (re)build the
             local index, ranked by score.
    search   query the *local* index by keyword and/or category, ranked.
             `--refresh` (re)builds embeddings from the local index first.
    inspect  summarise one dataset's Croissant into a compact schema,
             description and example CSV (the first look after discovery).
    crawl    bulk-download EVERY dataset's Croissant metadata, most-downloaded
             first - rate-limited, resumable, meant to run unattended for hours.

stdlib only (urllib + json) for index/crawl; sentence-transformers + lancedb are
lazily imported only for semantic search. Mirrors dsl_runner.py's logging.

Usage:
    uv run dataset_discovery.py index --query "grocery price" --limit 25
    uv run dataset_discovery.py search "grocery" --category tabular-regression
    uv run dataset_discovery.py crawl --delay 1.0          # download everything
    uv run dataset_discovery.py crawl --min-downloads 100  # stop at the long tail
"""

import argparse
import importlib.machinery
import importlib.util
import json
import math
import re
import sys
import textwrap
import time
import types
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

# ---------------------------------------------------------------
# Logging helpers - same [info]/[ok]/[warn]/[error] convention as
# dsl_runner.py / run_ludwig.sh (every heuristic is a visible message).
# ---------------------------------------------------------------
_TTY = sys.stdout.isatty()
_C = {
    "red": "\033[0;31m", "green": "\033[0;32m", "yellow": "\033[0;33m",
    "blue": "\033[0;34m", "bold": "\033[1m", "dim": "\033[2m", "reset": "\033[0m",
} if _TTY else {k: "" for k in ("red", "green", "yellow", "blue", "bold", "dim", "reset")}

# Diagnostics ([info]/[ok]/[warn]/[error]) always go to stderr so that stdout
# stays a clean channel for the actual payload - the human-readable listings and,
# crucially, the `--json` output that llm_harness.py captures and parses.
def log_info(msg): print(f"{_C['blue']}[info]{_C['reset']} {msg}", file=sys.stderr)
def log_ok(msg):   print(f"{_C['green']}[ok]{_C['reset']} {msg}", file=sys.stderr)
def log_warn(msg): print(f"{_C['yellow']}[warn]{_C['reset']} {msg}", file=sys.stderr)
def log_err(msg):  print(f"{_C['red']}[error]{_C['reset']} {msg}", file=sys.stderr)


# ---------------------------------------------------------------
# Storage layout
# ---------------------------------------------------------------
HF_API = "https://huggingface.co/api/datasets"
HF_DATASET_URL = "https://huggingface.co/datasets"
DEFAULT_STORE = Path("dataset")
METADATA_SUBDIR = "metadata"
INDEX_FILENAME = "discovery_index.json"
_UA = "dsl-runner-dataset-discovery/1.0 (+https://local/ludwig_models)"


def metadata_dir(store):
    return Path(store) / METADATA_SUBDIR


def index_path(store):
    return Path(store) / INDEX_FILENAME


def _safe_stem(dataset_id):
    """author/name -> author__name, filesystem safe."""
    return re.sub(r"[^A-Za-z0-9._-]", "_", dataset_id.replace("/", "__"))


# ---------------------------------------------------------------
# Hugging Face Hub access (stdlib urllib)
# ---------------------------------------------------------------
def _http_json(url):
    req = urllib.request.Request(url, headers={"User-Agent": _UA, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read())


def hf_search(query=None, category=None, limit=25, sort="downloads"):
    """
    Query the HF datasets list API. `search` is a free-text keyword filter;
    `filter=task_categories:<cat>` scopes to a category. Results come back
    sorted by popularity (downloads, desc) so the network cost is spent on
    the most-worthwhile candidates first.
    """
    params = {
        "sort": sort,
        "direction": "-1",
        "limit": str(limit),
        "full": "true",
    }
    if query:
        params["search"] = query
    if category:
        # HF encodes category membership as a `task_categories:<cat>` tag.
        params["filter"] = f"task_categories:{category}"
    url = f"{HF_API}?{urllib.parse.urlencode(params)}"
    log_info(f"searching Hugging Face Hub: {url}")
    data = _http_json(url)
    if not isinstance(data, list):
        raise ValueError(f"unexpected HF list response (not an array): {type(data)}")
    return data


def hf_croissant(dataset_id):
    """Fetch the Croissant JSON-LD view of one dataset."""
    url = f"{HF_API}/{dataset_id}/croissant"
    return _http_json(url)


def hf_dataset_info(dataset_id):
    """Fetch one dataset's Hub metadata by exact id - same shape as a hf_search
    hit (id/author/downloads/likes/tags/...). Used by `add` to pull in a dataset
    the operator already knows about, bypassing search/category filtering."""
    url = f"{HF_API}/{dataset_id}?full=true"
    return _http_json(url)


# ---------------------------------------------------------------
# Rate-limited, resumable bulk access (for the `crawl` subcommand)
# ---------------------------------------------------------------
_BACKOFF_START = 30.0     # seconds; doubles on each retry
_BACKOFF_MAX = 600.0
_RETRY_CODES = {429, 500, 502, 503, 504}


def _fetch_json_retry(url, max_retries=8):
    """
    GET JSON with polite backoff. Returns (data, headers). On 429/5xx it honours
    a `Retry-After` header when present, else exponential backoff; on transient
    network errors it also backs off and retries. Raises only after exhausting
    retries or on a non-retryable HTTP error.
    """
    backoff = _BACKOFF_START
    for attempt in range(1, max_retries + 1):
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": _UA, "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                return json.loads(resp.read()), resp.headers
        except urllib.error.HTTPError as e:
            if e.code in _RETRY_CODES and attempt < max_retries:
                ra = e.headers.get("Retry-After") if e.headers else None
                wait = float(ra) if (ra and str(ra).isdigit()) else backoff
                log_warn(f"HTTP {e.code} on {url} - waiting {wait:.0f}s "
                         f"(attempt {attempt}/{max_retries})")
                time.sleep(wait)
                backoff = min(backoff * 2, _BACKOFF_MAX)
                continue
            raise
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            if attempt < max_retries:
                log_warn(f"network error on {url} ({e}) - retrying in {backoff:.0f}s "
                         f"(attempt {attempt}/{max_retries})")
                time.sleep(backoff)
                backoff = min(backoff * 2, _BACKOFF_MAX)
                continue
            raise
    raise RuntimeError(f"gave up fetching {url} after {max_retries} retries")


def _parse_next_link(headers):
    """Cursor pagination: pull the rel="next" URL out of the HTTP Link header."""
    link = headers.get("Link") or headers.get("link")
    if not link:
        return None
    for part in link.split(","):
        bits = part.split(";")
        if len(bits) >= 2 and 'rel="next"' in bits[1]:
            return bits[0].strip().lstrip("<").rstrip(">")
    return None


def hf_iter_datasets(sort="downloads", direction="-1", page_limit=100, delay=1.0):
    """Yield every dataset on the Hub in `sort` order, following Link-header
    cursor pagination, sleeping `delay` seconds between pages."""
    params = urllib.parse.urlencode({
        "sort": sort, "direction": direction, "limit": page_limit, "full": "true"})
    url = f"{HF_API}?{params}"
    page = 0
    while url:
        data, headers = _fetch_json_retry(url)
        if not isinstance(data, list):
            raise ValueError(f"unexpected HF list response (not an array): {type(data)}")
        page += 1
        for ds in data:
            yield ds
        url = _parse_next_link(headers)
        if url:
            time.sleep(delay)


# ---------------------------------------------------------------
# Metadata extraction
# ---------------------------------------------------------------
def _tag_values(tags, prefix):
    """Pull values out of HF's flat `prefix:value` tag list."""
    out = []
    for t in tags or []:
        if isinstance(t, str) and t.startswith(prefix + ":"):
            out.append(t.split(":", 1)[1])
    return out


def extract_categories(ds):
    """task_categories from cardData (preferred) falling back to flat tags."""
    card = ds.get("cardData") or {}
    cats = card.get("task_categories")
    if isinstance(cats, str):
        cats = [cats]
    if not cats:
        cats = _tag_values(ds.get("tags"), "task_categories")
    return sorted({c for c in (cats or []) if c})


def distribution_summary(croissant):
    """
    Condense the Croissant `distribution` into small records and decide
    whether dsl_runner can consume it. runner_ready == there is at least one
    direct CSV FileObject with a contentUrl (the resolver rejects FileSets).
    """
    dist = croissant.get("distribution", [])
    if isinstance(dist, dict):
        dist = [dist]
    summary, runner_ready = [], False
    for e in dist:
        etype = str(e.get("@type", ""))
        etype_short = etype.split("/")[-1].split(":")[-1].lower()
        enc = (e.get("encodingFormat") or "").lower()
        content_url = e.get("contentUrl") or e.get("contentURL")
        name = e.get("name") or e.get("@id")
        summary.append({
            "name": name,
            "type": etype_short,
            "encodingFormat": e.get("encodingFormat"),
            "contentUrl": content_url,
        })
        if etype_short == "fileobject" and content_url and (
            "csv" in enc or str(name or "").lower().endswith(".csv")
        ):
            runner_ready = True
    return summary, runner_ready


# ---------------------------------------------------------------
# Quality + popularity scoring (transparent, weighted 0..1 components)
# ---------------------------------------------------------------
# Weights sum to 1.0. Each component is normalized to [0, 1] so the blended
# score is comparable across datasets and the breakdown stays inspectable.
_WEIGHTS = {
    "downloads": 0.40,   # popularity - monthly downloads (log-scaled)
    "likes": 0.20,       # popularity - community likes (log-scaled)
    "completeness": 0.20,  # quality - has description / license / categories / card
    "recency": 0.10,     # quality - how recently it was updated
    "runner_ready": 0.10,  # quality - usable by dsl_runner as-is (direct CSV)
}


def _recency_component(last_modified):
    """1.0 for a fresh update, decaying with a ~365-day half-life."""
    if not last_modified:
        return 0.0
    try:
        ts = datetime.fromisoformat(last_modified.replace("Z", "+00:00"))
    except (ValueError, AttributeError):
        return 0.0
    age_days = (datetime.now(timezone.utc) - ts).total_seconds() / 86400.0
    return 0.5 ** (max(age_days, 0.0) / 365.0)


def score_dataset(ds, categories, runner_ready):
    """Return (score, components) - a blended quality+popularity score in [0,1]."""
    downloads = ds.get("downloads") or 0
    likes = ds.get("likes") or 0
    card = ds.get("cardData") or {}

    completeness = sum([
        bool((ds.get("description") or "").strip()),
        bool(card.get("license") or _tag_values(ds.get("tags"), "license")),
        bool(categories),
        bool(card),  # a populated card is itself a maintenance signal
    ]) / 4.0

    components = {
        # 1e6 downloads -> 1.0 ; 1e3 likes -> 1.0
        "downloads": min(math.log10(downloads + 1) / 6.0, 1.0),
        "likes": min(math.log10(likes + 1) / 3.0, 1.0),
        "completeness": completeness,
        "recency": _recency_component(ds.get("lastModified")),
        "runner_ready": 1.0 if runner_ready else 0.0,
    }
    score = sum(_WEIGHTS[k] * v for k, v in components.items())
    return round(score, 4), {k: round(v, 4) for k, v in components.items()}


# ---------------------------------------------------------------
# Index persistence
# ---------------------------------------------------------------
def load_index(store):
    p = index_path(store)
    if not p.is_file():
        return {}
    with open(p) as f:
        data = json.load(f)
    # index is stored as a list on disk (stable, diff-friendly); key by id here
    return {rec["id"]: rec for rec in data.get("datasets", [])}


def save_index(store, records):
    p = index_path(store)
    p.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(records.values(), key=lambda r: r.get("score", 0), reverse=True)
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "count": len(ordered),
        "weights": _WEIGHTS,
        "datasets": ordered,
    }
    with open(p, "w") as f:
        json.dump(payload, f, indent=2)
    return p


def build_record(ds, croissant, metadata_rel_path):
    dataset_id = ds["id"]
    categories = extract_categories(ds)
    dist, runner_ready = distribution_summary(croissant)
    score, components = score_dataset(ds, categories, runner_ready)
    desc = (ds.get("description") or "").strip().replace("\n", " ")
    return {
        "id": dataset_id,
        "title": croissant.get("name") or dataset_id,
        "author": ds.get("author"),
        "url": f"{HF_DATASET_URL}/{dataset_id}",
        "categories": categories,
        "modalities": _tag_values(ds.get("tags"), "modality"),
        "formats": _tag_values(ds.get("tags"), "format"),
        "size_categories": _tag_values(ds.get("tags"), "size_categories"),
        "downloads": ds.get("downloads") or 0,
        "likes": ds.get("likes") or 0,
        "last_modified": ds.get("lastModified"),
        "description": desc[:300],
        "score": score,
        "score_components": components,
        "runner_ready": runner_ready,
        "metadata_path": metadata_rel_path,
        "distribution": dist,
        "indexed_at": datetime.now(timezone.utc).isoformat(),
    }


# ---------------------------------------------------------------
# Embedding + vector store (LanceDB) - heavy deps lazily imported so the
# lexical `search --lexical` and `index --no-embed` paths stay dep-light
# (mirrors dsl_runner.py's lazy `LudwigModel` import).
# ---------------------------------------------------------------
DEFAULT_EMBED_MODEL = "all-MiniLM-L6-v2"
VECTOR_SUBDIR = "vector_store"
VECTOR_TABLE = "datasets"
VECTOR_META_FILENAME = "meta.json"

_embedder_cache = {}


def vector_dir(store):
    return Path(store) / VECTOR_SUBDIR


def _vector_meta_path(store):
    return vector_dir(store) / VECTOR_META_FILENAME


def read_vector_meta(store):
    p = _vector_meta_path(store)
    if not p.is_file():
        return None
    with open(p) as f:
        return json.load(f)


def write_vector_meta(store, model_name, dim):
    p = _vector_meta_path(store)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w") as f:
        json.dump({"embedding_model": model_name, "dim": dim}, f, indent=2)


def _neutralize_torchcodec():
    """
    sentence-transformers 5.x unconditionally imports `torchcodec` for its
    audio/video modality support. On this ROCm setup torchcodec is pulled in
    transitively (via torchaudio) but its native lib can't load (it needs CUDA
    `libnvrtc`), and it raises a *RuntimeError* that st's `except (ImportError,
    OSError)` guard does not catch - so `import sentence_transformers` dies even
    for text-only embeddings.

    We can't drop to st<5 (ludwig requires transformers>=5), and there is no
    ROCm torchcodec build, so if torchcodec is installed-but-unloadable we swap
    it for an inert stub before st imports it. Text embeddings never decode
    audio/video, so the stub is never exercised. No-op if torchcodec is absent
    or loads fine.
    """
    if importlib.util.find_spec("torchcodec") is None or "torchcodec" in sys.modules:
        return
    try:
        import torchcodec  # noqa: F401  - loads fine, leave it alone
        return
    except Exception as e:
        log_warn(f"torchcodec present but failed to load ({type(e).__name__}); "
                 f"stubbing it out (unused for text embeddings).")
    stub = types.ModuleType("torchcodec")
    stub.__spec__ = importlib.machinery.ModuleSpec("torchcodec", loader=None, is_package=True)
    stub.__path__ = []
    decoders = types.ModuleType("torchcodec.decoders")
    decoders.__spec__ = importlib.machinery.ModuleSpec("torchcodec.decoders", loader=None)

    class _Unavailable:  # placeholder for AudioDecoder / VideoDecoder
        pass

    decoders.AudioDecoder = _Unavailable
    decoders.VideoDecoder = _Unavailable
    stub.decoders = decoders
    sys.modules["torchcodec"] = stub
    sys.modules["torchcodec.decoders"] = decoders


def _load_embedder(model_name):
    """Lazily construct (and cache) a SentenceTransformer."""
    if model_name not in _embedder_cache:
        _neutralize_torchcodec()  # must run before importing sentence_transformers
        from sentence_transformers import SentenceTransformer  # lazy import
        log_info(f"loading embedding model '{model_name}' (first run downloads it)")
        _embedder_cache[model_name] = SentenceTransformer(model_name)
    return _embedder_cache[model_name]


def embed_texts(texts, model_name):
    """Encode texts -> list[list[float]], L2-normalized (cosine == inner product)."""
    model = _load_embedder(model_name)
    vecs = model.encode(list(texts), normalize_embeddings=True, show_progress_bar=False)
    return [list(map(float, v)) for v in vecs]


def _recordset_field_text(croissant):
    """Column names (+descriptions) from the Croissant recordSet(s) - high signal."""
    parts = []
    rs = croissant.get("recordSet", [])
    if isinstance(rs, dict):
        rs = [rs]
    for record_set in rs:
        fields = record_set.get("field", [])
        if isinstance(fields, dict):
            fields = [fields]
        for fld in fields:
            name = fld.get("name")
            desc = fld.get("description")
            if name:
                parts.append(f"{name}: {desc}" if desc else str(name))
    return parts


def embedding_document(record, croissant):
    """
    Build one compact text document per dataset from the semantically
    meaningful fields. Deliberately NOT the raw JSON (verbose + noisy); the
    recordSet column names carry a lot of signal for "map X -> Y" intent.
    """
    keywords = croissant.get("keywords")
    if isinstance(keywords, str):
        keywords = [keywords]
    parts = [record.get("title") or record.get("id")]
    if record.get("author"):
        parts.append(f"by {record['author']}")
    desc = record.get("description") or croissant.get("description")
    if desc:
        parts.append(desc)
    if record.get("categories"):
        parts.append("categories: " + ", ".join(record["categories"]))
    if record.get("modalities"):
        parts.append("modalities: " + ", ".join(record["modalities"]))
    if keywords:
        parts.append("keywords: " + ", ".join(str(k) for k in keywords))
    cols = _recordset_field_text(croissant)
    if cols:
        parts.append("columns: " + "; ".join(cols))
    return "\n".join(p for p in parts if p)


def _vector_row(record, vector):
    """Flatten an index record + its embedding into a LanceDB row. The scalar
    columns mirror index fields so `.where(...)` can filter without a JSON join."""
    return {
        "id": record["id"],
        "vector": vector,
        "title": record.get("title") or record["id"],
        "description": record.get("description") or "",
        "categories_str": ",".join(record.get("categories") or []),
        "runner_ready": bool(record.get("runner_ready")),
        "downloads": int(record.get("downloads") or 0),
        "score": float(record.get("score") or 0.0),
        "metadata_path": record.get("metadata_path") or "",
    }


def _table_names(db):
    """Table names as a plain list, across lancedb versions: newer releases
    return a paginated object exposing `.tables`, older ones a bare list."""
    result = db.list_tables()
    return list(getattr(result, "tables", result))


def upsert_vectors(store, records, croissant_by_id, model_name):
    """Embed each record's document and upsert into LanceDB, keyed by id
    (idempotent via merge_insert). Returns the number of rows written."""
    if not records:
        return 0
    docs = [embedding_document(r, croissant_by_id[r["id"]]) for r in records]
    vectors = embed_texts(docs, model_name)
    dim = len(vectors[0])
    rows = [_vector_row(r, v) for r, v in zip(records, vectors)]

    import lancedb  # lazy import
    vdir = vector_dir(store)
    vdir.mkdir(parents=True, exist_ok=True)
    db = lancedb.connect(str(vdir))
    if VECTOR_TABLE in _table_names(db):
        (db.open_table(VECTOR_TABLE)
           .merge_insert("id")
           .when_matched_update_all()
           .when_not_matched_insert_all()
           .execute(rows))
    else:
        db.create_table(VECTOR_TABLE, data=rows)
    write_vector_meta(store, model_name, dim)
    return len(rows)


def _open_vector_table(store):
    """Return an opened LanceDB table, or None if the store isn't built yet."""
    vdir = vector_dir(store)
    if not vdir.exists():
        return None
    import lancedb  # lazy import
    db = lancedb.connect(str(vdir))
    if VECTOR_TABLE not in _table_names(db):
        return None
    return db.open_table(VECTOR_TABLE)


def existing_vector_ids(store):
    """Ids already present in the vector store (empty set if not built yet).
    Lets a refresh embed only the datasets that aren't vectorised yet."""
    tbl = _open_vector_table(store)
    if tbl is None:
        return set()
    try:
        return set(tbl.to_arrow().column("id").to_pylist())
    except Exception as e:
        log_warn(f"could not read existing vector ids ({e}); will re-embed all")
        return set()


def refresh_embeddings(store, batch_size=256):
    """(Re)build the vector store from the on-disk index + saved Croissant JSON,
    embedding every dataset in the index that isn't vectorised yet. This is what
    turns a `crawl`ed corpus into searchable vectors without re-hitting the Hub.
    Reuses the store's existing embedding model so dimensions stay consistent.
    Returns the number of datasets embedded."""
    index = load_index(store)
    if not index:
        log_err(f"no index at {index_path(store)} - run `crawl` or `index` first")
        return 0

    meta = read_vector_meta(store)
    model_name = meta["embedding_model"] if meta else DEFAULT_EMBED_MODEL
    existing = existing_vector_ids(store)

    records = [r for r in sorted(index.values(),
                                 key=lambda r: r.get("score", 0), reverse=True)
               if r["id"] not in existing]
    if not records:
        log_ok(f"vector store already up to date ({len(existing)} embedded)")
        return 0

    log_info(f"embedding {len(records)} new datasets with '{model_name}' "
             f"({len(existing)} already embedded, batch={batch_size})")

    total = missing = 0
    pending, croissant_by_id = [], {}

    def flush():
        nonlocal total
        if not pending:
            return
        total += upsert_vectors(store, pending, croissant_by_id, model_name)
        log_ok(f"embedded {total}/{len(records)} ...")
        pending.clear()
        croissant_by_id.clear()

    for rec in records:
        mp = rec.get("metadata_path")
        p = Path(mp) if mp else None
        if not p or not p.is_file():
            missing += 1
            continue
        try:
            with open(p) as f:
                croissant_by_id[rec["id"]] = json.load(f)
        except Exception as e:
            log_warn(f"skip {rec['id']}: cannot read {p} ({e})")
            missing += 1
            continue
        pending.append(rec)
        if len(pending) >= batch_size:
            flush()
    flush()

    if missing:
        log_warn(f"{missing} records skipped (metadata file missing/unreadable)")
    log_ok(f"embedded {total} datasets -> {vector_dir(store)}")
    return total


# ---------------------------------------------------------------
# Subcommand: index
# ---------------------------------------------------------------
def cmd_index(args):
    store = Path(args.store)
    meta_dir = metadata_dir(store)
    meta_dir.mkdir(parents=True, exist_ok=True)

    if not args.query and not args.category:
        log_err("index needs at least one of --query or --category")
        return 2

    try:
        candidates = hf_search(
            query=args.query, category=args.category,
            limit=args.limit, sort=args.sort,
        )
    except Exception as e:
        log_err(f"Hub search failed: {e}")
        return 1
    log_ok(f"{len(candidates)} candidate datasets from the Hub")

    index = load_index(store)
    added, skipped, failed = 0, 0, 0
    new_records, croissant_by_id = [], {}

    for ds in candidates:
        dataset_id = ds.get("id")
        if not dataset_id:
            continue
        if ds.get("gated") or ds.get("private") or ds.get("disabled"):
            log_warn(f"skip {dataset_id}: gated/private/disabled")
            skipped += 1
            continue
        if ds.get("downloads", 0) < args.min_downloads:
            skipped += 1
            continue
        if dataset_id in index and not args.refresh:
            log_info(f"already indexed (use --refresh to update): {dataset_id}")
            skipped += 1
            continue

        try:
            croissant = hf_croissant(dataset_id)
        except Exception as e:
            log_warn(f"skip {dataset_id}: could not fetch Croissant metadata ({e})")
            failed += 1
            continue

        meta_file = meta_dir / f"{_safe_stem(dataset_id)}.croissant.json"
        with open(meta_file, "w") as f:
            json.dump(croissant, f, indent=2)

        record = build_record(ds, croissant, str(meta_file))
        index[dataset_id] = record
        new_records.append(record)
        croissant_by_id[dataset_id] = croissant
        added += 1
        ready = f"{_C['green']}runner-ready{_C['reset']}" if record["runner_ready"] else f"{_C['dim']}parquet-only{_C['reset']}"
        log_ok(f"indexed {dataset_id}  score={record['score']:.3f}  "
               f"dl={record['downloads']}  likes={record['likes']}  {ready}")

    p = save_index(store, index)
    log_ok(f"index now holds {len(index)} datasets -> {p}")

    # --- embed the new/refreshed records into the vector store ---
    if args.no_embed:
        log_info("--no-embed: skipping vector-store embedding")
    elif new_records:
        try:
            n = upsert_vectors(store, new_records, croissant_by_id, args.embed_model)
            log_ok(f"embedded {n} datasets into vector store -> {vector_dir(store)} "
                   f"(model: {args.embed_model})")
        except Exception as e:
            log_err(f"embedding failed ({e}). Index is saved; rerun with --refresh "
                    f"to retry embeddings, or use `search --lexical`.")
            log_info(f"added={added} skipped={skipped} failed={failed}")
            return 1

    log_info(f"added={added} skipped={skipped} failed={failed}")
    return 0


# ---------------------------------------------------------------
# Subcommand: add - fetch + store exactly one dataset by exact id, regardless
# of what `search` would rank it. The escape hatch for "I already know the
# dataset I want" - `index`/`search` only ever surface what a query+category
# happened to match, so a relevant-but-oddly-tagged dataset can be impossible
# to reach through search alone.
# ---------------------------------------------------------------
def cmd_add(args):
    store = Path(args.store)
    meta_dir = metadata_dir(store)
    meta_dir.mkdir(parents=True, exist_ok=True)
    dataset_id = args.dataset

    index = load_index(store)
    if dataset_id in index and not args.refresh:
        record = index[dataset_id]
        log_info(f"already indexed (use --refresh to update): {dataset_id}")
    else:
        try:
            ds = hf_dataset_info(dataset_id)
        except Exception as e:
            log_err(f"could not fetch Hub info for '{dataset_id}': {e}")
            return 1
        if ds.get("gated") or ds.get("private") or ds.get("disabled"):
            log_err(f"'{dataset_id}' is gated/private/disabled - cannot use it directly")
            return 1

        try:
            croissant = hf_croissant(dataset_id)
        except Exception as e:
            log_err(f"could not fetch Croissant metadata for '{dataset_id}': {e}")
            return 1

        meta_file = meta_dir / f"{_safe_stem(dataset_id)}.croissant.json"
        with open(meta_file, "w") as f:
            json.dump(croissant, f, indent=2)

        record = build_record(ds, croissant, str(meta_file))
        index[dataset_id] = record
        save_index(store, index)
        log_ok(f"added {dataset_id}  score={record['score']:.3f}  "
               f"dl={record['downloads']}  likes={record['likes']}")

        if not args.no_embed:
            try:
                meta = read_vector_meta(store)
                model_name = meta["embedding_model"] if meta else DEFAULT_EMBED_MODEL
                upsert_vectors(store, [record], {dataset_id: croissant}, model_name)
            except Exception as e:
                log_warn(f"embedding failed ({e}); dataset is stored but won't show up "
                         f"in `search` until embeddings are retried")

    if args.json:
        print(json.dumps(_hit_json(record, "score", record.get("score", 0.0)), indent=2))
    else:
        _print_hit(record, "score", record.get("score", 0.0))
    return 0


# ---------------------------------------------------------------
# Subcommand: search (semantic by default, --lexical opt-out)
# ---------------------------------------------------------------
def _matches(rec, query, category, runner_ready_only):
    if runner_ready_only and not rec.get("runner_ready"):
        return False
    if category and category not in rec.get("categories", []):
        return False
    if query:
        q = query.lower()
        hay = " ".join([
            rec.get("id", ""), rec.get("title", ""), rec.get("description", ""),
            " ".join(rec.get("categories", [])), " ".join(rec.get("modalities", [])),
        ]).lower()
        if q not in hay:
            return False
    return True


def _print_hit(rec, score_label, score_value, extra=""):
    ready = f"{_C['green']}[runner-ready]{_C['reset']}" if rec.get("runner_ready") \
        else f"{_C['dim']}[parquet-only]{_C['reset']}"
    print(f"\n  {_C['bold']}{rec['id']}{_C['reset']}  "
          f"{score_label}={_C['bold']}{score_value:.3f}{_C['reset']}  {extra}{ready}")
    print(f"    {_C['dim']}dl={rec.get('downloads')}  likes={rec.get('likes')}  "
          f"categories={','.join(rec.get('categories') or []) or '-'}{_C['reset']}")
    if rec.get("description"):
        print(f"    {rec['description'][:140]}")
    print(f"    {_C['dim']}source: {rec.get('metadata_path')}{_C['reset']}")


def _hit_json(rec, score_label, score_value, sim=None):
    """Same fields _print_hit shows, as a plain dict (for --json / scripting)."""
    return {
        "id": rec.get("id"),
        score_label: round(float(score_value), 4),
        "sim": round(float(sim), 4) if sim is not None else None,
        "runner_ready": bool(rec.get("runner_ready")),
        "downloads": rec.get("downloads"),
        "likes": rec.get("likes"),
        "categories": rec.get("categories") or [],
        "description": rec.get("description") or "",
        "metadata_path": rec.get("metadata_path"),
    }


def _lexical_search(args, index):
    hits = [r for r in index.values()
            if _matches(r, args.query, args.category, args.runner_ready)]
    hits.sort(key=lambda r: r.get("score", 0), reverse=True)
    hits = hits[:args.limit]
    if getattr(args, "json", False):
        print(json.dumps([_hit_json(r, "score", r.get("score", 0.0)) for r in hits], indent=2))
        return 0
    if not hits:
        log_warn("no matching datasets in the local index")
        return 0
    log_ok(f"{len(hits)} lexical match(es) (of {len(index)} indexed), ranked by score:")
    for r in hits:
        _print_hit(r, "score", r.get("score", 0.0))
    return 0


def _semantic_search(args, store, index, meta, table):
    if not args.query:
        log_warn("semantic search needs a query - listing by quality score instead")
        return _lexical_search(args, index)

    model_name = meta["embedding_model"]
    qvec = embed_texts([args.query], model_name)[0]
    if len(qvec) != meta.get("dim"):
        log_err(f"query embedding dim {len(qvec)} != stored dim {meta.get('dim')} - "
                f"vectors were built with a different model. Run "
                f"`dataset_discovery.py index --refresh` to rebuild embeddings.")
        return 1

    # Over-fetch so the category post-filter + hybrid re-rank has candidates.
    q = table.search(qvec).metric("cosine").limit(max(args.limit * 5, args.limit))
    if args.runner_ready:
        q = q.where("runner_ready = true")
    rows = q.to_list()

    results = []
    for row in rows:
        rec = index.get(row["id"])
        if rec is None:
            continue
        if args.category and args.category not in rec.get("categories", []):
            continue
        sim = 1.0 - float(row.get("_distance", 0.0))      # cosine metric
        quality = float(rec.get("score") or 0.0)
        hybrid = args.alpha * ((sim + 1.0) / 2.0) + (1.0 - args.alpha) * quality
        results.append((hybrid, sim, rec))

    results.sort(key=lambda t: t[0], reverse=True)
    results = results[:args.limit]
    if getattr(args, "json", False):
        print(json.dumps(
            [_hit_json(rec, "hybrid", hybrid, sim=sim) for hybrid, sim, rec in results],
            indent=2))
        return 0
    if not results:
        log_warn("no matching datasets in the vector store")
        return 0

    log_ok(f"{len(results)} semantic match(es) "
           f"(alpha={args.alpha}, model={model_name}), ranked by hybrid score:")
    for hybrid, sim, rec in results:
        _print_hit(rec, "hybrid", hybrid, extra=f"{_C['dim']}sim={sim:.3f}{_C['reset']}  ")
    return 0


def cmd_search(args):
    store = Path(args.store)
    index = load_index(store)
    if not index:
        log_err(f"no local index at {index_path(store)} - run `index` or `crawl` first")
        return 1

    if args.refresh:
        refresh_embeddings(store, batch_size=args.batch_size)
        if not args.query:
            return 0  # refresh-only: no query to run

    if not args.query:
        log_err("search needs a query (or pass --refresh to only (re)build embeddings)")
        return 2

    if args.lexical:
        return _lexical_search(args, index)

    # Semantic by default - but never error if the vector store isn't built;
    # fall back to the lexical path so `search` always works.
    meta = read_vector_meta(store)
    table = _open_vector_table(store) if meta else None
    if meta is None or table is None:
        log_warn("no vector store found - falling back to lexical search "
                 "(run `index` without --no-embed to enable semantic search)")
        return _lexical_search(args, index)

    return _semantic_search(args, store, index, meta, table)


# ---------------------------------------------------------------
# Subcommand: inspect - summarise one Croissant into a compact schema,
# description and example CSV so a human/LLM can judge a candidate at a
# glance (the first step after discovery, before wiring it into dsl_runner).
# stdlib only: reads a saved Croissant, or fetches one from the Hub.
# ---------------------------------------------------------------

# Croissant dataType token (sc:Text, cr:Float64, ...) -> compact schema type.
_TYPE_MAP = {
    "text": "string", "string": "string", "url": "url",
    "integer": "integer",
    "int8": "integer", "int16": "integer", "int32": "integer", "int64": "integer",
    "uint8": "integer", "uint16": "integer", "uint32": "integer", "uint64": "integer",
    "float": "float", "double": "float", "decimal": "float",
    "float16": "float", "float32": "float", "float64": "float",
    "boolean": "boolean", "bool": "boolean",
    "date": "date", "datetime": "datetime",
    "imageobject": "image", "audioobject": "audio", "videoobject": "video",
    "split": "split",
}

# Compact type -> a deterministic example cell for the synthesised CSV.
_EXAMPLE = {
    "string":   lambda c, i: f"{c or 'value'}_{i}",
    "integer":  lambda c, i: str(i),
    "float":    lambda c, i: f"{i + 0.5:.1f}",
    "boolean":  lambda c, i: "true" if i % 2 == 0 else "false",
    "date":     lambda c, i: f"2024-01-{i + 1:02d}",
    "datetime": lambda c, i: f"2024-01-{i + 1:02d}T00:00:00Z",
    "image":    lambda c, i: f"{c or 'image'}_{i}.jpg",
    "audio":    lambda c, i: f"{c or 'audio'}_{i}.wav",
    "video":    lambda c, i: f"{c or 'video'}_{i}.mp4",
    "url":      lambda c, i: f"https://example.com/{c or 'item'}/{i}",
    "split":    lambda c, i: ("train", "validation", "test")[i % 3],
}


def _norm_type(dt):
    """Croissant dataType (str, list, or None) -> compact type label. Lists pick
    the first non-split token (a field is often [cr:Split, sc:Text])."""
    if isinstance(dt, list):
        dt = next((t for t in dt if "split" not in str(t).lower()), dt[0] if dt else None)
    if not dt:
        return "string"
    token = str(dt).split("/")[-1].split(":")[-1].lower()
    return _TYPE_MAP.get(token, token)


def _field_column(fld):
    """Best column name for a Croissant field. Most HF fields have name==None and
    carry the real column in source.extract.column; fall back to the @id tail."""
    if fld.get("name"):
        return fld["name"]
    src = fld.get("source")
    if isinstance(src, dict):
        col = (src.get("extract") or {}).get("column")
        if col:
            return col
    return (fld.get("@id") or "field").split("/")[-1] or "field"


def _field_is_data_column(fld):
    """True if the field is backed by a real data column (source.extract.column).
    HF marks path-derived fields - notably the split indicator - with
    extract.fileProperty and no column; those don't exist in the actual data and
    must never be offered as trainable features."""
    src = fld.get("source")
    if isinstance(src, dict):
        extract = src.get("extract") or {}
        if extract.get("column"):
            return True
        if extract.get("fileProperty"):
            return False
    return True  # no source info: assume real (best-effort for non-HF Croissant)


def _example_value(type_label, col, i):
    fn = _EXAMPLE.get(type_label)
    return fn(col, i) if fn else "..."


def _recordset_schema(record_set):
    """One recordSet -> {name, description, is_split,
    fields:[{name,type,description,is_data_column}]}."""
    flds = record_set.get("field") or []
    if isinstance(flds, dict):
        flds = [flds]
    fields = [{
        "name": _field_column(f),
        "type": _norm_type(f.get("dataType")),
        "description": (f.get("description") or "").strip().replace("\n", " "),
        "is_data_column": _field_is_data_column(f),
    } for f in flds]
    dtype = str(record_set.get("dataType") or "").lower()
    return {
        "name": record_set.get("name") or record_set.get("@id") or "record_set",
        "description": (record_set.get("description") or "").strip(),
        "is_split": "split" in dtype,
        "fields": fields,
    }


def _recordset_to_csv(schema, raw_rs, rows):
    """Header + `rows` example rows. Uses the recordSet's inline `data` when it has
    some (real values), otherwise synthesises deterministic cells from each type."""
    import csv
    import io
    buf = io.StringIO()
    writer = csv.writer(buf)
    cols = [c["name"] for c in schema["fields"]]
    writer.writerow(cols)

    inline = (raw_rs or {}).get("data")
    if isinstance(inline, list) and inline:
        flds = raw_rs.get("field") or []
        if isinstance(flds, dict):
            flds = [flds]
        ids = [f.get("@id") for f in flds]
        for row in inline[:rows]:
            writer.writerow([row.get(fid, "") for fid in ids])
    else:
        for i in range(rows):
            writer.writerow([_example_value(c["type"], c["name"], i)
                             for c in schema["fields"]])
    return buf.getvalue().rstrip("\n")


def inspect_croissant(croissant, dataset_id=None, csv_rows=2):
    """Summarise a Croissant into a compact, serialisable inspection report:
    description, per-recordSet schema, distribution, and an example CSV built
    from the primary (largest non-split) recordSet."""
    dist, runner_ready = distribution_summary(croissant)
    rs = croissant.get("recordSet") or []
    if isinstance(rs, dict):
        rs = [rs]

    schemas = [_recordset_schema(r) for r in rs]
    pairs = list(zip(schemas, rs))
    # The data schema is the largest non-split recordSet (fall back to any).
    candidates = [(s, r) for s, r in pairs if s["fields"] and not s["is_split"]] \
        or [(s, r) for s, r in pairs if s["fields"]]
    primary_schema, primary_rs = max(
        candidates, key=lambda sr: len(sr[0]["fields"]), default=(None, None))

    keywords = croissant.get("keywords")
    if isinstance(keywords, str):
        keywords = [keywords]
    return {
        "id": dataset_id or croissant.get("name"),
        "title": croissant.get("name") or dataset_id,
        "url": croissant.get("url"),
        "license": croissant.get("license"),
        "keywords": keywords,
        "description": (croissant.get("description") or "").strip(),
        "runner_ready": runner_ready,
        "distribution": dist,
        "record_sets": schemas,
        "primary_record_set": primary_schema["name"] if primary_schema else None,
        "example_csv": (_recordset_to_csv(primary_schema, primary_rs, csv_rows)
                        if primary_schema else ""),
    }


def _load_croissant_target(store, target):
    """Resolve an `inspect` argument to (croissant, id): a file path, an id in
    the local index, the conventional on-disk path, or a live Hub fetch."""
    p = Path(target)
    if p.is_file():
        with open(p) as f:
            croissant = json.load(f)
        return croissant, croissant.get("name") or p.stem

    rec = load_index(store).get(target)
    if rec and rec.get("metadata_path") and Path(rec["metadata_path"]).is_file():
        with open(rec["metadata_path"]) as f:
            return json.load(f), target

    guess = metadata_dir(store) / f"{_safe_stem(target)}.croissant.json"
    if guess.is_file():
        with open(guess) as f:
            return json.load(f), target

    log_info(f"{target} not indexed locally; fetching Croissant from the Hub...")
    return hf_croissant(target), target


def _print_inspection(info):
    r, dim, blue = _C["reset"], _C["dim"], _C["blue"]
    print(f"\n{_C['green']}{info['title']}{r}  {dim}({info['id']}){r}")
    if info.get("url"):
        print(f"  {dim}{info['url']}{r}")
    meta = [f"runner_ready={'yes' if info['runner_ready'] else 'no'}"]
    if info.get("license"):
        meta.append(f"license={info['license']}")
    print(f"  {dim}{'  '.join(meta)}{r}")

    if info["description"]:
        print(f"\n{blue}description{r}")
        print(textwrap.fill(info["description"], width=88,
                            initial_indent="  ", subsequent_indent="  "))

    if info.get("keywords"):
        print(f"\n{blue}keywords{r}  {dim}{', '.join(map(str, info['keywords'][:12]))}{r}")

    for s in info["record_sets"]:
        if not s["fields"]:
            continue
        tag = f"{dim} (splits){r}" if s["is_split"] else ""
        star = f" {dim}*primary{r}" if s["name"] == info["primary_record_set"] else ""
        print(f"\n{blue}schema: {s['name']}{r}{tag}{star}  "
              f"{dim}{len(s['fields'])} fields{r}")
        for c in s["fields"]:
            desc = f"  {dim}{c['description'][:64]}{r}" if c["description"] else ""
            print(f"    {c['name']:<28} {c['type']:<9}{desc}")

    if info.get("distribution"):
        print(f"\n{blue}files{r}")
        for d in info["distribution"][:8]:
            fmt = d.get("encodingFormat") or d.get("type") or "?"
            print(f"    {dim}{d.get('type', ''):<11}{r}{d.get('name')}  {dim}{fmt}{r}")

    if info["example_csv"]:
        print(f"\n{blue}example csv{r} {dim}(from '{info['primary_record_set']}', "
              f"inline data if present else synthesised){r}")
        for line in info["example_csv"].splitlines():
            print(f"    {line}")
    print()


def cmd_inspect(args):
    store = Path(args.store)
    try:
        croissant, ds_id = _load_croissant_target(store, args.dataset)
    except Exception as e:
        log_err(f"could not load Croissant for '{args.dataset}': {e}")
        return 1

    info = inspect_croissant(croissant, dataset_id=ds_id, csv_rows=args.csv_rows)

    if args.json:
        print(json.dumps(info, indent=2))
    elif args.csv:
        print(info["example_csv"])
    else:
        _print_inspection(info)
    return 0


# ---------------------------------------------------------------
# Subcommand: crawl - bulk-download every Croissant, most-downloaded first
# ---------------------------------------------------------------
def cmd_crawl(args):
    """
    Walk the entire Hub in download order and store each dataset's Croissant
    metadata locally. Designed to run unattended for hours: it is rate-limited
    (a delay between requests + exponential backoff on 429/5xx), resumable
    (datasets already saved are skipped), and checkpoints the index periodically
    and on Ctrl-C so no progress is lost.
    """
    store = Path(args.store)
    meta_dir = metadata_dir(store)
    meta_dir.mkdir(parents=True, exist_ok=True)
    index = load_index(store)

    log_info(f"crawling ALL Hub datasets by {args.sort} (desc). "
             f"delay={args.delay}s  min_downloads={args.min_downloads}  "
             f"max={args.max or 'unlimited'}")
    log_info(f"resumable: {len(index)} already indexed will be skipped. "
             f"Rate-limited + checkpointed; press Ctrl-C to stop and save.")

    seen = added = skipped = failed = 0
    last_save = time.time()

    def checkpoint():
        save_index(store, index)
        log_info(f"checkpoint: index holds {len(index)} datasets "
                 f"(added={added} skipped={skipped} failed={failed} seen={seen})")

    try:
        for ds in hf_iter_datasets(sort=args.sort, page_limit=args.page_limit,
                                   delay=args.delay):
            seen += 1
            dataset_id = ds.get("id")
            if not dataset_id:
                continue
            downloads = ds.get("downloads") or 0

            # Sorted by downloads desc: once below the floor, so is everything
            # after it - stop early rather than crawl the long tail.
            if args.sort == "downloads" and downloads < args.min_downloads:
                log_info(f"reached downloads<{args.min_downloads} at {dataset_id} "
                         f"(dl={downloads}); stopping.")
                break

            if ds.get("gated") or ds.get("private") or ds.get("disabled"):
                skipped += 1
                continue

            meta_file = meta_dir / f"{_safe_stem(dataset_id)}.croissant.json"
            if dataset_id in index and meta_file.exists() and not args.refresh:
                skipped += 1
                continue

            try:
                croissant, _ = _fetch_json_retry(f"{HF_API}/{dataset_id}/croissant")
            except Exception as e:
                log_warn(f"skip {dataset_id}: croissant fetch failed ({e})")
                failed += 1
                time.sleep(args.delay)
                continue

            with open(meta_file, "w") as f:
                json.dump(croissant, f, indent=2)
            record = build_record(ds, croissant, str(meta_file))
            index[dataset_id] = record
            added += 1

            # One line per Croissant so progress is always visible.
            ready = (f"{_C['green']}csv{_C['reset']}" if record["runner_ready"]
                     else f"{_C['dim']}parquet{_C['reset']}")
            log_ok(f"[+{added}/{seen}] {dataset_id}  dl={downloads}  {ready}")

            if args.log_every and added % args.log_every == 0:
                log_info(f"... {added} saved, {skipped} skipped, {failed} failed "
                         f"(latest dl={downloads})")
            if time.time() - last_save > args.save_every:
                checkpoint()
                last_save = time.time()
            if args.max and added >= args.max:
                log_ok(f"reached --max {args.max}; stopping.")
                break

            time.sleep(args.delay)
    except KeyboardInterrupt:
        log_warn("interrupted by user - saving progress...")
    finally:
        save_index(store, index)

    log_ok(f"crawl finished. index holds {len(index)} datasets -> {index_path(store)}")
    log_info(f"added={added} skipped={skipped} failed={failed} seen={seen}")
    log_info("embeddings are NOT built during crawl; run "
             "`dataset_discovery.py search ... ` after building vectors, or embed later.")
    return 0


# ---------------------------------------------------------------
# Main
# ---------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Discover, score, and index Croissant dataset metadata for dsl_runner."
    )
    parser.add_argument("--store", default=str(DEFAULT_STORE),
                        help="Local store dir for metadata + index (default: ./dataset)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_index = sub.add_parser("index", help="Search the Hub, fetch + store Croissant metadata")
    p_index.add_argument("--query", "-q", help="Free-text keyword search")
    p_index.add_argument("--category", "-c",
                         help="Scope to a task category, e.g. tabular-regression")
    p_index.add_argument("--limit", type=int, default=25,
                         help="Max candidates to pull from the Hub (default: 25)")
    p_index.add_argument("--min-downloads", type=int, default=0,
                         help="Skip datasets below this download count (default: 0)")
    p_index.add_argument("--sort", default="downloads",
                         choices=["downloads", "likes", "lastModified", "trendingScore"],
                         help="Hub-side sort for which candidates to fetch first")
    p_index.add_argument("--refresh", action="store_true",
                         help="Re-fetch + rescore datasets already in the index")
    p_index.add_argument("--no-embed", action="store_true",
                         help="Skip building vector-store embeddings (index/JSON only)")
    p_index.add_argument("--embed-model", default=DEFAULT_EMBED_MODEL,
                         help=f"sentence-transformers model (default: {DEFAULT_EMBED_MODEL})")
    p_index.set_defaults(func=cmd_index)

    p_search = sub.add_parser(
        "search", help="Semantic search over the local index (--lexical for substring)")
    p_search.add_argument("query", nargs="?", help="Natural-language query")
    p_search.add_argument("--category", "-c", help="Filter to a task category")
    p_search.add_argument("--runner-ready", action="store_true",
                          help="Only datasets with a direct CSV FileObject (dsl_runner-consumable)")
    p_search.add_argument("--limit", type=int, default=20,
                          help="Max results to print (default: 20)")
    p_search.add_argument("--lexical", action="store_true",
                          help="Substring search over the JSON index (no embeddings)")
    p_search.add_argument("--refresh", action="store_true",
                          help="(Re)build vector embeddings from the local index "
                               "(picks up newly crawled metadata) before searching. "
                               "Pass with no query to only build embeddings.")
    p_search.add_argument("--batch-size", type=int, default=256,
                          help="Datasets per embed batch when --refresh (default 256)")
    p_search.add_argument("--alpha", type=float, default=0.7,
                          help="Hybrid weight: alpha*semantic + (1-alpha)*quality (default: 0.7)")
    p_search.add_argument("--json", action="store_true",
                          help="Emit ranked hits as JSON instead of human-readable text "
                               "(for scripting / LLM harnesses)")
    p_search.set_defaults(func=cmd_search)

    p_add = sub.add_parser(
        "add", help="Fetch + store exactly one dataset by exact id, bypassing "
                    "search/category filtering (for a dataset you already know)")
    p_add.add_argument("dataset", help="Exact dataset id, e.g. author/name")
    p_add.add_argument("--refresh", action="store_true",
                       help="Re-fetch + rescore if already indexed")
    p_add.add_argument("--no-embed", action="store_true",
                       help="Skip building a vector-store embedding for it")
    p_add.add_argument("--json", action="store_true",
                       help="Emit the stored record as JSON")
    p_add.set_defaults(func=cmd_add)

    p_inspect = sub.add_parser(
        "inspect", help="Summarise one dataset's Croissant into a schema, "
                        "description and example CSV")
    p_inspect.add_argument("dataset",
                           help="Dataset id (e.g. author/name), or a path to a "
                                "Croissant JSON file. Unindexed ids are fetched "
                                "from the Hub.")
    p_inspect.add_argument("--csv-rows", type=int, default=2,
                           help="Example CSV rows to emit (default: 2)")
    p_inspect.add_argument("--json", action="store_true",
                           help="Emit the full inspection report as JSON")
    p_inspect.add_argument("--csv", action="store_true",
                           help="Emit only the example CSV (nothing else)")
    p_inspect.set_defaults(func=cmd_inspect)

    p_crawl = sub.add_parser(
        "crawl", help="Bulk-download EVERY dataset's Croissant metadata, most-downloaded "
                      "first (rate-limited, resumable, runs for hours)")
    p_crawl.add_argument("--sort", default="downloads",
                         choices=["downloads", "likes", "lastModified", "trendingScore"],
                         help="Hub-side order to crawl in (default: downloads)")
    p_crawl.add_argument("--delay", type=float, default=1.0,
                         help="Seconds to wait between requests, to avoid rate limits "
                              "(default: 1.0). Raise it if you see HTTP 429s.")
    p_crawl.add_argument("--min-downloads", type=int, default=0,
                         help="Stop once datasets fall below this download count "
                              "(only meaningful with --sort downloads; default: 0 = all)")
    p_crawl.add_argument("--max", type=int, default=None,
                         help="Stop after saving this many new datasets (default: no cap)")
    p_crawl.add_argument("--page-limit", type=int, default=100,
                         help="Datasets per Hub listing page (default: 100)")
    p_crawl.add_argument("--refresh", action="store_true",
                         help="Re-fetch datasets already saved (default: skip them)")
    p_crawl.add_argument("--save-every", type=float, default=60.0,
                         help="Checkpoint the index at least this often, in seconds (default: 60)")
    p_crawl.add_argument("--log-every", type=int, default=25,
                         help="Also print a running summary every N saves (per-Croissant "
                              "lines always show; 0 disables the summary; default: 25)")
    p_crawl.set_defaults(func=cmd_crawl)

    args = parser.parse_args()
    sys.exit(args.func(args))


if __name__ == "__main__":
    main()
