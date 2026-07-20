#!/usr/bin/env bash
#
# Launch Langflow with the Ludwig-pipeline custom components, in a venv that is
# SEPARATE from the ROCm ML venv (so Langflow's deps never touch torch/ludwig
# pins) but on the SAME filesystem (so components can subprocess the ML env's
# python to run dataset_discovery.py).
#
# Run this inside the ML container. Override any VAR via the environment.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
LF_VENV="${LF_VENV:-$REPO/.venv-langflow}"

# --- how the components reach the ML env + Ollama (read by the components) ---
export LUDWIG_PIPELINE_REPO="${LUDWIG_PIPELINE_REPO:-$REPO}"
export LUDWIG_PIPELINE_PYTHON="${LUDWIG_PIPELINE_PYTHON:-$REPO/.venv/bin/python}"
export OLLAMA_HOST="${OLLAMA_HOST:-http://localhost:11434}"
export OLLAMA_MODEL="${OLLAMA_MODEL:-}"

# --- where Langflow finds the custom components ---
export LANGFLOW_COMPONENTS_PATH="$HERE/components"
# The components import a shared helper module (_pipeline_common). Langflow's
# loader resolves each file's imports via importlib at load AND run time, so the
# helper's directory must be on PYTHONPATH - a component-local sys.path.insert
# does NOT apply under Langflow's AST/exec-based loader.
export PYTHONPATH="$HERE/components/ludwig_pipeline${PYTHONPATH:+:$PYTHONPATH}"

# Keep Langflow's SQLite DB + cache OFF the bind-mounted /workspace volume:
# SQLite file locking is unreliable on bind/overlay mounts and throws
# "database is locked" when Langflow writes its transaction log. Put it on the
# container's own filesystem instead.
export LANGFLOW_CONFIG_DIR="${LANGFLOW_CONFIG_DIR:-$HOME/.langflow}"

if [ ! -x "$LF_VENV/bin/langflow" ]; then
  echo "[setup] creating Langflow venv at $LF_VENV (one-time; pulls a large dep tree)"
  # --clear: recreate without the interactive "replace existing venv?" prompt
  # (we only get here when a prior attempt left an incomplete venv).
  uv venv "$LF_VENV" --python 3.12 --clear
  # uv venvs ship WITHOUT pip; install straight into the venv with uv's own
  # installer via --python (no `python -m pip` needed).
  uv pip install --python "$LF_VENV/bin/python" langflow
fi

echo "[info] components : $LANGFLOW_COMPONENTS_PATH"
echo "[info] ML python  : $LUDWIG_PIPELINE_PYTHON"
echo "[info] ollama     : $OLLAMA_HOST  (model: ${OLLAMA_MODEL:-<set on node>})"
exec "$LF_VENV/bin/langflow" run --host 0.0.0.0 --port "${LANGFLOW_PORT:-7860}"
