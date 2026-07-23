"""Stage 2b - pick one dataset from the ranked candidate list. This is a primary
operator-override point: set 'Override dataset id' to any id from the candidate
list and re-run downstream, instead of accepting the LLM's choice. If the id
ISN'T in the candidate list (Discover Datasets' search/category filter missed
something you already know is right), it's fetched directly from the Hub by
exact id via `dataset_discovery.py add` and folded into the candidate set."""

import json

from _pipeline_common import (
    Component, StrInput, DataInput, Output, Data,
    env_default, as_dict, ollama_chat_json, CHOOSE_DATASET_SYSTEM,
    discovery_cmd, run_capture, loads_json_output,
)


class ChooseDataset(Component):
    display_name = "Choose Dataset"
    name = "ludwig_choose_dataset"
    description = ("Pick the best dataset from the candidate list (LLM), or force "
                   "any dataset id via 'Override dataset id' - fetched from the Hub "
                   "directly if it wasn't already a candidate. Adds `choice` + "
                   "`metadata_path`.")
    icon = "database"

    inputs = [
        DataInput(name="context", display_name="Context",
                  info="From Discover Datasets (carries candidates)."),
        StrInput(name="override_dataset_id", display_name="Override dataset id",
                 required=False,
                 info="Force this dataset. Any exact Hub id works, not just ones "
                      "from the candidate list - an unlisted id is fetched "
                      "directly (dataset_discovery.py add)."),
        StrInput(name="ml_python", display_name="ML-env python", advanced=True,
                 value=env_default("LUDWIG_PIPELINE_PYTHON", "/workspace/.venv/bin/python"),
                 info="Only used when the override id isn't already a candidate."),
        StrInput(name="repo_dir", display_name="Repo dir", advanced=True,
                 value=env_default("LUDWIG_PIPELINE_REPO", "/workspace")),
        StrInput(name="store", display_name="Discovery store", advanced=True,
                 value="dataset"),
        StrInput(name="ollama_host", display_name="Ollama host",
                 value=env_default("OLLAMA_HOST", "http://localhost:11434")),
        StrInput(name="model", display_name="Ollama model",
                 value=env_default("OLLAMA_MODEL", "")),
    ]
    outputs = [Output(name="context_out", display_name="Context", method="choose")]

    def _fetch_by_id(self, dataset_id):
        """Escape hatch: pull a dataset straight from the Hub by exact id,
        bypassing Discover Datasets' search/category filtering entirely."""
        cmd = discovery_cmd(self.ml_python, self.repo_dir, "add", dataset_id,
                            "--json", store=self.store)
        rc, out, err = run_capture(cmd, cwd=self.repo_dir)
        if rc != 0:
            raise RuntimeError(f"could not add {dataset_id!r}: {err.strip()[:400]}")
        return loads_json_output(out)

    def choose(self) -> Data:
        ctx = as_dict(self.context)
        plan = ctx.get("plan") or {}
        goal = ctx.get("goal", "")
        candidates = list(ctx.get("candidates") or [])
        if not candidates:
            raise ValueError("context has no 'candidates' - connect Discover Datasets.")
        ids = {c["id"] for c in candidates}

        override = (self.override_dataset_id or "").strip()
        if override:
            if override not in ids:
                candidates.append(self._fetch_by_id(override))
                ids.add(override)
            choice = {"dataset_id": override, "reason": "operator override"}
        else:
            # Relevance is enforced upstream by the Relevance Gate node, so here
            # we just pick, falling back to the top-ranked candidate if the model
            # returns nothing or an unlisted id.
            user = (f"Goal: {goal}\nTask type: {plan.get('task_type')}\n\n"
                    f"Candidates (JSON):\n{json.dumps(candidates, indent=2)}")
            choice = ollama_chat_json(self.ollama_host, self.model,
                                      CHOOSE_DATASET_SYSTEM, user)
            if choice.get("dataset_id") not in ids:
                choice = {"dataset_id": candidates[0]["id"],
                          "reason": "top-ranked fallback (model picked an unlisted id)"}

        metadata_path = next(
            (c.get("metadata_path") for c in candidates
             if c["id"] == choice["dataset_id"]), None)

        chosen_sim = next((c.get("sim") for c in candidates
                           if c["id"] == choice["dataset_id"]), None)
        self.status = (f"{choice['dataset_id']}"
                       + (f"  sim={chosen_sim:.2f}" if isinstance(chosen_sim, (int, float)) else "")
                       + f"  ({choice.get('reason', '')})")
        return Data(data={**ctx, "candidates": candidates, "choice": choice,
                          "metadata_path": metadata_path})
