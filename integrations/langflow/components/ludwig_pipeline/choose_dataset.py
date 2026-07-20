"""Stage 2b - pick one dataset from the ranked candidate list. This is a primary
operator-override point: set 'Override dataset id' to any id from the candidate
list and re-run downstream, instead of accepting the LLM's choice."""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _pipeline_common import (  # noqa: E402
    Component, StrInput, DataInput, Output, Data,
    env_default, as_dict, ollama_chat_json, CHOOSE_DATASET_SYSTEM,
)


class ChooseDataset(Component):
    display_name = "Choose Dataset"
    name = "ludwig_choose_dataset"
    description = ("Pick the best dataset from the candidate list (LLM), or force "
                   "one via 'Override dataset id'. Adds `choice` + `metadata_path`.")
    icon = "database"

    inputs = [
        DataInput(name="context", display_name="Context",
                  info="From Discover Datasets (carries candidates)."),
        StrInput(name="override_dataset_id", display_name="Override dataset id",
                 required=False,
                 info="Force this dataset (must be an id from the candidate list)."),
        StrInput(name="ollama_host", display_name="Ollama host",
                 value=env_default("OLLAMA_HOST", "http://localhost:11434")),
        StrInput(name="model", display_name="Ollama model",
                 value=env_default("OLLAMA_MODEL", "")),
    ]
    outputs = [Output(name="context", display_name="Context", method="choose")]

    def choose(self) -> Data:
        ctx = as_dict(self.context)
        plan = ctx.get("plan") or {}
        goal = ctx.get("goal", "")
        candidates = ctx.get("candidates") or []
        if not candidates:
            raise ValueError("context has no 'candidates' - connect Discover Datasets.")
        ids = {c["id"] for c in candidates}

        override = (self.override_dataset_id or "").strip()
        if override:
            if override not in ids:
                raise ValueError(f"override {override!r} is not in the candidate list "
                                 f"{sorted(ids)}")
            choice = {"dataset_id": override, "reason": "operator override"}
        else:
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

        self.status = f"{choice['dataset_id']}  ({choice.get('reason', '')})"
        return Data(data={**ctx, "choice": choice, "metadata_path": metadata_path})
