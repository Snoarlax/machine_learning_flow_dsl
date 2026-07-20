"""Stage 5 - render the dsl_runner workflow YAML from the accumulated context.
Terminal of the "generate initial YAML" flow: emits the YAML as a Message (so it
renders in the canvas / playground) and, optionally, writes it into the repo's
examples/ dir so `dsl_runner.py` can train it. A `context` Data output is also
provided for chaining a future validate/dry-run component."""

import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _pipeline_common import (  # noqa: E402
    Component, StrInput, BoolInput, DataInput, Output, Data, Message,
    env_default, as_dict, render_workflow_yaml,
)


class RenderWorkflowYaml(Component):
    display_name = "Render Workflow YAML"
    name = "ludwig_render_yaml"
    description = ("Render the dsl_runner workflow YAML from context. Emits the "
                   "YAML text and (optionally) writes examples/<slug>_workflow.yaml.")
    icon = "file-text"

    inputs = [
        DataInput(name="context", display_name="Context",
                  info="From Choose Features (carries plan/choice/features)."),
        StrInput(name="repo_dir", display_name="Repo dir",
                 value=env_default("LUDWIG_PIPELINE_REPO", "/workspace")),
        BoolInput(name="write_file", display_name="Write to examples/", value=True,
                  info="Write examples/<slug>_workflow.yaml into the repo."),
    ]
    outputs = [
        Output(name="yaml_text", display_name="YAML", method="render_text"),
        Output(name="context", display_name="Context", method="render_context"),
    ]

    # --- shared work, memoised so both outputs use one render ---
    def _build(self):
        cached = getattr(self, "_cached", None)
        if cached is not None:
            return cached
        ctx = as_dict(self.context)
        plan = ctx.get("plan") or {}
        choice = ctx.get("choice") or {}
        features = ctx.get("features")
        if not (plan and choice and features):
            raise ValueError("context missing plan/choice/features - connect the "
                             "full pipeline upstream (Plan → ... → Choose Features).")
        dataset_id = choice["dataset_id"]
        metadata_path = ctx.get("metadata_path") or (
            f"dataset/metadata/{re.sub(r'[^A-Za-z0-9._-]+', '__', dataset_id)}"
            f".croissant.json")

        yaml_text = render_workflow_yaml(plan, dataset_id, metadata_path, features)

        written_path = None
        if self.write_file:
            examples = os.path.join(self.repo_dir, "examples")
            os.makedirs(examples, exist_ok=True)
            written_path = os.path.join(examples, f"{plan['slug']}_workflow.yaml")
            with open(written_path, "w") as fh:
                fh.write(yaml_text)

        cached = {"ctx": ctx, "yaml_text": yaml_text, "written_path": written_path,
                  "slug": plan["slug"], "dataset_id": dataset_id}
        self._cached = cached
        return cached

    def render_text(self) -> Message:
        built = self._build()
        loc = built["written_path"] or "(not written)"
        self.status = f"{built['dataset_id']} -> {loc}"
        return Message(text=built["yaml_text"])

    def render_context(self) -> Data:
        built = self._build()
        return Data(data={**built["ctx"], "workflow_yaml": built["yaml_text"],
                          "workflow_path": built["written_path"]})
