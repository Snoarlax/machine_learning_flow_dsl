"""Stage 3 - inspect the chosen dataset (schema + example rows) via
dataset_discovery.py in the ML env, and attach the report to the context."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _pipeline_common import (  # noqa: E402
    Component, StrInput, DataInput, Output, Data,
    env_default, as_dict, discovery_cmd, run_capture, loads_json_output,
)


class InspectDataset(Component):
    display_name = "Inspect Dataset"
    name = "ludwig_inspect_dataset"
    description = "Fetch the chosen dataset's schema + example rows. Adds `inspect`."
    icon = "list"

    inputs = [
        DataInput(name="context", display_name="Context",
                  info="From Choose Dataset (carries choice)."),
        StrInput(name="ml_python", display_name="ML-env python",
                 value=env_default("LUDWIG_PIPELINE_PYTHON", "/workspace/.venv/bin/python")),
        StrInput(name="repo_dir", display_name="Repo dir",
                 value=env_default("LUDWIG_PIPELINE_REPO", "/workspace")),
        StrInput(name="store", display_name="Discovery store", value="dataset"),
    ]
    outputs = [Output(name="context", display_name="Context", method="run_inspect")]

    def run_inspect(self) -> Data:
        ctx = as_dict(self.context)
        choice = ctx.get("choice") or {}
        dataset_id = choice.get("dataset_id")
        if not dataset_id:
            raise ValueError("context has no 'choice' - connect Choose Dataset.")

        cmd = discovery_cmd(self.ml_python, self.repo_dir, "inspect", dataset_id,
                            "--json", store=self.store)
        rc, out, err = run_capture(cmd, cwd=self.repo_dir)
        if rc != 0:
            raise RuntimeError(f"dataset_discovery inspect exited {rc}: {err.strip()[:400]}")
        report = loads_json_output(out)

        n_fields = sum(len(rs.get("fields", [])) for rs in (report.get("record_sets") or []))
        self.status = (f"{dataset_id}: {n_fields} field(s), runner_ready="
                       f"{report.get('runner_ready')}")
        return Data(data={**ctx, "inspect": report})
