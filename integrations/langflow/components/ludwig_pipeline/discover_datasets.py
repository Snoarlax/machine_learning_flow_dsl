"""Stage 2 - run dataset_discovery.py (index + semantic search) in the ROCm ML
env and attach the ranked candidate list to the context. Shells out so Langflow
never imports lancedb / sentence-transformers / torch."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _pipeline_common import (  # noqa: E402
    Component, StrInput, IntInput, BoolInput, DataInput, Output, Data,
    env_default, as_dict, discovery_cmd, run_capture, loads_json_output,
)


class DiscoverDatasets(Component):
    display_name = "Discover Datasets"
    name = "ludwig_discover_datasets"
    description = ("Index + semantic-search the HF Hub via dataset_discovery.py "
                   "(runner-ready first, then widen). Adds `candidates` to context.")
    icon = "search"

    inputs = [
        DataInput(name="context", display_name="Context",
                  info="From Plan Goal (carries plan + goal)."),
        StrInput(name="ml_python", display_name="ML-env python",
                 value=env_default("LUDWIG_PIPELINE_PYTHON", "/workspace/.venv/bin/python")),
        StrInput(name="repo_dir", display_name="Repo dir",
                 value=env_default("LUDWIG_PIPELINE_REPO", "/workspace")),
        StrInput(name="store", display_name="Discovery store", value="dataset"),
        IntInput(name="index_limit", display_name="Index limit", value=25),
        IntInput(name="search_limit", display_name="Search limit", value=8),
        BoolInput(name="refresh_index", display_name="Refresh index first", value=True,
                  info="Fetch fresh Hub metadata before searching (slower)."),
    ]
    outputs = [Output(name="context", display_name="Context", method="discover")]

    def _search(self, plan, runner_ready):
        args = ["search", plan["query"], "--category", plan["category"],
                "--limit", str(self.search_limit), "--json"]
        if runner_ready:
            args.insert(args.index("--json"), "--runner-ready")
        cmd = discovery_cmd(self.ml_python, self.repo_dir, *args, store=self.store)
        rc, out, err = run_capture(cmd, cwd=self.repo_dir)
        if rc != 0:
            raise RuntimeError(f"dataset_discovery search exited {rc}: {err.strip()[:400]}")
        return loads_json_output(out)

    def discover(self) -> Data:
        ctx = as_dict(self.context)
        plan = ctx.get("plan")
        if not plan:
            raise ValueError("context has no 'plan' - connect Plan Goal upstream.")

        if self.refresh_index:
            cmd = discovery_cmd(self.ml_python, self.repo_dir, "index",
                                "--category", plan["category"], "--query", plan["query"],
                                "--limit", str(self.index_limit), store=self.store)
            rc, _, err = run_capture(cmd, cwd=self.repo_dir)
            if rc != 0:
                raise RuntimeError(f"dataset_discovery index exited {rc}: {err.strip()[:400]}")

        candidates = self._search(plan, runner_ready=True)
        widened = False
        if not candidates:
            candidates = self._search(plan, runner_ready=False)
            widened = True
        if not candidates:
            raise RuntimeError("no candidates - try a different category/query "
                               "(override them on Plan Goal).")

        self.status = (f"{len(candidates)} candidate(s)"
                       + (" (widened past runner-ready)" if widened else "")
                       + "; top: " + ", ".join(c["id"] for c in candidates[:3]))
        return Data(data={**ctx, "candidates": candidates})
