"""Stage 4 - choose input/output features + splits from the inspected schema.
Second operator-override point: paste a JSON feature list to bypass the LLM. The
same guards as the CLI harness run either way (real data columns only, no target
leakage, valid split files)."""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _pipeline_common import (  # noqa: E402
    Component, StrInput, MultilineInput, DataInput, Output, Data,
    env_default, as_dict, ollama_chat_json, validate_features,
    data_column_record_sets, FEATURES_SYSTEM,
)


class ChooseFeatures(Component):
    display_name = "Choose Features"
    name = "ludwig_choose_features"
    description = ("LLM picks input/output features + splits (or override with a "
                   "JSON blob). Guards: real columns only, no leakage. Adds `features`.")
    icon = "sliders"

    inputs = [
        DataInput(name="context", display_name="Context",
                  info="From Inspect Dataset (carries inspect report)."),
        StrInput(name="ollama_host", display_name="Ollama host",
                 value=env_default("OLLAMA_HOST", "http://localhost:11434")),
        StrInput(name="model", display_name="Ollama model",
                 value=env_default("OLLAMA_MODEL", "")),
        MultilineInput(name="override_features", display_name="Override features (JSON)",
                       required=False, advanced=True,
                       info='Full features object to bypass the LLM, e.g. '
                            '{"input_features":[{"name":"...","type":"text"}],'
                            '"output_features":[{"name":"...","type":"category"}],'
                            '"train_file":"...","test_file":"...","notes":"..."}'),
    ]
    outputs = [Output(name="context", display_name="Context", method="choose")]

    def choose(self) -> Data:
        ctx = as_dict(self.context)
        report = ctx.get("inspect")
        plan = ctx.get("plan") or {}
        goal = ctx.get("goal", "")
        if not report:
            raise ValueError("context has no 'inspect' - connect Inspect Dataset.")

        override = (self.override_features or "").strip()
        if override:
            try:
                features = json.loads(override)
            except json.JSONDecodeError as e:
                raise ValueError(f"Override features is not valid JSON: {e}") from e
        else:
            # Show the LLM only real data columns (split/derived fields removed).
            trimmed = {
                "id": report.get("id"),
                "description": (report.get("description") or "")[:1000],
                "runner_ready": report.get("runner_ready"),
                "distribution": report.get("distribution"),
                "primary_record_set": report.get("primary_record_set"),
                "record_sets": data_column_record_sets(report),
            }
            user = (f"Goal: {goal}\nTask type: {plan.get('task_type')}\n\n"
                    f"Inspected dataset (JSON):\n{json.dumps(trimmed, indent=2)}")
            features = ollama_chat_json(self.ollama_host, self.model, FEATURES_SYSTEM, user)

        features = validate_features(features, report)  # raises on leakage / bad columns

        ins = ", ".join(f"{f['name']}:{f.get('type')}" for f in features["input_features"])
        outs = ", ".join(f"{f['name']}:{f.get('type')}" for f in features["output_features"])
        self.status = (f"in: {ins}  |  out: {outs}  |  "
                       f"splits: {features['train_file']} / {features['test_file']}")
        return Data(data={**ctx, "features": features})
