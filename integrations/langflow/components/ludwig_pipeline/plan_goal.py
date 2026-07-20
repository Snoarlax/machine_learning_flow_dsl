"""Stage 0/1 - turn a natural-language goal into a search plan (category / query
/ slug / task_type / metrics) via a local Ollama model. Starts the pipeline
context that flows through the rest of the components."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _pipeline_common import (  # noqa: E402
    Component, StrInput, MultilineInput, Output, Data,
    env_default, slugify, ollama_chat_json, PLAN_SYSTEM,
)


class PlanGoal(Component):
    display_name = "Plan Goal"
    name = "ludwig_plan_goal"
    description = ("NL goal -> {slug, category, query, task_type, metrics} for HF "
                   "dataset discovery. Operator can override any planned field.")
    icon = "wand"

    inputs = [
        MultilineInput(name="goal", display_name="Goal",
                       info="e.g. 'Predict whether a Yelp review is positive or negative'"),
        StrInput(name="ollama_host", display_name="Ollama host",
                 value=env_default("OLLAMA_HOST", "http://localhost:11434")),
        StrInput(name="model", display_name="Ollama model",
                 value=env_default("OLLAMA_MODEL", ""),
                 info="e.g. qwen2.5:14b - a small instruct model is plenty here."),
        StrInput(name="override_category", display_name="Override category",
                 required=False, advanced=True,
                 info="Force the HF task_categories tag instead of the LLM's pick."),
        StrInput(name="override_query", display_name="Override query",
                 required=False, advanced=True),
        StrInput(name="override_slug", display_name="Override slug",
                 required=False, advanced=True),
    ]
    outputs = [Output(name="context", display_name="Context", method="build")]

    def build(self) -> Data:
        goal = (self.goal or "").strip()
        if not goal:
            raise ValueError("Goal is required.")
        plan = ollama_chat_json(self.ollama_host, self.model, PLAN_SYSTEM, f"Goal: {goal}")
        for key in ("slug", "category", "query", "task_type"):
            if not plan.get(key):
                raise ValueError(f"planning: model response missing '{key}': {plan}")

        # Operator overrides win over the model.
        if self.override_category:
            plan["category"] = self.override_category.strip()
        if self.override_query:
            plan["query"] = self.override_query.strip()
        plan["slug"] = slugify(self.override_slug or plan["slug"])
        plan.setdefault("metrics", [])

        self.status = (f"category={plan['category']} query={plan['query']!r} "
                       f"slug={plan['slug']} task={plan['task_type']} "
                       f"metrics={plan['metrics']}")
        return Data(data={"goal": goal, "plan": plan})
