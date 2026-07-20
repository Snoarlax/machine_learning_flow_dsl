"""Guard node - fails the flow at THIS component when dataset retrieval turned up
nothing genuinely relevant, so you don't proceed to train on an off-topic
dataset. Sits between Discover Datasets and Choose Dataset. Passes the context
through unchanged when the best candidate clears the relevance floor."""

from _pipeline_common import (
    Component, StrInput, DataInput, Output, Data, as_dict,
)


class RelevanceGate(Component):
    display_name = "Relevance Gate"
    name = "ludwig_relevance_gate"
    description = ("Fails here if the best candidate's semantic similarity is below "
                   "the floor - stops a low-relevance search from proceeding.")
    icon = "shield-check"

    inputs = [
        DataInput(name="context", display_name="Context",
                  info="From Discover Datasets (carries candidates)."),
        StrInput(name="min_score", display_name="Min relevance (sim)", value="0.45",
                 info="If the best candidate's sim is below this, this node errors. "
                      "Set 0 to disable."),
    ]
    outputs = [Output(name="context_out", display_name="Context", method="gate")]

    def gate(self) -> Data:
        ctx = as_dict(self.context)
        candidates = ctx.get("candidates") or []
        if not candidates:
            raise ValueError("context has no 'candidates' - connect Discover Datasets.")
        try:
            floor = float(self.min_score or 0.0)
        except ValueError:
            floor = 0.45

        best = max(candidates, key=lambda c: float(c.get("sim") or 0.0))
        best_sim = float(best.get("sim") or 0.0)
        if best_sim < floor:
            raise ValueError(
                f"no candidate clears the relevance floor (best sim={best_sim:.2f} "
                f"< {floor:.2f}); top is {best['id']!r}. Refine the query/category on "
                f"Plan Goal, widen Discover Datasets, supply your own data, or lower "
                f"Min relevance if you really mean it.")

        self.status = (f"pass: best sim={best_sim:.2f} >= {floor:.2f} "
                       f"({best['id']})")
        return Data(data=ctx)  # unchanged - just gated
