"""Guard node - fails the flow at THIS component when the plan's evaluation
metrics aren't valid Ludwig metric names (or don't fit the task type), so a
hallucinated metric like 'mean_absolute_regression_error' (or a stray number)
can't reach the workflow YAML and blow up at eval time. Sits right after Plan
Goal. Passes the context through unchanged when the metrics are clean."""

from _pipeline_common import (
    Component, DataInput, BoolInput, Output, Data, as_dict,
    invalid_metrics, mismatched_metrics, LUDWIG_METRICS,
)


class ValidateMetrics(Component):
    display_name = "Validate Metrics"
    name = "ludwig_validate_metrics"
    description = ("Fails here if plan.metrics contains a non-Ludwig metric or one "
                   "that doesn't fit the task type. Guards the eval stage.")
    icon = "check-check"

    inputs = [
        DataInput(name="context", display_name="Context",
                  info="From Plan Goal (carries plan.metrics + plan.task_type)."),
        BoolInput(name="check_task_fit", display_name="Check task-type fit", value=True,
                  info="Also fail if a valid metric doesn't match the task type "
                       "(e.g. accuracy on a regression task)."),
    ]
    outputs = [Output(name="context_out", display_name="Context", method="validate")]

    def validate(self) -> Data:
        ctx = as_dict(self.context)
        plan = ctx.get("plan")
        if not plan:
            raise ValueError("context has no 'plan' - connect Plan Goal upstream.")
        metrics = plan.get("metrics") or []

        bad = invalid_metrics(metrics)
        if bad:
            raise ValueError(
                f"invalid Ludwig metric(s): {bad}. Valid names: "
                f"{sorted(LUDWIG_METRICS)}. Fix them on Plan Goal (or its "
                f"metrics prompt) and re-run.")

        if self.check_task_fit:
            wrong = mismatched_metrics(metrics, plan.get("task_type"))
            if wrong:
                raise ValueError(
                    f"metric(s) {wrong} don't fit task_type "
                    f"{plan.get('task_type')!r}. Pick metrics for the right output "
                    f"type (regression vs classification).")

        self.status = f"{len(metrics)} metric(s) OK: {metrics}"
        return Data(data=ctx)  # unchanged - just validated
