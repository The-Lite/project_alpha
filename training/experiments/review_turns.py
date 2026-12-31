"""
List the live turns that need a human look: a failed check, a thumbs down or
a triggered guardrail.

    .vev/Scripts/python.exe -m training.experiments.review_turns

Prints one JSON object per turn, in the shape of `intent_fr.jsonl`. Correct
`expected` by hand before adding a case to `training/datasets/`: what the
model understood may be exactly what was wrong.
"""

import json
import sys

import mlflow

from src.alpha.agents.grocery_agent import EXPERIMENT_NAME
from src.alpha.tools.semantic_filter import mlflow_store_uri
from src.alpha.tracing import FEEDBACK_NAME, GUARDRAILS_TAG

MAX_TURNS = 500


def problems(trace) -> list[str]:
    """Why this turn needs a look. Empty when nothing is wrong."""

    triggered = trace.info.tags.get(GUARDRAILS_TAG)

    return ([f"guardrails: {triggered}"] if triggered else []) + [
        f"{item.name}: {item.rationale or 'no comment'}"
        for item in trace.info.assessments
        if item.feedback is not None
        and item.feedback.value is False
        and (item.name == FEEDBACK_NAME or item.source.source_type == "CODE")
    ]


def draft(trace) -> dict:
    """The turn as a test case, still to be corrected."""

    spans = {span.name: span for span in trace.data.spans}
    turn = spans["alpha.turn"]
    understood = spans.get("claude.extract_intent")

    return {
        "id": trace.info.trace_id,
        "basket": turn.attributes.get("basket_before"),
        "pending_question": turn.attributes.get("pending_question"),
        "message": (turn.inputs or {}).get("message"),
        "expected": None,
        "understood": understood and understood.attributes.get("intent"),
        "reply": (turn.outputs or {}).get("reply"),
        "problems": problems(trace),
    }


def main() -> None:

    sys.stdout.reconfigure(encoding="utf-8")

    if not mlflow.is_tracking_uri_set():
        mlflow.set_tracking_uri(mlflow_store_uri())

    experiment = mlflow.get_experiment_by_name(EXPERIMENT_NAME)

    if experiment is None:
        sys.exit("No conversation has been recorded yet.")

    traces = mlflow.search_traces(
        locations=[experiment.experiment_id],
        max_results=MAX_TURNS,
        return_type="list",
    )
    found = [trace for trace in traces if problems(trace)]

    for trace in found:
        print(json.dumps(draft(trace), ensure_ascii=False))

    print(f"{len(found)} of {len(traces)} turns to review.", file=sys.stderr)


if __name__ == "__main__":
    main()
