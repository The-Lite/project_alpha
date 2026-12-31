"""
What is recorded in MLflow about each conversation turn.

Nothing here may block or change a reply: every failure is logged as a
warning and ignored.
"""

import logging

from typing import Any

from src.alpha.agents.checks import check_turn
from src.alpha.agents.state import AgentResponse, AgentState
from src.alpha.models.common import set_span_attributes

logger = logging.getLogger(__name__)

FEEDBACK_NAME = "user_feedback"
GUARDRAILS_TAG = "guardrails"


def trace_id_of(span: Any) -> str | None:
    """The trace a span belongs to. None when tracing is off."""

    trace_id = getattr(span, "trace_id", None)

    return None if trace_id is None or "NO_OP" in str(trace_id) else trace_id


def record_input(
    span: Any,
    message: str,
    thread_id: str,
    before: AgentState,
) -> None:
    """The message, its conversation, and the basket it was said about."""

    if trace_id_of(span) is None:
        return

    try:
        import mlflow

        span.set_inputs({"message": message})
        # MLflow fills in the Windows account name by itself: hide it.
        mlflow.update_current_trace(
            session_id=thread_id, metadata={"mlflow.user": "local"}
        )

        basket = before.get("basket")
        set_span_attributes(
            span,
            basket_before=basket.model_dump(mode="json") if basket else None,
            pending_question=before.get("pending_question"),
        )

    except Exception:
        logger.warning("Turn input not recorded", exc_info=True)


def record_output(span: Any, response: AgentResponse, state: AgentState) -> None:
    """The reply, the status and the checks. Call it before the span ends."""

    trace_id = trace_id_of(span)

    if trace_id is None:
        return

    try:
        import mlflow

        from mlflow.entities import AssessmentSource

        span.set_outputs(
            {
                "reply": response.text,
                "status": response.status.value,
                "notes": response.notes,
            }
        )

        # A tag, so that the traces can be filtered by it.
        if response.guardrails:
            mlflow.update_current_trace(
                tags={GUARDRAILS_TAG: ", ".join(response.guardrails)}
            )

        # The trace is still open: these are saved with it, without a wait.
        for check in check_turn(response, state):
            mlflow.log_feedback(
                trace_id=trace_id,
                name=check.name,
                value=check.passed,
                rationale=check.reason,
                source=AssessmentSource("CODE", "alpha.checks"),
            )

    except Exception:
        logger.warning("Turn output not recorded", exc_info=True)


def record_feedback(
    trace_id: str,
    value: bool,
    comment: str | None = None,
    source: str = "terminal",
    reply_shown: str | None = None,
    previous_id: str | None = None,
) -> str | None:
    """
    Save the user's opinion of one reply. Returns its ID, None on failure.

    `previous_id` replaces an earlier opinion of the same reply, so a turn
    never holds two.
    """

    try:
        import mlflow

        from mlflow.entities import AssessmentSource, Feedback

        # Traces are written in the background: this one must exist first.
        mlflow.flush_trace_async_logging()

        feedback = Feedback(
            name=FEEDBACK_NAME,
            value=value,
            rationale=comment or None,
            source=AssessmentSource("HUMAN", source),
            metadata={"reply_shown": reply_shown} if reply_shown else None,
        )

        if previous_id is not None:
            saved = mlflow.update_assessment(trace_id, previous_id, feedback)
        else:
            saved = mlflow.log_assessment(trace_id, feedback)

        return saved.assessment_id

    except Exception:
        logger.warning("Feedback not recorded", exc_info=True)
        return None
