"""
Proof that a unit test run stays out of the MLflow store.

Background: a plain `pytest -q` used to grow the repository's tracked
`mlflow.db` by roughly 0.7 MB and print a wall of "Failed to send trace
to MLflow backend" warnings, because the provider adapters open real
MLflow spans through `common.trace_span()` and MLflow's default tracking
URI resolves to `sqlite:///<repo>/mlflow.db`.

`tests/conftest.py` fixes that without touching `src/alpha/models/**`.
These tests check the fix from the API side, which is attributable to
this process — unlike a size comparison on a file that the experiment
notebooks write to from another process at the same time.
"""

import os
import sys

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

for entry in (str(ROOT), str(ROOT / "src")):
    if entry not in sys.path:
        sys.path.insert(0, entry)

from src.alpha.models.common import trace_span  # noqa: E402


def test_the_tracking_uri_is_not_the_repository_store():
    import mlflow

    uri = mlflow.get_tracking_uri()

    assert "mlflow.db" not in uri
    assert str(ROOT.name) not in uri or "alpha-mlflow-" in uri


def test_the_tracking_uri_env_var_is_set_for_subprocesses():
    # A test that spawns an interpreter (the offer-id stability test
    # does) must inherit the sandbox, not the repository store.
    assert "MLFLOW_TRACKING_URI" in os.environ
    assert "mlflow.db" not in os.environ["MLFLOW_TRACKING_URI"]


def test_a_traced_span_is_a_no_op_during_tests():
    # With tracing disabled MLflow hands back a `NoOpSpan` (and
    # `trace_span` yields None if it refuses outright). Either way
    # nothing is exported, so the adapters keep their tracing code and
    # the test run still writes nothing.
    with trace_span("unit-test-probe") as span:

        if span is None:
            return

        assert type(span).__name__ == "NoOpSpan"
        assert "NO_OP" in str(span.trace_id)


def test_no_credential_is_visible_to_the_suite():
    for name in (
        "AI_GATEWAY_API_KEY",
        "ANTHROPIC_API_KEY",
        "TYPESAFE_API_KEY",
    ):
        assert name not in os.environ, (
            f"{name} is visible to the test session; a unit test could "
            "reach a live provider."
        )
