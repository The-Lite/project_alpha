"""Live evaluation: the checks, what is recorded, and the user's feedback."""

import mlflow
import pytest

from fastapi.testclient import TestClient

from src.alpha import tracing
from src.alpha.agents.checks import check_turn
from src.alpha.agents.state import TurnStatus
from src.alpha.api import create_app
from src.alpha.models.common import ProviderError
from src.alpha.schemas.schema_intent import BasketIntent
from tests.test_agent import (  # noqa: F401
    agent,
    classifier,
    retriever,
    say,
    update,
)
from tests.test_cli import run


def outcomes(agent, response, state=None):  # noqa: F811
    checks = check_turn(response, state or agent.state(response.thread_id))
    return {check.name: check.passed for check in checks}


# ============================================================
# CHECKS
# ============================================================

BASKET_CHECKS = {
    "turn_succeeded",
    "total_is_correct",
    "within_limits",
    "offers_were_validated",
    "every_product_bought",
}


def test_a_correct_basket_passes_every_check(agent):  # noqa: F811
    response = say(agent, update("lait", "riz", budget_dollars=30))
    assert outcomes(agent, response) == dict.fromkeys(BASKET_CHECKS, True)


def test_a_wrong_total_is_caught(agent):  # noqa: F811
    response = say(agent, update("lait", "riz"))
    response.basket_result.total_cents += 1

    results = outcomes(agent, response)
    assert [name for name, passed in results.items() if not passed] == [
        "total_is_correct"
    ]


def test_a_wrong_line_price_is_caught(agent):  # noqa: F811
    # Total and line agree with each other, but not with the catalogue.
    response = say(agent, update("lait"))
    response.basket_result.selected_offers[0].price_cents += 100
    response.basket_result.total_cents += 100

    assert not outcomes(agent, response)["total_is_correct"]


def test_broken_limits_are_caught(agent):  # noqa: F811
    response = say(agent, update("lait", "riz"))

    response.basket.budget_cents = response.basket_result.total_cents - 1
    assert not outcomes(agent, response)["within_limits"]

    response.basket.budget_cents = response.basket_result.total_cents
    assert outcomes(agent, response)["within_limits"]

    response.basket.max_stores = 0
    assert not outcomes(agent, response)["within_limits"]


def test_a_missing_product_and_an_unvalidated_offer_are_caught(agent):  # noqa: F811
    response = say(agent, update("lait", "riz"))
    state = dict(agent.state("t1"))
    state["search_results"] = state["search_results"][:1]
    assert not outcomes(agent, response, state)["offers_were_validated"]

    response.basket_result.selected_offers.pop()
    assert not outcomes(agent, response)["every_product_bought"]


def test_a_price_written_by_the_model_is_caught(agent):  # noqa: F811
    asked = say(agent, BasketIntent(kind="clarify", reply="Du lait à 4,99 $ ?"))
    # The guardrail replaced it. Put it back, as if the guardrail had failed.
    asked.text = "Du lait à 4,99 $ ?"
    assert outcomes(agent, asked) == {
        "turn_succeeded": True,
        "no_price_from_llm": False,
    }

    hello = say(agent, BasketIntent(kind="general_question", reply="Bonjour !"))
    assert outcomes(agent, hello)["no_price_from_llm"]


def test_an_older_basket_is_not_checked_again(agent):  # noqa: F811
    say(agent, update("lait"))
    failed = say(agent, ProviderError("simulated outage"))

    assert failed.status is TurnStatus.ERROR
    assert outcomes(agent, failed) == {"turn_succeeded": False}


# ============================================================
# RECORDING, IN A TEMPORARY STORE
# ============================================================

@pytest.fixture(scope="module")
def store(tmp_path_factory):
    """A real MLflow database, never the repository's."""

    before = mlflow.get_tracking_uri()
    folder = tmp_path_factory.mktemp("mlflow")
    mlflow.set_tracking_uri(f"sqlite:///{(folder / 'test.db').as_posix()}")
    mlflow.create_experiment("test", artifact_location=(folder / "a").as_uri())
    mlflow.set_experiment("test")
    mlflow.tracing.enable()
    yield
    mlflow.flush_trace_async_logging()
    mlflow.tracing.disable()
    mlflow.set_tracking_uri(before)


def read(trace_id):
    mlflow.flush_trace_async_logging()
    trace = mlflow.get_trace(trace_id)
    return trace, {a.name: a for a in trace.info.assessments}


def test_a_turn_is_recorded_with_its_steps_and_checks(store, agent):  # noqa: F811
    response = say(agent, update("lait"), thread="conversation-1")
    trace, assessments = read(response.trace_id)
    spans = {span.name: span for span in trace.data.spans}
    turn = spans["alpha.turn"]

    assert turn.inputs == {"message": "message"}
    assert turn.outputs["reply"] == response.text
    assert turn.outputs["status"] == "basket_ready"
    assert (
        trace.info.request_metadata["mlflow.trace.session"] == "conversation-1"
    )
    # Never the name of the Windows account.
    assert trace.info.request_metadata["mlflow.user"] == "local"

    assert spans["retrieve_products"].attributes["candidates"][0]["retrieved"] > 0
    optimize = spans["optimize"].attributes
    assert optimize["solver_status"] == "optimal"
    assert optimize["total_cents"] == response.basket_result.total_cents
    assert set(optimize["selected_offers"]) <= set(
        optimize["accepted_offers"]["1. lait"]
    )

    assert set(assessments) == BASKET_CHECKS
    assert all(a.feedback.value is True for a in assessments.values())
    assert {a.source.source_type for a in assessments.values()} == {"CODE"}


def test_a_triggered_guardrail_is_on_the_trace(store, agent):  # noqa: F811
    blocked = BasketIntent(kind="general_question", reply="Le lait est à $5.")
    trace, _ = read(say(agent, blocked).trace_id)
    assert trace.info.tags["guardrails"] == "price"

    trace, _ = read(agent.send("x" * 1001, "t1").trace_id)
    assert trace.info.tags["guardrails"] == "message_too_long"

    trace, _ = read(say(agent, update("lait")).trace_id)
    assert "guardrails" not in trace.info.tags


def test_a_thumbs_down_in_the_web_app_reaches_its_trace(store, agent):  # noqa: F811
    with TestClient(create_app(agent=agent)) as client:
        thread = client.post("/api/conversations").json()["id"]
        url = f"/api/conversations/{thread}"
        agent.extractor.intents.append(update("lait"))
        client.post(f"{url}/messages", json={"text": "Du lait"})
        reply = client.get(url).json()["messages"][-1]

        body = {"trace_id": reply["trace_id"], "value": False}
        assert client.post(f"{url}/feedback", json=body).status_code == 200
        body["comment"] = "Mauvais lait"
        assert client.post(f"{url}/feedback", json=body).status_code == 200

        body["trace_id"] = "tr-of-someone-else"
        assert client.post(f"{url}/feedback", json=body).status_code == 404
        assert client.get(url).json()["messages"][-1]["feedback"] is False

    trace, _ = read(reply["trace_id"])
    # The comment completed the first opinion: there is only one.
    [feedback] = [
        a for a in trace.info.assessments if a.name == tracing.FEEDBACK_NAME
    ]
    assert feedback.feedback.value is False
    assert feedback.rationale == "Mauvais lait"
    assert feedback.source.source_type == "HUMAN"
    assert feedback.metadata["reply_shown"] == reply["text"]


def test_an_unavailable_store_changes_no_reply(  # noqa: F811
    store, agent, monkeypatch
):
    def refuse(*args, **kwargs):
        raise OSError("MLflow is down")

    for name in ("log_feedback", "update_current_trace", "log_assessment"):
        monkeypatch.setattr(mlflow, name, refuse)

    response = say(agent, update("lait"))
    assert response.status is TurnStatus.BASKET_READY
    assert tracing.record_feedback(response.trace_id, True) is None

    monkeypatch.setattr(mlflow, "start_span", refuse)
    response = say(agent, update("riz"))
    assert response.status is TurnStatus.BASKET_READY
    assert response.trace_id is None


# ============================================================
# TERMINAL
# ============================================================

def test_terminal_feedback_goes_to_the_last_reply(
    agent, monkeypatch  # noqa: F811
):
    saved = []

    def record(trace_id, value, comment, previous_id=None):
        saved.append((trace_id, value, comment, previous_id))
        return "feedback-1"

    monkeypatch.setattr("src.alpha.cli.record_feedback", record)
    monkeypatch.setattr(
        "src.alpha.agents.grocery_agent.trace_id_of", lambda span: "tr-1"
    )
    agent.extractor.intents += [update("lait"), ProviderError("x")]

    screen = run(
        agent,
        monkeypatch,
        "/bien",
        "du lait",
        "/BIEN",
        "/mauvais Pas le BON lait",
        "/reset",
        "/mauvais",
    )

    # Before any reply and after /reset, there is nothing to judge.
    assert screen.count("Aucune réponse enregistrée") == 2
    assert saved == [
        ("tr-1", True, "", None),
        ("tr-1", False, "Pas le BON lait", "feedback-1"),
    ]
