"""The web API, with the real agent graph and both LLM calls replaced."""

import json

import pytest

from fastapi.testclient import TestClient

from src.alpha.api import create_app
from src.alpha.models.common import ProviderError
from src.alpha.schemas.schema_intent import BasketIntent
from src.alpha.tools.flyer_reference import DEFAULT_FLYER_DIR
from tests.test_agent import agent, classifier, retriever, update  # noqa: F401


@pytest.fixture
def client(agent):  # noqa: F811
    with TestClient(create_app(agent=agent)) as client:
        yield client


@pytest.fixture
def chat(client, agent):  # noqa: F811
    thread = client.post("/api/conversations").json()["id"]

    def send(intent, text="message", lang="en"):
        agent.extractor.intents.append(intent)
        response = client.post(
            f"/api/conversations/{thread}/messages", json={"text": text, "lang": lang}
        )
        assert response.status_code == 200
        return [json.loads(line) for line in response.text.splitlines()]

    send.thread = thread
    return send


def test_a_turn_streams_the_real_steps_then_the_flyer(chat):
    events = chat(update("lait", "riz"))
    running = [e["step"] for e in events if e.get("state") == "running"]
    done = [e["step"] for e in events if e.get("state") == "done"]
    reply = events[-1]

    assert running == done == [a["step"] for a in reply["message"]["activity"]]
    assert running[:6] == [
        "understand_request",
        "update_basket",
        "retrieve_products",
        "filter_products",
        "optimize",
        "respond",
    ]
    assert reply["flyer"]["strategy"]["total_cents"] > 0
    assert reply["message"]["text"].startswith("Here is the cheapest combination")


def test_a_question_keeps_the_flyer_and_is_answered_from_it(chat):
    before = chat(update("yogourt grec nature"))[-1]["flyer"]
    intent = BasketIntent(kind="general_question", reply="Je ne sais pas.")
    events = chat(intent, "Compare the prices")

    assert events[-1]["flyer"] == before
    assert "You save $0.40" in events[-1]["message"]["text"]
    assert [e["step"] for e in events if e.get("state") == "running"] == [
        "understand_request",
        "respond",
    ]


def test_a_failure_keeps_the_previous_flyer(chat):
    before = chat(update("lait"))[-1]["flyer"]
    after = chat(ProviderError("simulated outage"))[-1]

    assert after["message"]["failed"]
    assert after["flyer"] == before


def test_french_replies_are_the_agent_own_words(chat):
    text = chat(update("lait"), lang="fr")[-1]["message"]["text"]
    assert text.startswith("Voici le panier le moins cher")


def test_several_packages_become_a_proposal_to_approve(chat):
    message = chat(update("pain", unsupported=["quantité : 3 pains"]))[-1]["message"]

    assert message["notes"] == []
    assert message["proposals"][0]["quantity"] == 3
    assert "Pain" in message["proposals"][0]["offer"]["name"]


def test_a_conversation_can_be_reloaded(client, chat):
    flyer = chat(update("lait"))[-1]["flyer"]
    saved = client.get(f"/api/conversations/{chat.thread}").json()

    assert saved["flyer"] == flyer
    assert [m["role"] for m in saved["messages"]] == ["user", "assistant"]
    assert client.get("/api/conversations/unknown").status_code == 404


def test_a_button_question_needs_no_llm(client, chat, agent):  # noqa: F811
    chat(update("lait"))
    asked = len(agent.extractor.received)
    reply = client.post(
        f"/api/conversations/{chat.thread}/questions", json={"topic": "stores"}
    )

    assert "I recommend 1 store" in reply.json()["text"]
    assert len(agent.extractor.received) == asked


def test_saved_offers_are_read_again_from_the_catalogue(client, chat):
    offer = chat(update("lait"))[-1]["flyer"]["matches"][0]["offer"]
    found = client.get(
        "/api/offers", params={"ids": [offer["offer_id"], "EcoMax#gone"]}
    ).json()

    assert list(found) == [offer["offer_id"]]
    assert found[offer["offer_id"]]["price_cents"] == offer["price_cents"]


@pytest.mark.skipif(
    not (DEFAULT_FLYER_DIR / "EcoMax" / "flyer_page_1.png").exists(),
    reason="the flyer images are local only and not in Git",
)
def test_images_and_pages_are_served(client):
    assert client.get("/api/flyers/EcoMax/1.png").headers["content-type"] == "image/png"
    assert client.get("/api/art/EcoMax/0.png").content.startswith(b"\x89PNG")
    assert client.get("/api/flyers/EcoMax/9.png").status_code == 404
    assert client.get("/api/art/EcoMax/99.png").status_code == 404
    assert client.get("/api/flyers/Unknown/1.png").status_code == 422
    assert "PanierPilot" in client.get("/").text


def test_bad_input_and_foreign_hosts_are_refused(client, chat):
    url = f"/api/conversations/{chat.thread}/messages"

    assert client.post(url, json={"text": "  "}).status_code == 422
    assert client.post(url, json={"text": "x" * 1001}).status_code == 422
    assert client.get("/api/status", headers={"host": "evil.test"}).status_code == 400


def test_without_a_credential_the_page_still_opens(monkeypatch):
    def refuse():
        raise RuntimeError("no credential")

    monkeypatch.setattr("src.alpha.api.build_default_agent", refuse)

    with TestClient(create_app()) as client:
        thread = client.post("/api/conversations").json()["id"]
        reply = client.post(
            f"/api/conversations/{thread}/messages", json={"text": "lait"}
        )
        assert reply.status_code == 503
        assert client.get("/api/status").json() == {"agent": "error"}
        assert client.get("/").status_code == 200
