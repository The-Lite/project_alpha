"""An impossible basket: the reply names the limit that is really to blame."""

import json

import pytest

from fastapi.testclient import TestClient

from src.alpha.agents.state import TurnStatus
from src.alpha.api import create_app
from src.alpha.schemas.schema_intent import BasketIntent
from src.alpha.schemas.schema_request import ProductRequest
from tests.test_agent import (  # noqa: F401
    agent,
    classifier,
    retriever,
    say,
    update,
)

# In the catalogues, no store sells both.
PRODUCTS = [
    ProductRequest(name="brocoli"),
    ProductRequest(name="tomates en grappe", amount="1 kg"),
]


@pytest.fixture(autouse=True)
def only_fresh_tomatoes(classifier):  # noqa: F811
    """What the real filter does: a sauce is not a tomato."""

    classifier.forbidden.add("sauce")


def one_store(**fields):
    return BasketIntent(
        kind="update_basket", add=PRODUCTS, max_stores=1, **fields
    )


@pytest.mark.parametrize("budget", [None, 150])
def test_the_budget_is_not_blamed_for_a_missing_product(agent, budget):  # noqa: F811
    response = say(agent, one_store(budget_dollars=budget, price_match=True))

    assert response.status is TurnStatus.INFEASIBLE
    assert "Aucun magasin ne vend à lui seul" in response.text
    assert "ÉcoMax, mais il y manque « tomates en grappe »" in response.text
    assert "jusqu'à 2 magasins" in response.text
    assert "budget" not in response.text.casefold()

    solved = say(agent, update(max_stores=2))
    assert solved.status is TurnStatus.BASKET_READY


def test_a_real_budget_problem_still_names_the_budget(agent):  # noqa: F811
    response = say(agent, update("lait", "riz", budget_dollars=1))

    assert response.status is TurnStatus.INFEASIBLE
    assert "Votre budget de 1,00 $" in response.text
    assert "manque" not in response.text


def test_the_web_app_says_the_same_in_english(agent):  # noqa: F811
    with TestClient(create_app(agent=agent)) as client:
        thread = client.post("/api/conversations").json()["id"]
        agent.extractor.intents.append(one_store(budget_dollars=150))
        reply = client.post(
            f"/api/conversations/{thread}/messages", json={"text": "x", "lang": "en"}
        )
    text = json.loads(reply.text.splitlines()[-1])["message"]["text"]

    assert "No single store sells everything" in text
    assert "“tomates en grappe” would be missing" in text
    assert "budget" not in text
