"""Price matching at ÉcoMax: the policy, the solver, the agent, the flyer."""

import itertools
import json
import random

from pathlib import Path

import pytest

from fastapi.testclient import TestClient

from src.alpha.agents.checks import check_turn
from src.alpha.agents.state import TurnStatus
from src.alpha.api import create_app
from src.alpha.schemas.schema_request import ProductRequest
from src.alpha.schemas.schema_store import Store
from src.alpha.tools.catalog import ProductCatalog
from src.alpha.tools.optimizer import optimize_basket
from src.alpha.tools.price_match import find_match, identity
from tests.test_agent import (  # noqa: F401
    agent,
    classifier,
    retriever,
    say,
    update,
)
from tests.test_optimizer import make_basket, make_offer

ROOT = Path(__file__).resolve().parents[1]
ECOMAX, FAMILIPRIX, RABAIS = Store.ECOMAX, Store.FAMILIPRIX, Store.RABAIS_PLUS


def item(store, price, name="Lait", brand="Ferme", unit="2 L"):
    return make_offer(store, name, price, brand, unit)


# ============================================================
# POLICY
# ============================================================

def test_the_cheapest_identical_item_is_matched():
    ours = item(ECOMAX, "5.00")
    best = item(RABAIS, "4.00")
    request = ProductRequest(name="lait")

    other, price = find_match(ours, [ours, item(FAMILIPRIX, "4.50"), best], request)
    assert (other, price.cents) == (best, 400)


@pytest.mark.parametrize(
    "ours, other",
    [
        # Another brand, size or name is another item.
        (item(ECOMAX, "5.00"), item(RABAIS, "4.00", brand="Autre")),
        (item(ECOMAX, "5.00"), item(RABAIS, "4.00", unit="1 L")),
        (item(ECOMAX, "5.00"), item(RABAIS, "4.00", name="Lait 2 %")),
        # Not cheaper.
        (item(ECOMAX, "4.00"), item(RABAIS, "4.00")),
        # Only ÉcoMax matches prices.
        (item(FAMILIPRIX, "5.00"), item(RABAIS, "4.00")),
        # Nothing proves that these are the same item.
        (item(ECOMAX, "5.00", brand=None), item(RABAIS, "4.00", brand=None)),
        (item(ECOMAX, "5.00", unit=None), item(RABAIS, "4.00", unit=None)),
    ],
)
def test_nothing_else_is_matched(ours, other):
    assert find_match(ours, [ours, other], ProductRequest(name="lait")) is None


# ============================================================
# SOLVER
# ============================================================

def two_products():
    return [
        [item(ECOMAX, "5.00"), item(RABAIS, "4.00")],
        [item(ECOMAX, "2.00", "Pain"), item(FAMILIPRIX, "3.00", "Pain")],
    ]


def test_matching_keeps_the_lowest_prices_and_saves_a_trip():
    off = optimize_basket(make_basket("lait", "pain"), two_products())
    on = optimize_basket(
        make_basket("lait", "pain", price_match_enabled=True), two_products()
    )

    assert (off.total_cents, off.store_count) == (600, 2)
    assert (on.total_cents, on.selected_stores) == (600, [ECOMAX])
    assert on.selected_offers[0].offer.store is ECOMAX
    assert on.selected_offers[0].matched_offer.store is RABAIS
    assert on.selected_offers[1].matched_offer is None


def test_no_match_is_asked_for_when_it_saves_no_trip():
    basket = make_basket("lait", price_match_enabled=True)
    result = optimize_basket(basket, two_products()[:1])

    assert result.selected_stores == [RABAIS]
    assert result.selected_offers[0].matched_offer is None


def test_against_brute_force_on_the_real_catalogues():
    """Lowest total first, then fewest stores, over every possible choice."""

    catalog = ProductCatalog(ROOT / "Project_Alpha_Products_V3")
    catalog.load()
    by_name = {}
    for store, products in catalog.catalog.items():
        for product in products:
            offer = make_offer(
                store, product.name, product.price, product.brand, product.unit
            )
            by_name.setdefault(product.name, []).append(offer)

    shared = sorted(name for name, offers in by_name.items() if len(offers) > 1)
    picker = random.Random(7)
    fewer_stores = 0

    for _ in range(40):
        chosen = picker.sample(shared, 4)
        limit = picker.choice([1, 2, 3])
        candidates = [by_name[name] for name in chosen]
        requests = [ProductRequest(name=name, amount="1 kg") for name in chosen]
        basket = make_basket(*chosen, max_stores=limit, price_match_enabled=True)
        basket.products = requests

        options = []
        for request, offers in zip(requests, candidates):
            priced = []
            for offer in offers:
                own = optimize_basket(
                    make_basket("x").model_copy(update={"products": [request]}),
                    [[offer]],
                ).total_cents
                priced.append((offer, own))
            options.append(
                [
                    (
                        offer.store,
                        min(
                            price
                            for other, price in priced
                            if other is offer
                            or (
                                offer.store is ECOMAX
                                and identity(other.product) == identity(offer.product)
                            )
                        ),
                    )
                    for offer, _ in priced
                ]
            )

        best = min(
            (
                (sum(cents for _, cents in combo), len({s for s, _ in combo}))
                for combo in itertools.product(*options)
                if len({store for store, _ in combo}) <= limit
            ),
            default=None,
        )
        result = optimize_basket(basket, candidates)
        if best is None:
            assert not result.has_basket
            continue
        assert (result.total_cents, result.store_count) == best

        regular = optimize_basket(
            basket.model_copy(update={"price_match_enabled": False}),
            candidates,
            fewest_stores=True,
        )
        if regular.has_basket:
            assert result.total_cents <= regular.total_cents
            fewer_stores += result.store_count < regular.store_count

    assert fewer_stores > 5


# ============================================================
# AGENT AND FLYER
# ============================================================

def test_the_user_turns_it_on_and_off(agent, classifier):  # noqa: F811
    regular = say(agent, update("lait 2 %", "œufs"))
    assert regular.basket_result.store_count == 2
    asked = len(classifier.queries)

    on = say(agent, update(price_match=True))
    result = on.basket_result
    assert on.status is TurnStatus.BASKET_READY
    assert result.total_cents == regular.basket_result.total_cents
    assert result.selected_stores == [ECOMAX]
    # The offers were already validated: no new model call.
    assert len(classifier.queries) == asked
    assert (
        "« lait 2 % » : demandez à ÉcoMax d'égaler le prix de Rabais Plus, "
        "4,69 $ au lieu de 4,99 $."
    ) in on.notes
    assert (
        "Sans égalisation des prix, le panier le moins cher coûterait 8,08 $, "
        "dans 2 magasins."
    ) in on.notes

    # Kept until the user changes their mind.
    assert say(agent, update("riz")).basket.price_match_enabled
    off = say(agent, update(price_match=False))
    assert not off.basket.price_match_enabled
    assert not any(line.matched_offer for line in off.basket_result.selected_offers)
    assert not any("galisation" in note for note in off.notes)


def test_the_checks_cover_a_matched_price(agent):  # noqa: F811
    response = say(agent, update("lait 2 %", "œufs", price_match=True))
    state = agent.state("t1")

    def results():
        return {check.name: check.passed for check in check_turn(response, state)}

    assert results()["price_matches_are_valid"]
    assert all(results().values())

    response.basket.price_match_enabled = False
    assert not results()["price_matches_are_valid"]

    response.basket.price_match_enabled = True
    line = response.basket_result.selected_offers[0]
    line.matched_offer = item(RABAIS, "4.69", brand="Autre")
    assert not results()["price_matches_are_valid"]
    assert not results()["offers_were_validated"]


@pytest.mark.parametrize("lang", ["en", "fr"])
def test_the_web_flyer_shows_the_matched_price(agent, lang):  # noqa: F811
    with TestClient(create_app(agent=agent)) as client:
        thread = client.post("/api/conversations").json()["id"]
        agent.extractor.intents.append(update("lait 2 %", "œufs", price_match=True))
        body = {"text": "message", "lang": lang}
        reply = client.post(f"/api/conversations/{thread}/messages", json=body)
        event = json.loads(reply.text.splitlines()[-1])
        why = client.post(
            f"/api/conversations/{thread}/questions",
            json={"topic": "why", "lang": lang, "request_index": 0},
        ).json()["text"]

    strategy = event["flyer"]["strategy"]
    [store] = strategy["stores"]
    milk = store["lines"][0]["offer"]
    assert (milk["price_cents"], milk["pay_cents"]) == (499, 469)
    assert milk["matched_store_name"] == "Rabais Plus"
    assert store["subtotal_cents"] == strategy["total_cents"] == 808
    assert strategy["single_stores"][0]["store"] == "EcoMax"
    assert strategy["single_stores"][0]["total_cents"] == 808

    [comparison] = [
        item for item in event["flyer"]["comparisons"] if item["against_in_plan"]
    ]
    assert comparison["price_matched"]

    notes = event["message"]["notes"]
    if lang == "en":
        assert (
            "“lait 2 %”: ask ÉcoMax to match the Rabais Plus price, "
            "$4.69 instead of $4.99."
        ) in notes
        assert notes[-1].endswith("would cost $8.08, at 2 stores.")
        assert "price matched: $4.69" in why
    else:
        assert "prix égalé : 4,69 $" in why
    assert "limit" not in why
