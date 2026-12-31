"""
Tests for the CP-SAT basket optimizer.

Most tests share this small price table (in dollars), so each expected
answer can be checked by hand:

              EcoMax   FamiliPrix   Rabais_Plus
    lait       5.00       4.00         6.00
    pain       3.00       4.00         2.00
    oeufs      4.00       5.00         4.50

    1 store : EcoMax                 5 + 3 + 4   = 12.00
    2 stores: FamiliPrix + Rabais    4 + 2 + 4.5 = 10.50
    3 stores: cheapest of each row   4 + 2 + 4   = 10.00
"""

import itertools
import random

from decimal import Decimal

import pytest

from src.alpha.schemas.schema_basket import (
    BasketResult,
    MissingReason,
    OptimizationStatus,
)
from src.alpha.schemas.schema_product import RawProduct
from src.alpha.schemas.schema_request import BasketRequest, ProductRequest
from src.alpha.schemas.schema_retrieval import MatchSource, RetrievedOffer
from src.alpha.schemas.schema_store import Store
from src.alpha.tools import optimizer
from src.alpha.tools.optimizer import optimize_basket
from src.alpha.tools.pricing import price_to_cents
from src.alpha.tools.search import ProductSearch

ECOMAX = Store.ECOMAX
FAMILIPRIX = Store.FAMILIPRIX
RABAIS = Store.RABAIS_PLUS


# ============================================================
# HELPERS
# ============================================================

def make_offer(store, name, price, brand=None, unit=None):
    return RetrievedOffer.build(
        store=store,
        product=RawProduct(
            name=name, brand=brand, price=Decimal(price), unit=unit
        ),
        score=1.0,
        sources=[MatchSource.EXACT_TOKEN],
    )


def make_basket(*names, **options):
    products = [ProductRequest(name=name) for name in names]
    return BasketRequest(products=products, **options)


@pytest.fixture
def candidates():
    return [
        [
            make_offer(ECOMAX, "Lait", "5.00"),
            make_offer(FAMILIPRIX, "Lait", "4.00"),
            make_offer(RABAIS, "Lait", "6.00"),
        ],
        [
            make_offer(ECOMAX, "Pain", "3.00"),
            make_offer(FAMILIPRIX, "Pain", "4.00"),
            make_offer(RABAIS, "Pain", "2.00"),
        ],
        [
            make_offer(ECOMAX, "Oeufs", "4.00"),
            make_offer(FAMILIPRIX, "Oeufs", "5.00"),
            make_offer(RABAIS, "Oeufs", "4.50"),
        ],
    ]


# ============================================================
# STORE LIMIT AND TOTAL COST
# ============================================================

@pytest.mark.parametrize(
    "max_stores, expected_total, expected_stores",
    [
        (1, 1200, [ECOMAX]),
        (2, 1050, [FAMILIPRIX, RABAIS]),
        (3, 1000, [ECOMAX, FAMILIPRIX, RABAIS]),
    ],
)
def test_cheapest_basket_for_each_store_limit(
    candidates, max_stores, expected_total, expected_stores
):
    basket = make_basket("lait", "pain", "oeufs", max_stores=max_stores)

    result = optimize_basket(basket, candidates)

    assert result.status is OptimizationStatus.OPTIMAL
    assert result.total_cents == expected_total
    assert result.selected_stores == expected_stores
    assert result.store_count == max_stores
    assert [line.product_index for line in result.selected_offers] == [0, 1, 2]


def test_total_is_the_sum_of_the_selected_prices(candidates):
    result = optimize_basket(make_basket("lait", "pain", "oeufs"), candidates)

    assert [line.price_cents for line in result.selected_offers] == [400, 200, 450]
    assert result.total_cents == 400 + 200 + 450


def test_default_limit_is_two_stores(candidates):
    result = optimize_basket(make_basket("lait", "pain", "oeufs"), candidates)

    assert result.store_count == 2


def test_no_common_store_is_infeasible_with_one_store():
    basket = make_basket("lait", "pain", max_stores=1)
    offers = [
        [make_offer(ECOMAX, "Lait", "1.00")],
        [make_offer(RABAIS, "Pain", "1.00")],
    ]

    result = optimize_basket(basket, offers)

    assert result.status is OptimizationStatus.INFEASIBLE


def test_a_store_without_a_selected_offer_is_not_visited():
    offers = [
        [make_offer(ECOMAX, "Lait", "1.00"), make_offer(RABAIS, "Lait", "9.00")]
    ]

    result = optimize_basket(make_basket("lait", max_stores=5), offers)

    assert result.selected_stores == [ECOMAX]


# ============================================================
# BUDGET
# ============================================================

def test_without_a_budget_nothing_remains_to_report(candidates):
    result = optimize_basket(make_basket("lait", "pain", "oeufs"), candidates)

    assert result.status is OptimizationStatus.OPTIMAL
    assert result.remaining_budget_cents is None


@pytest.mark.parametrize("budget, remaining", [(1500, 450), (1050, 0)])
def test_feasible_budget(candidates, budget, remaining):
    basket = make_basket("lait", "pain", "oeufs", budget_cents=budget)

    result = optimize_basket(basket, candidates)

    assert result.status is OptimizationStatus.OPTIMAL
    assert result.total_cents == 1050
    assert result.remaining_budget_cents == remaining


def test_budget_one_cent_too_low_is_infeasible(candidates):
    basket = make_basket("lait", "pain", "oeufs", budget_cents=1049)

    result = optimize_basket(basket, candidates)

    assert result.status is OptimizationStatus.INFEASIBLE
    assert result.selected_offers == []
    assert result.total_cents is None


# ============================================================
# CANDIDATES
# ============================================================

def test_missing_product_stops_the_optimization(candidates):
    candidates[1] = []

    result = optimize_basket(make_basket("lait", "pain", "oeufs"), candidates)

    assert result.status is OptimizationStatus.MISSING_CANDIDATES
    assert result.selected_offers == []
    assert len(result.missing_products) == 1
    assert result.missing_products[0].product_index == 1
    assert result.missing_products[0].reason is MissingReason.NO_CANDIDATES


def test_every_missing_product_is_reported():
    result = optimize_basket(make_basket("lait", "pain"), [[], []])

    assert [m.request.name for m in result.missing_products] == ["lait", "pain"]


def test_several_offers_for_one_product_in_the_same_store():
    offers = [
        [
            make_offer(ECOMAX, "Lait 2 %", "5.00"),
            make_offer(ECOMAX, "Lait 1 %", "4.25"),
            make_offer(ECOMAX, "Lait 3,25 %", "4.75"),
        ]
    ]

    result = optimize_basket(make_basket("lait"), offers)

    assert len(result.selected_offers) == 1
    assert result.selected_offers[0].offer.product.name == "Lait 1 %"


def test_the_same_product_requested_twice_is_paid_twice():
    offers = [make_offer(ECOMAX, "Lait", "4.00")]

    result = optimize_basket(make_basket("lait", "lait"), [offers, offers])

    assert [line.product_index for line in result.selected_offers] == [0, 1]
    assert result.total_cents == 800


# ============================================================
# BRAND, SIZE AND ALLOWED STORES
# ============================================================

@pytest.mark.parametrize(
    "requirement, expected_price",
    [
        ({}, 300),
        ({"brand": "elevage du nord"}, 500),
        ({"size": "1,5 KG"}, 700),
        ({"brand": "Élevage du Nord", "size": "1.5kg"}, 700),
    ],
)
def test_brand_and_size_beat_a_cheaper_offer(requirement, expected_price):
    basket = BasketRequest(
        products=[ProductRequest(name="poulet", **requirement)]
    )
    offers = [
        [
            make_offer(ECOMAX, "Poulet", "3.00", brand="Budget+", unit="1 kg"),
            make_offer(
                ECOMAX, "Poulet", "5.00", brand="Élevage du Nord", unit="1 kg"
            ),
            make_offer(
                ECOMAX, "Poulet", "7.00", brand="Élevage du Nord", unit="1,5 kg"
            ),
        ]
    ]

    result = optimize_basket(basket, offers)

    assert result.total_cents == expected_price


@pytest.mark.parametrize("requirement", [{"brand": "Inconnue"}, {"size": "9 kg"}])
def test_unmet_requirement_is_reported_not_relaxed(requirement):
    basket = BasketRequest(
        products=[ProductRequest(name="poulet", **requirement)]
    )
    offers = [[make_offer(ECOMAX, "Poulet", "3.00", brand="Budget+", unit="1 kg")]]

    result = optimize_basket(basket, offers)

    assert result.status is OptimizationStatus.MISSING_CANDIDATES
    assert result.missing_products[0].reason is MissingReason.CONSTRAINTS_NOT_MET


def test_allowed_stores_are_respected(candidates):
    basket = make_basket("lait", "pain", "oeufs", allowed_stores=[RABAIS])

    result = optimize_basket(basket, candidates)

    assert result.selected_stores == [RABAIS]
    assert result.total_cents == 600 + 200 + 450


@pytest.mark.parametrize(
    "requested, unit",
    [("1,5 kg", "1.5KG"), ("500 g", "500g"), ("2 L", "2 l"), ("1 kg", "2 kg")],
)
def test_size_rule_agrees_with_product_search(requested, unit):
    # Bypass __init__, which would load the brand file.
    search = ProductSearch.__new__(ProductSearch)
    request = ProductRequest(name="x", size=requested)
    offer = make_offer(ECOMAX, "x", "1.00", unit=unit)

    assert optimizer.is_eligible(offer, request, None) == search._matches_size(
        requested, unit
    )


# ============================================================
# INVALID INPUTS
# ============================================================

def test_wrong_number_of_candidate_lists_is_invalid():
    result = optimize_basket(make_basket("lait", "pain"), [[]])

    assert result.status is OptimizationStatus.INVALID_INPUT


def test_prices_convert_to_exact_cents():
    # float("19.99") * 100 is 1998.9999999999998
    assert price_to_cents(Decimal("19.99")) == 1999
    assert price_to_cents(Decimal("4.1")) == 410

    with pytest.raises(ValueError):
        price_to_cents(Decimal("1.999"))


# ============================================================
# SOLVER STATUS
# ============================================================

@pytest.mark.parametrize(
    "solver_status, expected",
    [
        (optimizer.cp_model.FEASIBLE, OptimizationStatus.FEASIBLE),
        (optimizer.cp_model.UNKNOWN, OptimizationStatus.SOLVER_FAILURE),
        (optimizer.cp_model.MODEL_INVALID, OptimizationStatus.SOLVER_FAILURE),
    ],
)
def test_solver_status_is_reported_honestly(
    candidates, monkeypatch, solver_status, expected
):
    # A stub, because a real timeout would make the test flaky.
    class StubSolver(optimizer.cp_model.CpSolver):
        def solve(self, model):
            super().solve(model)
            return solver_status

    monkeypatch.setattr(optimizer.cp_model, "CpSolver", StubSolver)

    result = optimize_basket(make_basket("lait", "pain", "oeufs"), candidates)

    assert result.status is expected
    assert result.has_basket == (expected is OptimizationStatus.FEASIBLE)


def test_a_failed_result_cannot_carry_a_total():
    with pytest.raises(ValueError):
        BasketResult(
            status=OptimizationStatus.INFEASIBLE, message="x", total_cents=100
        )


# ============================================================
# COMPARISON WITH EXHAUSTIVE SEARCH
# ============================================================

def cheapest_by_brute_force(offers, max_stores, budget):
    """Try every combination. Slow, but obviously correct."""

    best = None

    for combination in itertools.product(*offers):
        total = sum(int(offer.product.price * 100) for offer in combination)
        stores = {offer.store for offer in combination}

        if len(stores) > max_stores or total > budget:
            continue

        if best is None or total < best:
            best = total

    return best


@pytest.mark.parametrize("seed", range(30))
def test_solver_agrees_with_brute_force(seed):
    rng = random.Random(seed)
    offers = []

    for p in range(4):
        offers.append(
            [
                make_offer(
                    rng.choice(list(Store)),
                    f"Produit {p}-{o}",
                    str(Decimal(rng.randint(100, 900)) / 100),
                )
                for o in range(4)
            ]
        )

    max_stores = rng.randint(1, 3)
    budget = rng.randint(800, 2500)
    basket = make_basket(
        "a", "b", "c", "d", max_stores=max_stores, budget_cents=budget
    )

    result = optimize_basket(basket, offers)

    expected = cheapest_by_brute_force(offers, max_stores, budget)
    assert result.total_cents == expected
    assert (result.status is OptimizationStatus.INFEASIBLE) == (expected is None)


def test_equal_price_baskets_are_reproducible():
    offers = [[make_offer(store, "Lait", "4.00") for store in Store]]
    basket = make_basket("lait")

    first = optimize_basket(basket, offers)

    for _ in range(5):
        assert optimize_basket(basket, offers) == first
