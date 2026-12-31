"""
The personalized flyer: comparisons, alternatives, savings and references.

Real: catalogues, R2, CP-SAT and the flyer dataset. Replaced: both LLM calls,
as in test_agent.py.
"""

from datetime import date

import pytest

from src.alpha.agents.flyer_answers import (
    Topic,
    answer,
    find_topic,
    translate_note,
)
from src.alpha.schemas.schema_flyer import (
    AlternativeKind,
    Basis,
    ReferenceStatus,
)
from src.alpha.schemas.schema_intent import BasketIntent
from src.alpha.schemas.schema_product import RawProduct
from src.alpha.schemas.schema_request import ProductRequest
from src.alpha.schemas.schema_store import Store
from src.alpha.tools.flyer import FlyerBuilder
from src.alpha.tools.flyer_reference import (
    DEFAULT_FLYER_DIR,
    FlyerIndex,
    size_key,
)
from tests.test_agent import agent, classifier, retriever, say, update  # noqa: F401


@pytest.fixture(scope="module")
def index():
    return FlyerIndex(today=date(2026, 10, 25))


@pytest.fixture
def build(agent, index):  # noqa: F811
    builder = FlyerBuilder(agent.pipeline, index)

    def run(intent, relaxed=None, steps=None):
        say(agent, intent)
        return builder.build(
            agent.state("t1"),
            {} if relaxed is None else relaxed,
            (steps if steps is not None else []).append,
        )

    return run


def request(name, **fields):
    return BasketIntent(
        kind="update_basket", add=[ProductRequest(name=name, **fields)]
    )


# ============================================================
# SECTIONS A AND B
# ============================================================

def test_the_main_match_is_the_plan_choice(build):
    flyer = build(update("lait", "riz"))

    main = [match.offer.offer_id for match in flyer.matches if match.main]
    planned = [
        line.offer.offer_id for store in flyer.strategy.stores for line in store.lines
    ]
    assert sorted(main) == sorted(planned)


def test_only_the_same_brand_product_and_size_are_compared(build):
    flyer = build(update("lait", "pain", "spaghetti", "boisson gazeuse cola"))

    assert flyer.comparisons
    for item in flyer.comparisons:
        assert len({(o.brand, o.name, size_key(o.unit)) for o in item.offers}) == 1
        assert len({o.store for o in item.offers}) == len(item.offers)
        assert item.prices_cents == sorted(item.prices_cents)
        assert item.saving_cents == item.prices_cents[item.against] - item.prices_cents[0]


def test_the_saving_is_against_the_next_cheapest_store_not_the_dearest(build):
    flyer = build(request("yogourt grec nature"))
    item = flyer.comparisons[0]

    # Catalogue: 4.69, 5.09, 5.19, 5.59, 5.89.
    assert item.prices_cents == [469, 509, 519, 559, 589]
    assert (item.against, item.saving_cents, item.saving_percent) == (1, 40, 8)


def test_a_cheaper_store_outside_the_plan_is_shown(build):
    flyer = build(update("lait", "yogourt grec nature", "riz", max_stores=1))
    in_plan = [item for item in flyer.comparisons if item.against_in_plan]
    plan_store = flyer.strategy.stores[0].store

    assert in_plan
    for item in in_plan:
        assert item.offers[item.against].store is plan_store
        assert item.offers[0].store is not plan_store


def test_loose_products_compare_the_advertised_price_then_the_wanted_weight(build):
    flyer = build(request("bananes"))
    assert flyer.comparisons[0].basis is Basis.PER_UNIT
    assert flyer.comparisons[0].unit == "lb"
    assert flyer.matches[0].offer.pay_cents is None
    assert flyer.strategy is None

    flyer = build(request("bananes", amount="2 lb"))
    item = flyer.comparisons[0]
    assert item.basis is Basis.REQUESTED_WEIGHT
    assert item.prices_cents[0] == 2 * 59
    assert flyer.strategy.estimated


# ============================================================
# SECTION C
# ============================================================

def test_better_value_is_cheaper_per_unit_and_says_what_differs(build):
    flyer = build(update("lait", "pain"))
    values = [
        item for item in flyer.alternatives
        if item.kind is AlternativeKind.BETTER_VALUE
    ]

    assert values
    for item in values:
        assert item.offer.unit_price.unit == item.instead_of.unit_price.unit
        assert item.offer.unit_price.cents < item.instead_of.unit_price.cents
        assert item.different_brand or item.different_size or item.different_product


def test_an_unknown_brand_gives_labelled_alternatives_and_one_search(
    build, classifier  # noqa: F811
):
    relaxed = {}
    flyer = build(request("lait", brand="Québon"), relaxed)

    assert flyer.matches == []
    assert flyer.unavailable[0].request.brand == "Québon"
    assert flyer.alternatives
    for item in flyer.alternatives:
        assert item.kind is AlternativeKind.CONSTRAINT_RELAXED
        assert item.unmet == ["brand"] and not item.meets_request

    calls = len(classifier.queries)
    build(update(budget_dollars=50), relaxed)
    assert len(classifier.queries) == calls


def test_a_rejected_product_is_never_said_to_satisfy_the_request(
    build, classifier  # noqa: F811
):
    classifier.forbidden = {"lait"}
    flyer = build(request("lait"))

    assert flyer.matches == [] and flyer.alternatives
    for item in flyer.alternatives:
        assert item.kind is AlternativeKind.NEAR_MISS
        assert "product" in item.unmet


# ============================================================
# SECTION D
# ============================================================

def test_the_strategy_adds_up(build):
    flyer = build(update("lait", "pain", "spaghetti"))
    plan = flyer.strategy

    assert sum(store.subtotal_cents for store in plan.stores) == plan.total_cents
    assert len(plan.stores) <= plan.max_stores
    assert len(plan.single_stores) == len(Store)
    for single in plan.single_stores:
        if single.total_cents is not None:
            assert single.total_cents >= plan.total_cents


def test_savings_only_count_the_same_item_elsewhere(build):
    plan = build(request("yogourt grec nature")).strategy
    assert (plan.saving_cents, plan.saving_lines) == (40, 1)

    # Sold in one store only: nothing to compare, so no saving is claimed.
    plan = build(BasketIntent(
        kind="update_basket",
        start_over=True,
        add=[ProductRequest(name="huile d'olive")],
    )).strategy
    assert (plan.saving_cents, plan.saving_lines) == (0, 0)


def test_a_partial_plan_names_what_it_leaves_out(build):
    flyer = build(update("bananes", "lait"))

    assert flyer.strategy.left_out == ["bananes"]
    assert [m.request.name for m in flyer.matches if m.main] == [
        "bananes",
        "lait",
    ]


def test_only_the_steps_that_ran_are_announced(build):
    steps = []
    build(request("bananes"), steps=steps)

    # No plan could be calculated: that step did not run.
    assert steps == [
        "match_stores",
        "compare_prices",
        "find_alternatives",
        "flyer_references",
    ]


# ============================================================
# ORIGINAL FLYERS
# ============================================================

needs_flyer_images = pytest.mark.skipif(
    not (DEFAULT_FLYER_DIR / "EcoMax" / "flyer_page_1.png").exists(),
    reason="the flyer images are local only and not in Git",
)


def raw(name, brand, price, unit):
    return RawProduct(name=name, brand=brand, price=price, unit=unit)


@needs_flyer_images
def test_a_reference_reports_the_printed_price(index):
    same = index.locate(Store.ECOMAX, raw("Bananes", "Sans marque", "0.69", "lb"))
    assert same.status is ReferenceStatus.VERIFIED
    assert same.page == 2 and same.box is not None

    other = index.locate(
        Store.ECOMAX, raw("Boisson gazeuse cola", "Montclair", "7.69", "12 x 355 mL")
    )
    assert other.status is ReferenceStatus.PRICE_DIFFERS
    assert other.printed_price_cents == 699


@needs_flyer_images
@pytest.mark.parametrize(
    "product",
    [
        raw("Beurre salé", "Domaine Prairie", "6.39", "454 g"),
        # Printed, but in another size, by another brand or priced per lb.
        raw("Spaghetti", "Chef Maison", "1.99", "450 g"),
        raw("Spaghetti", "Budget+", "1.99", "900 g"),
        raw("Bananes", "Sans marque", "0.69", "kg"),
    ],
)
def test_a_different_product_is_never_highlighted(index, product):
    reference = index.locate(Store.ECOMAX, product)

    assert reference.status is ReferenceStatus.NOT_PRINTED
    assert reference.box is None and reference.printed_price_cents is None


@needs_flyer_images
def test_the_flyer_period_is_checked(index):
    product = raw("Bananes", "Sans marque", "0.69", "lb")

    assert not index.locate(Store.ECOMAX, product).expired
    late = FlyerIndex(today=date(2026, 10, 29))
    assert late.locate(Store.ECOMAX, product).expired


def test_without_the_flyer_dataset_there_is_no_reference(tmp_path):
    empty = FlyerIndex(tmp_path)
    product = raw("Bananes", "Sans marque", "0.69", "lb")

    assert empty.locate(Store.ECOMAX, product) is None
    assert empty.art_url(product) is None


# ============================================================
# ANSWERS
# ============================================================

@pytest.mark.parametrize(
    ("message", "topic"),
    [
        ("Why did you recommend this milk?", Topic.WHY),
        ("Pourquoi ce yogourt ?", Topic.WHY),
        ("Which store is worth visiting?", Topic.STORES),
        ("Quel magasin choisir ?", Topic.STORES),
        ("compare the prices of milk", Topic.COMPARE),
        ("Trouve quelque chose de moins cher", Topic.ALTERNATIVES),
        ("Recommend another bread", Topic.ALTERNATIVES),
        ("Bonjour", None),
    ],
)
def test_questions_are_recognized(message, topic):
    assert find_topic(message) is topic


@pytest.mark.parametrize("lang", ["en", "fr"])
@pytest.mark.parametrize("topic", list(Topic))
def test_every_question_has_an_answer(build, topic, lang):
    empty = build(BasketIntent(kind="general_question", reply="Bonjour"))
    assert answer(topic, empty, lang)

    flyer = build(update("lait", "pain", "bananes"))
    assert answer(topic, flyer, lang)


def test_an_answer_uses_the_prices_on_screen(build):
    flyer = build(request("yogourt grec nature"))

    assert "You save $0.40 at FamiliPrix" in answer(Topic.COMPARE, flyer, "en")
    assert "0,40 $ chez FamiliPrix" in answer(Topic.COMPARE, flyer, "fr")
    assert "lowest price among 5 stores" in answer(Topic.WHY, flyer, "en")


def test_agent_notes_are_translated(agent):  # noqa: F811
    note = "« lait » est déjà dans votre panier."
    assert translate_note(note, "en") == "“lait” is already in your request."
    assert translate_note(note, "fr") == note
    assert translate_note("Autre chose.", "en") == "Autre chose."
