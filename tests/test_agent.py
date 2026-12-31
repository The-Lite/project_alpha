"""
The conversational agent.

Real: the graph, the JSON catalogues, R2 and CP-SAT. Replaced: the two LLM
calls. `Script` plays the intent extractor and returns prepared intents;
`FakeClassifier` plays the semantic filter.
"""

from dataclasses import dataclass, field
from pathlib import Path

import pytest

from src.alpha.agents.grocery_agent import AlphaAgent
from src.alpha.agents.nodes import apply_changes
from src.alpha.agents.state import TurnStatus
from src.alpha.memory import PreferenceStore
from src.alpha.models.common import ProviderError
from src.alpha.schemas.schema_intent import (
    BasketIntent,
    ConversationBasket,
    Preferences,
    ProductChange,
    ProductPreference,
)
from src.alpha.schemas.schema_relevance import RelevanceResult, RelevanceVerdict
from src.alpha.schemas.schema_request import ProductRequest
from src.alpha.tools.catalog import ProductCatalog
from src.alpha.tools.pipeline import RetrievalPipeline
from src.alpha.tools.retrieval import build_retriever
from src.alpha.tools.semantic_filter import SemanticFilterService

ROOT = Path(__file__).resolve().parents[1]


class Script:
    """Return one prepared intent per message, and record what it was sent."""

    def __init__(self):
        self.intents = []
        self.received = []

    def extract(self, message, basket, pending_question=None, history=""):
        self.received.append((message, basket, pending_question, history))
        intent = self.intents.pop(0)
        if isinstance(intent, Exception):
            raise intent
        return intent


@dataclass
class FakeClassifier:
    """Reject names containing a forbidden word; fail for chosen queries."""

    forbidden: set = field(default_factory=set)
    failing: set = field(default_factory=set)
    queries: list = field(default_factory=list)

    def classify(self, request):
        self.queries.append(request.query)
        if request.query in self.failing:
            raise ProviderError("simulated outage")
        return RelevanceResult(
            verdicts=[
                RelevanceVerdict(
                    candidate_id=candidate.candidate_id,
                    is_relevant=not any(
                        word in candidate.name.casefold()
                        for word in self.forbidden
                    ),
                    reason="Règle de test.",
                )
                for candidate in request.candidates
            ]
        )


@pytest.fixture(scope="module")
def retriever():
    catalog = ProductCatalog(ROOT / "Project_Alpha_Products_V3")
    catalog.load()
    return build_retriever("R2_lexical", catalog)


@pytest.fixture
def classifier():
    return FakeClassifier()


@pytest.fixture
def agent(retriever, classifier, tmp_path):
    return AlphaAgent(
        extractor=Script(),
        pipeline=RetrievalPipeline(retriever, SemanticFilterService(classifier)),
        preferences=PreferenceStore(tmp_path / "preferences.json"),
    )


def update(*add, **fields):
    products = [ProductRequest(name=name) for name in add]
    return BasketIntent(kind="update_basket", add=products, **fields)


def say(agent, intent, thread="t1", **options):
    agent.extractor.intents.append(intent)
    return agent.send("message", thread, **options)


def names(response):
    return [product.name for product in response.basket.products]


def nodes(response):
    return [step.node for step in response.steps]


# ============================================================
# ONE TURN
# ============================================================

def test_a_complete_request_goes_through_every_node(agent):
    started = []
    response = say(
        agent, update("lait", "riz", budget_dollars=30), on_step=started.append
    )

    assert response.status is TurnStatus.BASKET_READY
    assert nodes(response) == started == [
        "understand_request",
        "update_basket",
        "retrieve_products",
        "filter_products",
        "optimize",
        "respond",
    ]

    result = response.basket_result
    assert len(result.selected_offers) == 2
    assert result.total_cents == sum(
        line.price_cents for line in result.selected_offers
    )
    assert result.remaining_budget_cents == 3000 - result.total_cents


def test_the_budget_is_optional_and_two_stores_is_the_default(agent):
    response = say(agent, update("lait"))

    assert response.basket.budget_cents is None
    assert response.basket.max_stores == 2
    assert response.basket_result.remaining_budget_cents is None


def test_a_general_question_skips_the_pipeline(agent, classifier):
    intent = BasketIntent(kind="general_question", reply="Bonjour !")
    response = say(agent, intent)

    assert response.text == "Bonjour !"
    assert nodes(response) == ["understand_request", "respond"]
    assert classifier.queries == []


def test_a_price_invented_by_the_llm_is_never_shown(agent):
    intent = BasketIntent(kind="general_question", reply="Le lait coûte 3,99 $.")

    assert "3,99" not in say(agent, intent).text


def test_unsupported_requests_are_reported(agent):
    response = say(agent, update("pain", unsupported=["quantité : 3 pains"]))

    assert response.status is TurnStatus.BASKET_READY
    assert "Non pris en charge : quantité : 3 pains." in response.notes


# ============================================================
# SEVERAL TURNS
# ============================================================

def test_changing_the_budget_keeps_the_rest_and_filters_nothing_again(
    agent, classifier
):
    say(agent, update("lait", "riz", budget_dollars=30, max_stores=1))
    calls = len(classifier.queries)

    response = say(agent, update(budget_dollars=45.5))

    assert response.basket.budget_cents == 4550
    assert response.basket.max_stores == 1
    assert names(response) == ["lait", "riz"]
    assert len(classifier.queries) == calls


def test_adding_and_removing_products(agent):
    say(agent, update("lait", "riz", budget_dollars=40))
    response = say(agent, update("gruau", remove=[2]))

    assert names(response) == ["lait", "gruau"]
    assert response.basket.budget_cents == 4000
    assert len(response.basket_result.selected_offers) == 2


def test_changing_the_store_limit(agent):
    say(agent, update("lait", "riz", "gruau", max_stores=3))
    response = say(agent, update(max_stores=1))

    assert response.basket.max_stores == 1
    assert response.basket_result.store_count == 1


def test_brand_and_size_survive_later_changes(agent):
    lait = ProductRequest(name="lait", size="2 L")
    say(agent, BasketIntent(kind="update_basket", add=[lait]))
    say(agent, update(change=[ProductChange(number=1, brand="Ferme Dorée")]))
    response = say(agent, update("riz"))

    product = response.basket.products[0]
    assert (product.brand, product.size) == ("Ferme Dorée", "2 L")

    chosen = response.basket_result.selected_offers[0].offer.product
    assert (chosen.brand, chosen.unit) == ("Ferme Dorée", "2 L")


def test_messages_accumulate_and_reach_the_llm(agent):
    say(agent, update("lait"))
    say(agent, update("riz"))

    _, basket, _, history = agent.extractor.received[1]
    assert [product.name for product in basket.products] == ["lait"]
    assert "Client : message" in history and "Alpha : " in history


def test_show_basket_reads_the_saved_result(agent):
    first = say(agent, update("lait"))
    shown = say(agent, BasketIntent(kind="show_basket"))

    assert shown.status is TurnStatus.BASKET_READY
    assert shown.basket_result == first.basket_result
    assert "optimize" not in nodes(shown)


def test_a_budget_given_before_any_product_is_kept(agent):
    first = say(agent, update(budget_dollars=30))
    assert first.status is TurnStatus.NEEDS_CLARIFICATION

    second = say(agent, update("lait"))
    assert second.basket.budget_cents == 3000
    assert second.status is TurnStatus.BASKET_READY


# ============================================================
# MISSING PRODUCTS AND LIMITS
# ============================================================

def test_a_missing_product_is_explained_and_never_removed(agent, classifier):
    classifier.forbidden = {"beurre"}
    response = say(agent, update("lait", "beurre"))

    assert response.status is TurnStatus.MISSING_PRODUCTS
    assert "« beurre »" in response.text and "« lait »" not in response.text
    assert "Beurre salé" in response.text
    assert names(response) == ["lait", "beurre"]
    # The other product is still optimized, as a partial basket.
    assert response.basket_result is None
    assert len(response.partial_result.selected_offers) == 1

    # The next message continues the same conversation.
    response = say(agent, update(remove=[2]))
    assert agent.extractor.received[1][2] is not None
    assert response.status is TurnStatus.BASKET_READY
    assert response.pending_question is None


def test_an_unknown_product_skips_the_semantic_filter(agent, classifier):
    response = say(agent, update("zzzz inexistant"))

    assert response.status is TurnStatus.MISSING_PRODUCTS
    assert "filter_products" not in nodes(response)
    assert classifier.queries == []


def test_an_unknown_brand_is_not_relaxed(agent):
    lait = ProductRequest(name="lait", brand="Lactantia")
    response = say(agent, BasketIntent(kind="update_basket", add=[lait]))

    assert response.status is TurnStatus.MISSING_PRODUCTS
    assert "Lactantia" in response.text
    assert response.basket.products[0].brand == "Lactantia"


# ============================================================
# WEIGHTS AND SIZES
# Regression: « Je veux du lait 2 %, 1 kg de bananes et de la poitrine de
# poulet » used to reject the bananas, because no package says "1 kg".
# ============================================================

def request(name, **fields):
    return ProductRequest(name=name, **fields)


def ask(*products, **fields):
    return BasketIntent(kind="update_basket", add=list(products), **fields)


def lines(result):
    return {line.request.name: line for line in result.selected_offers}


def test_the_failing_conversation_now_gives_a_complete_basket(
    agent, classifier
):
    # What the real filter rejects for these three requests.
    classifier.forbidden = {
        "1 %", "pain", "riz", "champignons", "croquettes", "ailes",
        "cuisse", "pilons", "entier",
    }
    response = say(
        agent,
        ask(
            request("lait 2 %"),
            request("bananes", amount="1 kg"),
            request("poitrine de poulet"),
        ),
    )

    assert response.status is TurnStatus.BASKET_READY
    chosen = lines(response.basket_result)
    assert set(chosen) == {"lait 2 %", "bananes", "poitrine de poulet"}

    # 0,59 $/lb is 1,30 $/kg.
    bananas = chosen["bananes"]
    assert bananas.estimated and bananas.offer.product.unit in ("lb", "kg")
    assert "environ" in response.text

    # A package has an exact price. Loose chicken is mentioned, per kg.
    assert not chosen["poitrine de poulet"].estimated
    [note] = [note for note in response.notes if "aussi vendu au poids" in note]
    assert "5,29 $/lb, soit 11,66 $/kg" in note

    # « les bananes les moins chères » is not an unsupported request.
    again = say(
        agent,
        update(unsupported=["banane moins chère : préférence de prix"]),
    )
    assert again.status is TurnStatus.BASKET_READY
    assert not any("Non pris en charge" in note for note in again.notes)


def test_the_weight_changes_the_estimate_without_a_new_filtering_call(
    agent, classifier
):
    one = say(agent, ask(request("bananes", amount="1 kg"))).basket_result
    calls = len(classifier.queries)

    change = ProductChange(number=1, amount="2 kg")
    two = say(agent, update(change=[change])).basket_result

    assert one.total_cents == 130  # 0,59 $ / 0,45359237 kg
    assert two.total_cents == 260
    assert len(classifier.queries) == calls


def test_a_missing_weight_is_asked_and_the_rest_is_optimized(agent):
    response = say(agent, update("bananes", "lait"))

    assert response.status is TurnStatus.NEEDS_WEIGHT
    assert "0,59 $/lb, soit 1,30 $/kg" in response.text
    assert "Quel poids" in response.text
    assert response.basket_result is None
    assert list(lines(response.partial_result)) == ["lait"]
    assert names(response) == ["bananes", "lait"]

    answer = ProductChange(number=1, amount="1 kg")
    complete = say(agent, update(change=[answer]))
    assert complete.status is TurnStatus.BASKET_READY
    assert complete.partial_result is None
    assert len(complete.basket_result.selected_offers) == 2


def test_a_wanted_size_is_flexible_but_an_exact_size_is_not(agent):
    flexible = say(agent, ask(request("lait", amount="3 L")), thread="a")
    unit = flexible.basket_result.selected_offers[0].offer.product.unit
    assert unit == "4 L"

    # No package this big: the closest basket is given, and explained.
    huge = say(agent, ask(request("lait", amount="9 L")), thread="b")
    assert huge.status is TurnStatus.BASKET_READY
    assert any("n'atteint pas la quantité" in note for note in huge.notes)

    exact = say(agent, ask(request("lait", size="3 L")), thread="c")
    assert exact.status is TurnStatus.MISSING_PRODUCTS
    assert "format exact « 3 L »" in exact.text


def test_the_budget_wins_over_a_wanted_size(agent):
    response = say(
        agent, ask(request("lait 2 %", amount="4 L"), budget_dollars=5)
    )

    # 4 L costs 7,49 $. The budget is a limit, the size is a wish.
    assert response.status is TurnStatus.BASKET_READY
    assert response.basket_result.total_cents <= 500
    assert any("n'atteint pas la quantité" in note for note in response.notes)


def test_an_infeasible_partial_basket_says_what_it_leaves_out(agent):
    response = say(agent, update("lait", "bananes", budget_dollars=1))

    assert response.status is TurnStatus.INFEASIBLE
    assert "Ce calcul n'inclut pas encore : « bananes »." in response.notes


def test_a_new_exact_size_replaces_the_amount():
    start = ConversationBasket(products=[request("lait", amount="2 L")])
    change = ProductChange(number=1, size="4 L")
    basket, _, _ = apply_changes(start, update(change=[change]), Preferences())

    assert basket.products[0] == request("lait", size="4 L")


def test_an_infeasible_budget_reports_the_real_minimum(agent):
    minimum = say(agent, update("lait", "riz")).basket_result.total_cents
    response = say(agent, update(budget_dollars=1))

    assert response.status is TurnStatus.INFEASIBLE
    assert f"{minimum // 100},{minimum % 100:02d} $" in response.text
    assert response.basket.budget_cents == 100
    assert response.basket_result is None

    # Accepting exactly that amount must work.
    accepted = say(agent, update(budget_dollars=minimum / 100))
    assert accepted.basket_result.total_cents == minimum


def test_an_infeasible_store_limit_reports_how_many_are_needed(agent):
    # In the catalogues, each of these is sold by a different store.
    response = say(agent, update("café", "croissants", max_stores=1))

    assert response.status is TurnStatus.INFEASIBLE
    assert response.basket.max_stores == 1
    assert "C'est possible en visitant jusqu'à 2 magasins" in response.text


@pytest.mark.parametrize(
    "intent",
    [
        update(remove=[9]),
        update(change=[ProductChange(number=0, name="x")]),
        update(max_stores=8),
        update(budget_dollars=-5),
    ],
)
def test_an_impossible_change_asks_and_changes_nothing(agent, intent):
    before = say(agent, update("lait", budget_dollars=20)).basket
    response = say(agent, intent)

    assert response.status is TurnStatus.NEEDS_CLARIFICATION
    assert response.basket == before


# ============================================================
# ERRORS
# ============================================================

def test_a_filtering_failure_is_an_error_not_a_missing_product(
    agent, classifier
):
    classifier.failing = {"lait"}
    response = say(agent, update("riz", "lait"))

    assert response.status is TurnStatus.ERROR
    assert "lait" in response.error and "simulated outage" in response.error
    assert "problème technique" in response.text
    assert names(response) == ["riz", "lait"]
    assert "optimize" not in nodes(response)

    # Retrying keeps what was already validated.
    classifier.failing = set()
    classifier.queries.clear()
    assert say(agent, update()).status is TurnStatus.BASKET_READY
    assert classifier.queries == ["lait"]


def test_an_intent_failure_keeps_the_basket(agent):
    say(agent, update("lait"))
    response = say(agent, ProviderError("down"))

    assert response.status is TurnStatus.ERROR
    assert names(response) == ["lait"]
    assert nodes(response) == ["understand_request", "respond"]


def test_a_retrieval_failure_is_an_error(agent, monkeypatch):
    def broken(request, allowed_stores=None):
        raise OSError("disk")

    monkeypatch.setattr(agent.pipeline, "retrieve", broken)

    assert say(agent, update("lait")).status is TurnStatus.ERROR


# ============================================================
# MEMORY
# ============================================================

def test_threads_are_isolated(agent):
    say(agent, update("lait", budget_dollars=20), thread="a")
    say(agent, update("riz"), thread="b")

    assert names(agent.current("a")) == ["lait"]
    assert names(agent.current("b")) == ["riz"]
    assert agent.current("b").basket.budget_cents is None
    assert agent.current("new").basket.products == []


def test_preferences_are_saved_only_when_asked_and_used_in_new_threads(agent):
    lait = ProductRequest(name="lait", brand="Ferme Dorée")
    say(agent, BasketIntent(kind="update_basket", add=[lait], max_stores=1))
    assert agent.preferences.load().is_empty

    remember = Preferences(
        max_stores=1,
        products=[ProductPreference(product="lait", brand="Ferme Dorée")],
    )
    saved = say(agent, BasketIntent(kind="update_basket", remember=remember))
    assert "optimize" not in nodes(saved)
    assert any("Préférence enregistrée" in note for note in saved.notes)

    response = say(agent, update("lait"), thread="tomorrow")
    assert response.basket.max_stores == 1
    assert response.basket.products[0].brand == "Ferme Dorée"
    assert any("Préférence appliquée" in note for note in response.notes)


def test_an_explicit_request_beats_a_preference():
    preferences = Preferences(
        max_stores=1, products=[ProductPreference(product="lait", brand="A")]
    )
    intent = BasketIntent(
        kind="update_basket",
        add=[ProductRequest(name="Lait", brand="B")],
        max_stores=3,
    )
    basket, notes, question = apply_changes(None, intent, preferences)

    assert (basket.max_stores, basket.products[0].brand) == (3, "B")
    assert notes == [] and question is None


def test_a_product_is_not_added_twice():
    start = ConversationBasket(products=[ProductRequest(name="lait")])
    basket, notes, _ = apply_changes(start, update("Lait"), Preferences())

    assert len(basket.products) == 1
    assert "déjà" in notes[0]


def test_giving_a_weight_by_adding_again_updates_the_line():
    start = ConversationBasket(
        products=[request("poitrine de poulet", brand="A"), request("lait")]
    )
    intent = ask(request("Poitrine de poulet", amount="1 kg"))
    basket, notes, _ = apply_changes(start, intent, Preferences())

    assert basket.products == [
        request("poitrine de poulet", brand="A", amount="1 kg"),
        request("lait"),
    ]
    assert "mis à jour" in notes[0]


def test_two_brands_of_one_product_stay_two_lines():
    start = ConversationBasket(products=[request("lait", brand="A")])
    basket, _, _ = apply_changes(
        start, ask(request("lait", brand="B")), Preferences()
    )

    assert [product.brand for product in basket.products] == ["A", "B"]


# ============================================================
# DOCUMENTATION
# ============================================================

@pytest.mark.skipif(
    not (ROOT / "docs" / "langgraph.md").exists(),
    reason="docs/ is local only and not in Git",
)
def test_the_documented_diagram_is_the_real_graph(agent):
    document = (ROOT / "docs" / "langgraph.md").read_text(encoding="utf-8")

    assert agent.graph.get_graph().draw_mermaid().strip() in document
