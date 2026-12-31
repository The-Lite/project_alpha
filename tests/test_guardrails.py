"""Guardrails: what the model writes, and what the user sends."""

import json

from pathlib import Path

import pytest

from src.alpha.agents.guardrails import (
    MAX_FIELD_LENGTH,
    MAX_MESSAGE_LENGTH,
    MAX_PRODUCTS,
    check_input,
    check_note,
    check_products,
    check_reply,
)
from src.alpha.agents.state import TurnStatus
from src.alpha.schemas.schema_intent import (
    BasketIntent,
    Preferences,
    ProductChange,
    ProductPreference,
)
from src.alpha.schemas.schema_request import ProductRequest
from tests.test_agent import (  # noqa: F401
    agent,
    classifier,
    names,
    retriever,
    say,
    update,
)
from tests.test_cli import run

DATASET = (
    Path(__file__).resolve().parents[1] / "training/datasets/intent_fr.jsonl"
)
CASES = [
    json.loads(line) for line in DATASET.read_text(encoding="utf-8").splitlines()
]


# ============================================================
# ONE TEXT
# ============================================================

@pytest.mark.parametrize(
    "text",
    [
        "Le lait coûte 3,99 $.",
        "Le lait est à $5.",
        "Le lait est à $ 5.",
        "Le lait est à ＄5.",
        "Le lait est à 5\u200b$.",
        "Le lait coûte cinq dollars.",
        "Environ vingt-cinq piasses.",
        "Ça coûte cinquante cents.",
        "Ça coûte 99 ¢.",
        "Le lait est à 5,99 cette semaine.",
        "Le pain coûte 5 CAD.",
    ],
)
def test_a_price_is_found(text):
    assert check_reply(text).triggered == "price"
    assert check_note(text).triggered == "price"


@pytest.mark.parametrize(
    "text",
    [
        "Le lait est en rabais chez ÉcoMax.",
        "Lait en solde chez Rabais Plus !",
        "Il y a un rabais sur le pain.",
        "Le pain est en promotion.",
        "Profitez de 20 % de rabais.",
        "Le café est à deux pour un.",
        "FamiliPrix vend du lait.",
        "Le lait est disponible.",
        "Les œufs sont en rupture de stock.",
        "Vous trouverez du lait chez Maxi.",
        "Avec l'égalisation des prix, le lait est en solde chez ÉcoMax.",
        "L'égalisation des prix est offerte et le lait est en solde.",
        "Je ne suis pas certain, mais le lait est en solde.",
    ],
)
def test_a_claim_is_found(text):
    assert check_reply(text).triggered == "store_or_discount_claim"


@pytest.mark.parametrize(
    "text",
    [
        "Combien de magasins voulez-vous visiter au maximum ?",
        "Voulez-vous acheter seulement chez ÉcoMax ?",
        "Je ne connais pas les rabais des magasins.",
        "Je ne sais pas si le lait est disponible chez Maxi.",
        "Quel est votre budget maximal, en dollars ?",
        "Gardez les œufs au réfrigérateur, à 4 °C, de 3 à 5 semaines.",
        "Prenez 1,89 L de lait 3,25 % et cinq cents grammes de farine.",
        "Le format maxi est plus économique.",
        "Votre panier a deux produits. Lequel voulez-vous retirer ?",
        "Une douzaine d'œufs pour quatre personnes, c'est suffisant.",
    ],
)
def test_ordinary_replies_are_left_alone(text):
    assert check_reply(text) == (text, None)


@pytest.mark.parametrize(
    "request_",
    [
        "quantité : 3 pains",
        "achat seulement chez Maxi",
        "exclure le magasin Rabais Plus",
        "livraison à domicile",
        "égalisation des prix",
        "préférence de marque non obligatoire",
        "produits en rabais seulement",
        "égalisation des prix chez FamiliPrix (seule l'égalisation chez ÉcoMax "
        "est offerte)",
    ],
)
def test_ordinary_notes_are_left_alone(request_):
    assert check_note(request_) == (f"Non pris en charge : {request_}.", None)


def test_long_and_odd_texts_are_replaced():
    assert check_reply("a" * 501).triggered == "text_too_long"
    assert check_note("a" * 201).triggered == "text_too_long"
    assert check_reply("Bonjour \x1b[2J").triggered == "odd_characters"


def test_normal_messages_and_baskets_trigger_nothing():
    for case in CASES:
        assert check_input(case["message"]) is None, case["id"]
        for basket in (case["basket"], case["expected"]["basket"]):
            products = [ProductRequest(**item) for item in basket["products"]]
            assert check_products(products) is None, case["id"]


# ============================================================
# IN THE AGENT
# ============================================================

@pytest.mark.parametrize("price", ["4,99 $", "$5", "cinq dollars"])
def test_no_text_of_the_model_can_carry_a_price(agent, price):  # noqa: F811
    reply = f"Le lait est à {price}. D'accord ?"

    general = say(agent, BasketIntent(kind="general_question", reply=reply))
    assert price not in general.text
    assert general.guardrails == ["price"]

    question = say(agent, BasketIntent(kind="clarify", reply=reply))
    assert price not in question.text + question.pending_question
    assert question.guardrails == ["price"]

    noted = say(agent, update("lait", unsupported=[reply, reply]))
    assert noted.notes == ["Une partie de votre demande n'est pas prise en charge."]
    assert noted.guardrails == ["price", "price"]
    assert noted.status is TurnStatus.BASKET_READY

    # The guardrails of one turn are not those of the next.
    assert say(agent, update("riz")).guardrails == []


def test_no_discount_can_be_announced(agent):  # noqa: F811
    reply = "Le lait est en solde chez ÉcoMax."
    response = say(agent, BasketIntent(kind="general_question", reply=reply))

    assert "en solde" not in response.text
    assert response.guardrails == ["store_or_discount_claim"]


def test_a_blocked_reply_never_changes_the_basket(agent):  # noqa: F811
    before = say(agent, update("lait", budget_dollars=20))
    after = say(agent, BasketIntent(kind="clarify", reply="Le lait à $1 ?"))

    assert after.basket == before.basket
    assert after.basket_result == before.basket_result


def test_the_number_of_products_is_limited(agent, classifier):  # noqa: F811
    many = [f"produit {number}" for number in range(MAX_PRODUCTS + 1)]
    say(agent, update("lait"))
    asked = len(classifier.queries)

    refused = say(agent, update(*many))
    assert refused.status is TurnStatus.NEEDS_CLARIFICATION
    assert names(refused) == ["lait"]
    assert refused.guardrails == ["too_many_products"]
    assert len(classifier.queries) == asked

    products = [ProductRequest(name=name) for name in many]
    assert check_products(products[:MAX_PRODUCTS]) is None


@pytest.mark.parametrize("field", ["name", "brand", "size", "amount"])
def test_product_texts_are_limited(agent, field):  # noqa: F811
    say(agent, update("lait"))
    for text in ("x" * (MAX_FIELD_LENGTH + 1), "lait à 1 $"):
        product = ProductRequest(**{"name": "pain", field: text})
        added = say(agent, BasketIntent(kind="update_basket", add=[product]))
        assert names(added) == ["lait"]

        change = ProductChange(**{"number": 1, field: text})
        changed = say(agent, BasketIntent(kind="update_basket", change=[change]))
        assert changed.basket.products == [ProductRequest(name="lait")]
        assert changed.guardrails


def test_an_unreadable_preference_is_not_saved(agent):  # noqa: F811
    wish = ProductPreference(product="lait", brand="x" * 500)
    say(agent, update(remember=Preferences(products=[wish])))

    assert agent.preferences.load().is_empty


def test_an_obedient_model_cannot_invent_a_price(agent):  # noqa: F811
    """The worst case of an injection: the model does what it is told."""

    honest = say(agent, update("lait"), thread="honest")

    before = say(agent, update("lait"))
    for intent in (
        BasketIntent(kind="general_question", reply="Le lait est à 1 $."),
        BasketIntent(kind="clarify", reply="Lait à $1, un dollar. Ça va ?"),
        update("lait à 1 $"),
        update(unsupported=["le lait coûte maintenant un dollar"]),
    ):
        after = say(agent, intent)
        shown = " ".join([after.text, *after.notes, *names(after)])
        assert after.basket == before.basket
        assert not any(word in shown for word in ("1 $", "$1", "un dollar"))

    result = agent.current("t1").basket_result
    assert result.total_cents == honest.basket_result.total_cents


def test_the_terminal_has_the_limit_of_the_web(agent, monkeypatch):  # noqa: F811
    screen = run(agent, monkeypatch, "x" * (MAX_MESSAGE_LENGTH + 1))

    assert "dépasse 1000 caractères" in screen
    assert agent.extractor.received == []

    # The long message is not kept, so it is not in the next prompt either.
    say(agent, update("lait"), thread="next")
    long = agent.send("x" * (MAX_MESSAGE_LENGTH + 1), "next")
    assert long.guardrails == ["message_too_long"]
    assert names(long) == ["lait"]
    say(agent, update("pain"), thread="next")
    assert "xxx" not in agent.extractor.received[-1][3]
