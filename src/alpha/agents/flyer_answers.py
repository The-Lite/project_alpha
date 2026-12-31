"""
Assistant sentences about the flyer, in English or French.

The agent's LLM never sees a price, so it cannot say why a product was chosen
or which store is cheaper. These answers can: they are written from the
flyer's facts, without an LLM, and cannot disagree with what is on screen.
"""

import re

from enum import Enum
from typing import Literal

from src.alpha.agents import guardrails
from src.alpha.agents.responses import STORE_NAMES
from src.alpha.agents.state import AgentResponse, InfeasibilityHelp, TurnStatus
from src.alpha.schemas.schema_flyer import (
    Alternative,
    AlternativeKind,
    Basis,
    Comparison,
    Match,
    OfferCard,
    PersonalFlyer,
    ReasonCode,
)
from src.alpha.tools.search import ProductSearch

Language = Literal["en", "fr"]


class Topic(str, Enum):
    WHY = "why"
    COMPARE = "compare"
    ALTERNATIVES = "alternatives"
    STORES = "stores"


# Applied to text without accents, in this order.
TOPIC_PATTERNS = [
    (Topic.WHY, r"\b(why|pourquoi|explain|explique\w*|reason|raison)\b"),
    (
        Topic.STORES,
        r"\b(which|what|best|quel|quels|meilleur)\b.{0,25}"
        r"\b(stores?|shops?|supermarkets?|magasins?|epiceries?)\b",
    ),
    (Topic.COMPARE, r"\b(compar\w+|price difference|difference de prix)\b"),
    (
        Topic.ALTERNATIVES,
        r"\b(cheaper|less expensive|alternatives?|another|other|something else"
        r"|moins cher\w*|autres?|economi\w+|new recommendation"
        r"|nouvelles? recommandations?)\b",
    ),
]


def find_topic(message: str) -> Topic | None:

    text = ProductSearch._normalize(message)

    for topic, pattern in TOPIC_PATTERNS:
        if re.search(pattern, text):
            return topic

    return None


def find_requests(message: str, flyer: PersonalFlyer) -> list[int] | None:
    """The requests a message names. None when it names none of them."""

    def words(text: str) -> set[str]:
        found = re.findall(r"\w+", ProductSearch._normalize(text))
        return {ProductSearch._simplify_plural(w) for w in found if len(w) > 2}

    asked = words(message)
    named = {
        match.request_index
        for match in flyer.matches
        if words(match.request.name) & asked
    }

    return sorted(named) or None


# ============================================================
# FORMATTING
# ============================================================

def money(cents: int, lang: Language) -> str:

    if lang == "fr":
        return f"{cents // 100},{cents % 100:02d} $"

    return f"${cents // 100}.{cents % 100:02d}"


def count(number: int, word: str, plural: str | None = None) -> str:
    return f"{number} {word if number == 1 else plural or word + 's'}"


def quoted(text: str, lang: Language) -> str:
    return f"« {text} »" if lang == "fr" else f"“{text}”"


def price_of(card: OfferCard, lang: Language) -> str:

    price = money(card.price_cents, lang)

    if card.matched_store_name:
        about = "~ " if card.pay_estimated else ""
        paid = about + money(card.pay_cents, lang)
        return price + (
            f" (prix égalé : {paid}, comme chez {card.matched_store_name})"
            if lang == "fr"
            else f" (price matched: {paid}, as at {card.matched_store_name})"
        )

    if card.sold_by_weight:
        price += f"/{card.unit}"
        if card.pay_cents is not None:
            about = "environ" if lang == "fr" else "about"
            price += f" ({about} {money(card.pay_cents, lang)})"

    return price


def item_name(card: OfferCard) -> str:

    details = [card.brand, None if card.sold_by_weight else card.unit]
    details = [detail for detail in details if detail]

    return f"{card.name} ({', '.join(details)})" if details else card.name


# ============================================================
# QUESTIONS ABOUT THE FLYER
# ============================================================

def answer(
    topic: Topic,
    flyer: PersonalFlyer,
    lang: Language,
    requests: list[int] | None = None,
    offer_id: str | None = None,
) -> str:
    """Answer about some requests, or about all of them."""

    if topic is Topic.STORES:
        return _stores(flyer, lang)

    if topic is Topic.WHY and offer_id is not None:
        for item in flyer.alternatives:
            if item.offer.offer_id == offer_id and requests == [item.request_index]:
                return _why_alternative(item, lang)

    def wanted(index: int) -> bool:
        return requests is None or index in requests

    if topic is Topic.WHY:
        matches = [
            match
            for match in flyer.matches
            if wanted(match.request_index)
            and (match.offer.offer_id == offer_id if offer_id else match.main)
        ]
        if matches:
            return "\n\n".join(_why(match, flyer, lang) for match in matches)
        return (
            "Aucun produit validé à expliquer pour le moment."
            if lang == "fr"
            else "There is no validated product to explain yet."
        )

    if topic is Topic.COMPARE:
        comparisons = [
            item for item in flyer.comparisons if wanted(item.request_index)
        ]
        if comparisons:
            return "\n\n".join(_compare(item, lang) for item in comparisons)
        return (
            "Je n'ai pas d'écart de prix à montrer : je compare seulement la "
            "même marque, le même produit et le même format entre les magasins."
            if lang == "fr"
            else "I have no price difference to show: I only compare the same "
            "brand, product and size between stores."
        )

    alternatives = [
        item for item in flyer.alternatives if wanted(item.request_index)
    ]
    others = [
        match
        for match in flyer.matches
        if wanted(match.request_index) and not match.main
    ]
    lines = ["- " + _alternative_line(item, lang) for item in alternatives]
    lines += [
        f"- {item_name(match.offer)}, {match.offer.store_name} : "
        f"{price_of(match.offer, lang)}"
        if lang == "fr"
        else f"- {item_name(match.offer)} at {match.offer.store_name}: "
        f"{price_of(match.offer, lang)}"
        for match in others
    ]

    if lines:
        opening = (
            "Voici les autres options. Je n'ai rien remplacé :"
            if lang == "fr"
            else "Here are the other options. I have not replaced anything:"
        )
        return "\n".join([opening, *lines])

    return (
        "Je n'ai trouvé aucune option offrant un meilleur prix au kg, au litre "
        "ou à l'unité."
        if lang == "fr"
        else "I found no option with a better price per kg, litre or unit."
    )


def _why(match: Match, flyer: PersonalFlyer, lang: Language) -> str:

    fr = lang == "fr"
    card = match.offer
    request = quoted(match.request.name, lang)

    texts = {
        ReasonCode.ALL_WORDS: (
            f"son nom correspond à {request}"
            if fr
            else f"its name matches {request}"
        ),
        ReasonCode.SYNONYM: (
            f"c'est un synonyme de {request}" if fr else f"it is a synonym of {request}"
        ),
        ReasonCode.CATEGORY: (
            f"il fait partie de la catégorie {request}"
            if fr
            else f"it belongs to the category {request}"
        ),
        ReasonCode.CLOSE_SPELLING: (
            f"son nom ressemble à {request}"
            if fr
            else f"its name is spelled like {request}"
        ),
        ReasonCode.IN_PLAN: (
            "il fait partie de la combinaison retenue pour votre panier"
            if fr
            else "it is part of the combination selected for your basket"
        ),
        ReasonCode.BELOW_AMOUNT: (
            "attention, le format n'atteint pas la quantité demandée"
            if fr
            else "note that its size is below the amount you asked for"
        ),
    }

    reasons = []
    for reason in match.reasons:
        if reason.code is ReasonCode.LOWEST_PRICE:
            reasons.append(
                f"c'est le prix le plus bas parmi {reason.count} magasins"
                if fr
                else f"it is the lowest price among {reason.count} stores"
            )
        else:
            reasons.append(texts[reason.code])

    # Said after the match, because it is what confirms it.
    reasons.insert(
        1,
        "le filtre sémantique a validé qu'il s'agit du bon produit"
        if fr
        else "the relevance check confirmed it is the right kind of product",
    )

    text = (
        f"{item_name(card)}, {card.store_name}, {price_of(card, lang)} : "
        if fr
        else f"{item_name(card)} at {card.store_name}, {price_of(card, lang)}: "
    ) + "; ".join(reasons) + "."

    for item in flyer.comparisons:
        if (
            match.main
            and item.against_in_plan
            and not item.price_matched
            and item.offers[item.against].offer_id == card.offer_id
            and flyer.strategy is not None
        ):
            cheaper = item.offers[0].store_name
            saving = _saving(item, lang)
            limit = flyer.strategy.max_stores
            text += (
                f" Il coûte {saving} de moins chez {cheaper}, mais ce choix ne "
                f"donne pas le meilleur total avec votre limite de "
                f"{count(limit, 'magasin')}."
                if fr
                else f" It costs {saving} less at {cheaper}, but that does not "
                f"give the best total within your limit of {count(limit, 'store')}."
            )

    return text


def _why_alternative(item: Alternative, lang: Language) -> str:

    fr = lang == "fr"
    text = _alternative_line(item, lang) + "."

    if item.kind is AlternativeKind.NEAR_MISS:
        return text

    if item.unmet:
        names = {
            "brand": ("la marque demandée", "the brand you asked for"),
            "size": ("le format demandé", "the size you asked for"),
            "amount": ("la quantité demandée", "the amount you asked for"),
        }
        unmet = [names[code][0 if fr else 1] for code in item.unmet]
        return text + (
            f" Il ne respecte pas : {', '.join(unmet)}."
            if fr
            else f" It does not respect {', '.join(unmet)}."
        )

    return text + (
        " Il respecte tout ce que vous avez demandé."
        if fr
        else " It respects everything you asked for."
    )


def _alternative_line(item: Alternative, lang: Language) -> str:

    fr = lang == "fr"
    card = item.offer
    line = (
        f"{item_name(card)}, {card.store_name} : {price_of(card, lang)}"
        if fr
        else f"{item_name(card)} at {card.store_name}: {price_of(card, lang)}"
    )

    if item.kind is AlternativeKind.NEAR_MISS:
        return line + (
            f", proche de {quoted(item.request.name, lang)} mais écarté par le "
            f"filtre sémantique"
            if fr
            else f", close to {quoted(item.request.name, lang)} but judged a "
            f"different product"
        )

    if item.instead_of and item.instead_of.unit_price and card.unit_price:
        new, old = card.unit_price, item.instead_of.unit_price
        return line + (
            f", soit {money(new.cents, lang)}/{new.unit} au lieu de "
            f"{money(old.cents, lang)}/{old.unit} pour {item_name(item.instead_of)}"
            if fr
            else f", which is {money(new.cents, lang)}/{new.unit} instead of "
            f"{money(old.cents, lang)}/{old.unit} for {item_name(item.instead_of)}"
        )

    return line


def _saving(item: Comparison, lang: Language) -> str:

    text = money(item.saving_cents, lang)

    if item.basis is Basis.PER_UNIT:
        text += f"/{item.unit}"
    elif item.basis is Basis.REQUESTED_WEIGHT:
        text = ("environ " if lang == "fr" else "about ") + text

    return text


def _compare(item: Comparison, lang: Language) -> str:

    fr = lang == "fr"
    suffix = f"/{item.unit}" if item.basis is Basis.PER_UNIT else ""
    colon = " : " if fr else ": "

    lines = [item_name(item.offers[0]) + colon.rstrip()]
    lines += [
        f"- {card.store_name}{colon}{money(cents, lang)}{suffix}"
        for card, cents in zip(item.offers, item.prices_cents)
    ]
    best, other = item.offers[0], item.offers[item.against]
    lines.append(
        f"Vous économisez {_saving(item, lang)} chez {best.store_name} plutôt "
        f"que chez {other.store_name}."
        if fr
        else f"You save {_saving(item, lang)} at {best.store_name} compared "
        f"with {other.store_name}."
    )

    return "\n".join(lines)


def _stores(flyer: PersonalFlyer, lang: Language) -> str:

    fr = lang == "fr"
    plan = flyer.strategy

    if plan is None:
        return (
            "Je n'ai pas encore de panier calculé. Dites-moi ce que vous cherchez, "
            "avec un poids pour les produits vendus au poids."
            if fr
            else "I have no calculated basket yet. Tell me what you need, with a "
            "weight for products sold by weight."
        )

    about = ("environ " if fr else "about ") if plan.estimated else ""
    lines = [
        f"Je recommande {count(len(plan.stores), 'magasin')}, pour un total de "
        f"{about}{money(plan.total_cents, lang)} :"
        if fr
        else f"I recommend {count(len(plan.stores), 'store')}, for a total of "
        f"{about}{money(plan.total_cents, lang)}:"
    ]
    for store in plan.stores:
        names = ", ".join(line.offer.name for line in store.lines)
        colon = " : " if fr else ": "
        lines.append(
            f"- {store.store_name}{colon}{names} "
            f"({money(store.subtotal_cents, lang)})"
        )

    if plan.left_out:
        names = ", ".join(quoted(name, lang) for name in plan.left_out)
        lines.append(f"Pas encore inclus : {names}." if fr else f"Not included yet: {names}.")

    single = plan.single_stores[0] if plan.single_stores else None

    if single and single.total_cents is not None:
        if len(plan.stores) > 1:
            extra = money(single.total_cents - plan.total_cents, lang)
            lines.append(
                f"Tout acheter chez {single.store_name} coûterait "
                f"{money(single.total_cents, lang)}, soit {extra} de plus. Les "
                f"formats et les marques peuvent différer."
                if fr
                else f"Buying everything at {single.store_name} would cost "
                f"{money(single.total_cents, lang)}, {extra} more. Sizes and "
                f"brands may differ."
            )
    elif single:
        lines.append(
            "Aucun magasin n'offre à lui seul tous ces produits."
            if fr
            else "No single store has all of these products."
        )

    return "\n".join(lines)


# ============================================================
# THE AGENT'S OWN ANSWER, IN ENGLISH
# ============================================================

# The agent writes its fixed sentences in French only.
QUESTIONS = {
    "Pouvez-vous préciser votre demande ?": "Could you clarify your request?",
    "De quel produit de votre panier parlez-vous ?": (
        "Which product in your request do you mean?"
    ),
    "Quel est votre budget maximal, en dollars ?": (
        "What is your maximum budget, in dollars?"
    ),
    "Quels produits voulez-vous acheter ?": "Which products would you like to buy?",
    "C'est compris.": "Understood.",
    "Je ne peux pas traiter cette demande pour le moment.": (
        "I cannot handle this request at the moment."
    ),
    "Je ne donne un prix qu'après avoir calculé un panier. "
    "Quels produits voulez-vous acheter ?": (
        "I only give a price once a basket is calculated. "
        "Which products would you like to buy?"
    ),
    "Votre panier est vide.": "Your request is empty.",
    guardrails.NO_CLAIM: (
        "I only compare stores by calculating a basket, and I know neither "
        "discounts nor stock. Which products would you like to buy?"
    ),
    guardrails.BAD_PRODUCT: (
        "I could not read one of the products. Could you name it in a few "
        "words, without a price?"
    ),
    guardrails.TOO_MANY_PRODUCTS: (
        f"A basket holds at most {guardrails.MAX_PRODUCTS} products. "
        f"Which ones do you want to keep?"
    ),
}

NOTES = [
    (re.escape(guardrails.HIDDEN_NOTE), "Part of your request is not supported."),
    (r"Non pris en charge : (.+)\.", r"Not supported yet: \1."),
    (r"« (.+) » est déjà dans votre panier\.", r"“\1” is already in your request."),
    (r"« (.+) » était déjà dans votre panier : .*", r"“\1” has been updated."),
    (r"Préférence enregistrée : (.+)\.", r"Preference saved: \1."),
    (r"Préférence appliquée pour « (.+) » : (.+)\.",
     r"Saved preference applied to “\1”: \2."),
    (r"Préférence appliquée : (\d+) magasins? au maximum\.",
     r"Saved preference applied: \1 store(s) at most."),
    (r"« (.+) » est aussi vendu au poids\..*",
     r"“\1” is also sold by weight. Give me a weight to compare."),
    (r"« (.+) » : le format choisi \((.+)\) n'atteint pas la quantité souhaitée "
     r"\((.+?)\)\..*",
     r"“\1”: the selected size (\2) is below the amount you want (\3)."),
    (r"« (.+) » : je n'ai pas compris la quantité « (.+) ».*",
     r"“\1”: I did not understand the amount “\2”, so I ignored it."),
    (r"« (.+) » : demandez à (.+) d'égaler le prix de (.+), "
     r"(~ )?(\d+),(\d\d) \$ au lieu de (~ )?(\d+),(\d\d) \$\.",
     r"“\1”: ask \2 to match the \3 price, \4$\5.\6 instead of \7$\8.\9."),
    (r"Sans égalisation des prix, le panier le moins cher coûterait "
     r"(~ )?(\d+),(\d\d) \$, dans 1 magasin\.",
     r"Without price matching, the cheapest basket would cost \1$\2.\3, "
     r"at 1 store."),
    (r"Sans égalisation des prix, le panier le moins cher coûterait "
     r"(~ )?(\d+),(\d\d) \$, dans (\d) magasins\.",
     r"Without price matching, the cheapest basket would cost \1$\2.\3, "
     r"at \4 stores."),
    (r"Sans égalisation des prix, aucun panier.*",
     "Without price matching, no basket fits within your limits."),
    (r"Égalisation des prix : aucun produit.*",
     "Price matching: nothing to match, it would lower neither the total nor "
     "the number of stores."),
    (r"Ce calcul n'inclut pas encore : (.+)\.", r"Not included yet: \1."),
]


def translate_note(note: str, lang: Language) -> str:

    if lang == "en":
        for pattern, english in NOTES:
            match = re.fullmatch(pattern, note, re.DOTALL)
            if match:
                return match.expand(english)

    return note


def describe_turn(
    response: AgentResponse,
    flyer: PersonalFlyer,
    help_: InfeasibilityHelp | None,
    lang: Language,
) -> str:
    """The agent's answer. In French, exactly what it wrote."""

    if lang == "fr":
        return response.text

    status = response.status

    if status is TurnStatus.BASKET_READY and flyer.strategy:
        plan = flyer.strategy
        opening = (
            "Here is the cheapest combination"
            if plan.proven_cheapest
            else "Here is a valid combination, not proven to be the cheapest"
        )
        products = sum(len(store.lines) for store in plan.stores)
        about = "about " if plan.estimated else ""
        stores = ", ".join(store.store_name for store in plan.stores)
        text = (
            f"{opening}: {count(products, 'product')} for "
            f"{about}{money(plan.total_cents, lang)}, at "
            f"{count(len(plan.stores), 'store')} ({stores})."
        )
        if plan.budget_cents is not None:
            left = plan.budget_cents - plan.total_cents
            text += f" That leaves {about}{money(left, lang)} of your budget."
        return text

    if status in (TurnStatus.MISSING_PRODUCTS, TurnStatus.NEEDS_WEIGHT):
        return _describe_unpriced(flyer)

    if status is TurnStatus.INFEASIBLE:
        return _describe_infeasible(response, help_)

    if status is TurnStatus.ERROR:
        return (
            "A technical problem stopped this search. It does not mean your "
            "products are unavailable. Nothing was lost: you can try again."
        )

    return QUESTIONS.get(response.text, response.text)


def _describe_unpriced(flyer: PersonalFlyer) -> str:

    lines = []

    for item in flyer.unavailable:
        name = quoted(item.request.name, "en")
        if item.status in ("brand_not_found", "brand_confirmation_required"):
            line = f"The brand {quoted(item.request.brand, 'en')} requested for {name} is not in my catalogues."
            if item.suggested_brands:
                line += f" Did you mean {', '.join(item.suggested_brands)}?"
        elif item.status == "product_not_found":
            line = f"{name} is not in my catalogues."
        elif item.status == "constraint_mismatch":
            wanted = " and ".join(
                value for value in (item.request.brand, item.request.size) if value
            )
            line = f"I found {name}, but not with {wanted or 'your requirements'}."
        else:
            line = f"I found no validated offer for {name}."
        lines.append(line)

    if flyer.unavailable:
        lines.append(
            "Would you like to change this, accept an alternative, or remove it?"
        )

    by_weight = [
        quoted(match.request.name, "en")
        for match in flyer.matches
        if match.main and match.offer.pay_cents is None
    ]
    if by_weight:
        verb = "is" if len(by_weight) == 1 else "are"
        lines.append(
            f"{', '.join(by_weight)} {verb} sold by weight. How much would you "
            f"like, for example 1 kg, so I can estimate the total?"
        )

    return "\n".join(lines) or "I could not price every product yet."


def _describe_infeasible(
    response: AgentResponse,
    help_: InfeasibilityHelp | None,
) -> str:

    basket = response.basket
    limit = count(basket.max_stores, "store")

    if help_ and help_.not_sold_there:
        stores = " and ".join(STORE_NAMES[store] for store in help_.closest_stores)
        names = ", ".join(quoted(name, "en") for name in help_.not_sold_there)
        who = (
            "No single store sells"
            if basket.max_stores == 1
            else f"No combination of {limit} sells"
        )
        lines = [
            f"{who} everything in your basket.",
            f"The closest is {stores}, but {names} would be missing.",
        ]
    elif basket.budget_cents is None:
        lines = [f"No combination covers every product within {limit}."]
    else:
        lines = [
            f"Your budget of {money(basket.budget_cents, 'en')} cannot cover "
            f"every product within {limit}."
        ]
        if help_ and help_.minimum_cost_cents is not None:
            lines.append(
                f"With the same store limit, the cheapest basket costs "
                f"{money(help_.minimum_cost_cents, 'en')}."
            )

    if help_ and help_.stores_needed is not None:
        lines.append(
            f"It becomes possible with up to {count(help_.stores_needed, 'store')}."
        )

    lines.append(
        "Would you like to visit more stores, or remove what is missing?"
        if help_ and help_.not_sold_there
        else "Would you like to change the budget, the store limit or the products?"
    )

    return "\n".join(lines)
