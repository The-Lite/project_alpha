"""
Automatic checks on one turn. Plain code, no model call.

They prove that the basket is consistent with what the agent understood.
They do not prove that it understood the user.
"""

from dataclasses import dataclass

from src.alpha.agents.guardrails import find_price
from src.alpha.agents.responses import format_price
from src.alpha.agents.state import AgentResponse, AgentState, TurnStatus
from src.alpha.schemas.schema_basket import BasketResult
from src.alpha.schemas.schema_intent import ConversationBasket
from src.alpha.tools.price_match import MATCHING_STORE, identity
from src.alpha.tools.pricing import price_for_request


@dataclass(frozen=True)
class Check:
    name: str
    passed: bool
    reason: str


def check_turn(response: AgentResponse, state: AgentState) -> list[Check]:
    """Every check that applies to this turn. The others are left out."""

    checks = [
        Check(
            "turn_succeeded",
            response.status is not TurnStatus.ERROR,
            response.error or f"Status: {response.status.value}",
        )
    ]

    intent = state.get("intent")

    if intent is not None and intent.reply and response.text == intent.reply:
        price = find_price(response.text)
        checks.append(
            Check(
                "no_price_from_llm",
                price is None,
                f"Found « {price} »" if price else "No price in the reply",
            )
        )

    # The result this reply shows. An older one says nothing about this turn.
    if response.status is TurnStatus.BASKET_READY:
        result = response.basket_result
    elif response.status in (TurnStatus.MISSING_PRODUCTS, TurnStatus.NEEDS_WEIGHT):
        result = response.partial_result
    else:
        result = None

    if result is not None:
        checks += [
            _total_is_correct(result),
            _within_limits(result, response.basket),
            _offers_were_validated(result, state),
        ]
        if any(line.matched_offer for line in result.selected_offers):
            checks.append(_price_matches_are_valid(result, response.basket))

    if response.status is TurnStatus.BASKET_READY and result is not None:
        checks.append(_every_product_bought(result, response.basket))

    return checks


def _total_is_correct(result: BasketResult) -> Check:
    """Add the prices again from the catalogue, not from the solver's lines."""

    prices = [
        price_for_request((line.matched_offer or line.offer).product, line.request)
        for line in result.selected_offers
    ]
    expected = (
        None if None in prices else sum(price.cents for price in prices)
    )

    return Check(
        "total_is_correct",
        result.total_cents == expected,
        f"Total {result.total_cents} cents, offers add up to {expected}",
    )


def _within_limits(result: BasketResult, basket: ConversationBasket) -> Check:

    stores = {line.store for line in result.selected_offers}
    budget = basket.budget_cents
    passed = len(stores) <= basket.max_stores and (
        budget is None or result.total_cents <= budget
    )
    limit = "no budget" if budget is None else f"budget {format_price(budget)}"

    return Check(
        "within_limits",
        passed,
        f"{format_price(result.total_cents)} for {limit}, "
        f"{len(stores)} of {basket.max_stores} store(s)",
    )


def _offers_were_validated(result: BasketResult, state: AgentState) -> Check:

    accepted = {
        (item.request.model_dump_json(), offer.offer_id)
        for item in state.get("search_results") or []
        if item.succeeded
        for offer in item.offers
    }
    # A matched price must come from a validated offer too.
    unknown = [
        offer.offer_id
        for line in result.selected_offers
        for offer in (line.offer, line.matched_offer)
        if offer is not None
        and (line.request.model_dump_json(), offer.offer_id) not in accepted
    ]

    return Check(
        "offers_were_validated",
        not unknown,
        f"Not validated: {', '.join(unknown)}"
        if unknown
        else "Every offer passed the semantic filter",
    )


def _price_matches_are_valid(
    result: BasketResult, basket: ConversationBasket
) -> Check:
    """Asked for by the user, at the right store, for the same item."""

    wrong = [
        line.offer.offer_id
        for line in result.selected_offers
        if line.matched_offer is not None
        and (
            not basket.price_match_enabled
            or line.store is not MATCHING_STORE
            or line.matched_offer.store is line.store
            or identity(line.matched_offer.product) != identity(line.offer.product)
        )
    ]

    return Check(
        "price_matches_are_valid",
        not wrong,
        f"Not allowed: {', '.join(wrong)}"
        if wrong
        else "Same brand, name and size, as the user asked",
    )


def _every_product_bought(result: BasketResult, basket: ConversationBasket) -> Check:

    bought = [line.request for line in result.selected_offers]

    return Check(
        "every_product_bought",
        bought == basket.products,
        f"{len(bought)} offer(s) for {len(basket.products)} product(s)",
    )
