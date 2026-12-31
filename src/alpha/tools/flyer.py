"""
Build the personalized flyer from what the agent already found.

No LLM decides anything here, and no price is written by hand: every number
comes from the catalogues, `pricing.py` or CP-SAT.

Only the same brand, product and size are compared between stores (section B).
Anything that differs is an alternative (section C), judged on its price per
kg, L or unit, and always labelled with what is different.
"""

from collections.abc import Callable

from src.alpha.agents.responses import STORE_NAMES
from src.alpha.agents.state import AgentState
from src.alpha.schemas.schema_basket import (
    BasketResult,
    OptimizationStatus,
    SelectedOffer,
)
from src.alpha.schemas.schema_flyer import (
    Alternative,
    AlternativeKind,
    Basis,
    Comparison,
    Match,
    OfferCard,
    PersonalFlyer,
    PlanLine,
    Reason,
    ReasonCode,
    SingleStore,
    StorePlan,
    Strategy,
    Unavailable,
    UnitPrice,
)
from src.alpha.schemas.schema_product import RawProduct
from src.alpha.schemas.schema_request import BasketRequest, ProductRequest
from src.alpha.schemas.schema_retrieval import MatchSource, RetrievedOffer
from src.alpha.schemas.schema_store import Store
from src.alpha.tools.flyer_reference import (
    UNBRANDED,
    FlyerIndex,
    product_key,
    size_key,
)
from src.alpha.tools.optimizer import optimize_with_amounts
from src.alpha.tools.pipeline import PipelineResult, RetrievalPipeline
from src.alpha.tools.price_match import identity
from src.alpha.tools.pricing import (
    comparable_price,
    covers_amount,
    is_sold_by_weight,
    parse_measure,
    price_for_request,
    price_to_cents,
)

MAX_OTHER_MATCHES = 2
MAX_COMPARISONS = 2
MAX_ALTERNATIVES = 2

# Strongest first: an offer can be found for several reasons.
SOURCE_REASONS = {
    MatchSource.EXACT_TOKEN: ReasonCode.ALL_WORDS,
    MatchSource.SYNONYM: ReasonCode.SYNONYM,
    MatchSource.HYPERNYM: ReasonCode.CATEGORY,
    MatchSource.FUZZY: ReasonCode.CLOSE_SPELLING,
}


# ============================================================
# IDENTITY AND PRICES
# ============================================================

def unit_cents(offer: RetrievedOffer) -> int | None:
    comparable = comparable_price(offer.product)
    return comparable[0] if comparable else None


def unit_label(offer: RetrievedOffer) -> str | None:
    comparable = comparable_price(offer.product)
    return comparable[1] if comparable else None


def compared_prices(
    offers: list[RetrievedOffer],
    request: ProductRequest,
) -> tuple[Basis, str | None, list[int]]:
    """
    Express offers of the same item in one common price.

    A package costs its price. A loose product costs the requested weight if
    there is one, or else its price per lb or kg.
    """

    if not is_sold_by_weight(offers[0].product):
        prices = [price_to_cents(offer.product.price) for offer in offers]
        return Basis.PACKAGE, None, prices

    paid = [price_for_request(offer.product, request) for offer in offers]

    if all(price is not None for price in paid):
        return Basis.REQUESTED_WEIGHT, None, [price.cents for price in paid]

    units = {parse_measure(offer.product.unit) for offer in offers}

    if len(units) == 1:
        prices = [price_to_cents(offer.product.price) for offer in offers]
        return Basis.PER_UNIT, offers[0].product.unit, prices

    return (
        Basis.PER_UNIT,
        unit_label(offers[0]),
        [unit_cents(offer) for offer in offers],
    )


def same_items(
    offer: RetrievedOffer,
    offers: list[RetrievedOffer],
    request: ProductRequest,
) -> list[RetrievedOffer]:
    """This item in every store, cheapest first, one offer per store."""

    same = [
        other
        for other in offers
        if identity(other.product) == identity(offer.product)
    ]
    _, _, prices = compared_prices(same, request)
    ranked = sorted(zip(prices, same), key=lambda pair: (pair[0], pair[1].store.value))

    by_store: dict[Store, RetrievedOffer] = {}
    for _, other in ranked:
        by_store.setdefault(other.store, other)

    return list(by_store.values())


def offer_card(
    index: FlyerIndex,
    store: Store,
    product: RawProduct,
    offer_id: str,
    request: ProductRequest | None = None,
) -> OfferCard:
    """Everything the page shows about one offer, except its flyer page."""

    comparable = comparable_price(product)
    pay = price_for_request(product, request or ProductRequest(name="-"))

    return OfferCard(
        offer_id=offer_id,
        store=store,
        store_name=STORE_NAMES[store],
        name=product.name,
        brand=None if product.brand == UNBRANDED else product.brand,
        unit=product.unit,
        price_cents=price_to_cents(product.price),
        sold_by_weight=is_sold_by_weight(product),
        unit_price=UnitPrice(cents=comparable[0], unit=comparable[1])
        if comparable
        else None,
        pay_cents=pay.cents if pay else None,
        pay_estimated=pay.estimated if pay else False,
        art_url=index.art_url(product),
    )


# ============================================================
# BUILDER
# ============================================================

class FlyerBuilder:

    def __init__(self, pipeline: RetrievalPipeline, index: FlyerIndex) -> None:
        self.pipeline = pipeline
        self.index = index

    def build(
        self,
        state: AgentState,
        relaxed: dict[str, PipelineResult],
        on_step: Callable[[str], None] = lambda step: None,
    ) -> PersonalFlyer:
        """
        `relaxed` remembers the searches made without a brand or size, so that
        the same one is not paid for on every turn. It is updated in place.
        `on_step` receives the name of each step when it starts.
        """

        results = state.get("search_results") or []
        basket = state.get("basket")
        plan = state.get("basket_result") or state.get("partial_result")

        if not results or basket is None:
            return PersonalFlyer()

        # ---- The same item across stores -----------------------------

        on_step("match_stores")

        chosen = self._chosen_offers(results, plan)
        main = [
            self._main_offer(result, line)
            for result, line in zip(results, chosen)
        ]

        # ---- Prices --------------------------------------------------

        on_step("compare_prices")

        comparisons = [
            comparison
            for index, result in enumerate(results)
            if main[index] is not None
            for comparison in self._comparisons(
                index, result, main[index], chosen[index]
            )
        ]

        # ---- Alternatives --------------------------------------------

        on_step("find_alternatives")

        alternatives: list[Alternative] = []
        for index, result in enumerate(results):
            if main[index] is None:
                alternatives += self._substitutes(index, result, relaxed)
            else:
                alternatives += self._better_value(index, result, main[index])

        suggested = {
            (item.request_index, item.offer.offer_id) for item in alternatives
        }
        matches = [
            match
            for index, result in enumerate(results)
            if main[index] is not None
            for match in self._matches(
                index, result, main[index], chosen[index], suggested
            )
        ]

        # ---- Strategy ------------------------------------------------

        strategy = None
        if plan is not None:
            on_step("plan_stores")
            strategy = self._strategy(basket, results, chosen, plan)

        flyer = PersonalFlyer(
            matches=matches,
            comparisons=comparisons,
            alternatives=alternatives,
            unavailable=[
                Unavailable(
                    request=result.request,
                    request_index=index,
                    status=result.status.value,
                    suggested_brands=result.suggested_brands,
                )
                for index, result in enumerate(results)
                if main[index] is None
            ],
            strategy=strategy,
        )

        # ---- Original flyers -----------------------------------------

        on_step("flyer_references")
        self._add_references(flyer)

        return flyer

    # --------------------------------------------------------
    # Cards
    # --------------------------------------------------------

    def _card(self, offer: RetrievedOffer, request: ProductRequest) -> OfferCard:
        return offer_card(
            self.index, offer.store, offer.product, offer.offer_id, request
        )

    def _planned_card(self, line: SelectedOffer) -> OfferCard:
        """The card of a chosen offer, with the price really paid."""

        card = self._card(line.offer, line.request)

        if line.matched_offer is not None:
            card.pay_cents = line.price_cents
            card.pay_estimated = line.estimated
            card.matched_store_name = STORE_NAMES[line.matched_offer.store]

        return card

    def _add_references(self, flyer: PersonalFlyer) -> None:

        cards = [match.offer for match in flyer.matches]
        cards += [card for item in flyer.comparisons for card in item.offers]
        cards += [item.offer for item in flyer.alternatives]
        cards += [item.instead_of for item in flyer.alternatives if item.instead_of]
        if flyer.strategy:
            cards += [
                line.offer for store in flyer.strategy.stores for line in store.lines
            ]

        for card in cards:
            product = RawProduct(
                name=card.name,
                brand=card.brand or UNBRANDED,
                price=f"{card.price_cents / 100:.2f}",
                unit=card.unit,
            )
            card.reference = self.index.locate(card.store, product)

    # --------------------------------------------------------
    # Section A
    # --------------------------------------------------------

    @staticmethod
    def _chosen_offers(
        results: list[PipelineResult],
        plan: BasketResult | None,
    ) -> list[SelectedOffer | None]:
        """
        The plan's line for each request.

        A partial plan only holds the requests that have a price, in order,
        so its line numbers cannot be used directly.
        """

        lines = list(plan.selected_offers) if plan else []
        chosen: list[SelectedOffer | None] = []

        for result in results:
            matches_line = (
                lines
                and lines[0].request == result.request
                and lines[0].offer in result.offers
            )
            chosen.append(lines.pop(0) if matches_line else None)

        return chosen

    @staticmethod
    def _main_offer(
        result: PipelineResult,
        line: SelectedOffer | None,
    ) -> RetrievedOffer | None:
        """The plan's choice. Without a plan, the best match at the best price."""

        if line is not None:
            return line.offer

        if not result.offers:
            return None

        def rank(offer: RetrievedOffer):
            cents = unit_cents(offer)
            return (
                -offer.score,
                not covers_amount(offer.product, result.request),
                cents is None,
                cents or 0,
                offer.offer_id,
            )

        return min(result.offers, key=rank)

    def _matches(
        self,
        index: int,
        result: PipelineResult,
        main: RetrievedOffer,
        line: SelectedOffer | None,
        suggested: set[tuple[int, str]],
    ) -> list[Match]:

        def match(offer: RetrievedOffer, is_main: bool) -> Match:
            return Match(
                request=result.request,
                request_index=index,
                offer=self._planned_card(line)
                if is_main and line is not None
                else self._card(offer, result.request),
                main=is_main,
                reasons=self._reasons(offer, result, is_main and line is not None),
            )

        # One card per item, at its cheapest store. The same score as the
        # best one: a weaker match is not a "best match".
        best_score = max(offer.score for offer in result.offers)
        seen = {identity(main.product)}
        others = []

        for offer in result.offers:
            item = identity(offer.product)
            if item in seen or offer.score < best_score:
                continue
            seen.add(item)
            cheapest = same_items(offer, result.offers, result.request)[0]
            if (index, cheapest.offer_id) not in suggested:
                others.append(cheapest)

        return [match(main, True)] + [
            match(offer, False) for offer in others[:MAX_OTHER_MATCHES]
        ]

    @staticmethod
    def _reasons(
        offer: RetrievedOffer,
        result: PipelineResult,
        in_plan: bool,
    ) -> list[Reason]:

        reasons = [
            Reason(code=code)
            for source, code in SOURCE_REASONS.items()
            if source in offer.sources
        ][:1]

        if in_plan:
            reasons.append(Reason(code=ReasonCode.IN_PLAN))

        same = same_items(offer, result.offers, result.request)

        if len(same) > 1 and same[0].offer_id == offer.offer_id:
            reasons.append(Reason(code=ReasonCode.LOWEST_PRICE, count=len(same)))

        if not covers_amount(offer.product, result.request):
            reasons.append(Reason(code=ReasonCode.BELOW_AMOUNT))

        return reasons

    # --------------------------------------------------------
    # Section B
    # --------------------------------------------------------

    def _comparisons(
        self,
        index: int,
        result: PipelineResult,
        main: RetrievedOffer,
        line: SelectedOffer | None,
    ) -> list[Comparison]:

        request = result.request
        best_score = max(offer.score for offer in result.offers)
        comparisons = []
        seen = set()

        # The first choice comes first, then the other equally good matches.
        for offer in [main, *result.offers]:

            item = identity(offer.product)
            if item in seen or (offer is not main and offer.score < best_score):
                continue
            seen.add(item)

            same = same_items(offer, result.offers, request)
            if len(same) < 2:
                continue

            basis, unit, prices = compared_prices(same, request)

            # Compare with the plan's store when it is not the cheapest one.
            # Otherwise with the next cheapest: comparing with the dearest
            # store would inflate the saving.
            against = 1
            in_plan = False
            if line is not None:
                for position, other in enumerate(same):
                    if (
                        other.offer_id == line.offer.offer_id
                        and prices[position] > prices[0]
                    ):
                        against, in_plan = position, True

            saving = prices[against] - prices[0]
            if saving <= 0:
                continue

            comparisons.append(
                Comparison(
                    request_index=index,
                    request_name=request.name,
                    basis=basis,
                    unit=unit,
                    offers=[self._card(other, request) for other in same],
                    prices_cents=prices,
                    against=against,
                    against_in_plan=in_plan,
                    price_matched=in_plan and line.matched_offer is not None,
                    saving_cents=saving,
                    saving_percent=round(100 * saving / prices[against]),
                )
            )

        return comparisons[:MAX_COMPARISONS]

    # --------------------------------------------------------
    # Section C
    # --------------------------------------------------------

    def _alternative(
        self,
        index: int,
        request: ProductRequest,
        kind: AlternativeKind,
        offer: RetrievedOffer,
        instead_of: RetrievedOffer | None,
    ) -> Alternative:

        brand, name, size = identity(offer.product)
        unmet = []

        if kind is AlternativeKind.NEAR_MISS:
            unmet.append("product")
        if request.brand and product_key(request.brand, "")[0] != brand:
            unmet.append("brand")
        if request.size and size_key(request.size) != size:
            unmet.append("size")
        if not covers_amount(offer.product, request):
            unmet.append("amount")

        if instead_of is not None:
            old_brand, old_name, old_size = identity(instead_of.product)
            different = (brand != old_brand, size != old_size, name != old_name)
        else:
            different = (
                "brand" in unmet,
                "size" in unmet,
                "product" in unmet,
            )

        return Alternative(
            request=request,
            request_index=index,
            kind=kind,
            offer=self._card(offer, request),
            instead_of=self._card(instead_of, request) if instead_of else None,
            different_brand=different[0],
            different_size=different[1],
            different_product=different[2],
            unmet=unmet,
        )

    def _better_value(
        self,
        index: int,
        result: PipelineResult,
        main: RetrievedOffer,
    ) -> list[Alternative]:
        """Another validated item with a lower price per kg, L or unit."""

        reference = unit_cents(main)

        if reference is None:
            return []

        better = [
            offer
            for offer in result.offers
            if identity(offer.product) != identity(main.product)
            and unit_label(offer) == unit_label(main)
            and unit_cents(offer) < reference
        ]

        return [
            self._alternative(
                index, result.request, AlternativeKind.BETTER_VALUE, offer, main
            )
            for offer in self._cheapest_items(better)
        ]

    def _substitutes(
        self,
        index: int,
        result: PipelineResult,
        relaxed: dict[str, PipelineResult],
    ) -> list[Alternative]:
        """What to suggest when nothing satisfies the request."""

        request = result.request

        # An unanswered relevance check is not an absence of products.
        if result.semantic_failed:
            return []

        if request.brand or request.size:

            if request.name not in relaxed:
                relaxed[request.name] = self.pipeline.run(
                    ProductRequest(name=request.name, amount=request.amount)
                )
            other = relaxed[request.name]

            if other.semantic_failed:
                del relaxed[request.name]

            if other.offers:
                return [
                    self._alternative(
                        index,
                        request,
                        AlternativeKind.CONSTRAINT_RELAXED,
                        offer,
                        None,
                    )
                    for offer in self._cheapest_items(other.offers)
                ]

        best_score = max((offer.score for offer in result.rejected_offers), default=0)

        return [
            self._alternative(
                index, request, AlternativeKind.NEAR_MISS, offer, None
            )
            for offer in self._cheapest_items(
                [
                    offer
                    for offer in result.rejected_offers
                    if offer.score == best_score
                ]
            )
        ]

    @staticmethod
    def _cheapest_items(offers: list[RetrievedOffer]) -> list[RetrievedOffer]:
        """The best unit prices, each item once."""

        ranked = sorted(
            offers,
            key=lambda offer: (
                unit_cents(offer) is None,
                unit_cents(offer) or 0,
                offer.offer_id,
            ),
        )
        items: dict[tuple, RetrievedOffer] = {}
        for offer in ranked:
            items.setdefault(identity(offer.product), offer)

        return list(items.values())[:MAX_ALTERNATIVES]

    # --------------------------------------------------------
    # Section D
    # --------------------------------------------------------

    def _strategy(
        self,
        basket: BasketRequest,
        results: list[PipelineResult],
        chosen: list[SelectedOffer | None],
        plan: BasketResult,
    ) -> Strategy:

        planned = [
            (result, line)
            for result, line in zip(results, chosen)
            if line is not None
        ]

        stores = []
        for store in plan.selected_stores:
            lines = [line for _, line in planned if line.store is store]
            stores.append(
                StorePlan(
                    store=store,
                    store_name=STORE_NAMES[store],
                    lines=[
                        PlanLine(
                            request_name=line.request.name,
                            offer=self._planned_card(line),
                        )
                        for line in lines
                    ],
                    subtotal_cents=sum(line.price_cents for line in lines),
                )
            )

        # Like for like only: the same item, at the next cheapest store. A
        # line that is cheaper elsewhere counts against the saving.
        saving, compared = 0, 0
        for result, line in planned:
            elsewhere = [
                price_for_request(offer.product, line.request)
                for offer in same_items(line.offer, result.offers, line.request)
                if offer.store is not line.store
            ]
            if elsewhere:
                compared += 1
                saving += elsewhere[0].cents - line.price_cents

        return Strategy(
            stores=stores,
            total_cents=plan.total_cents,
            estimated=plan.is_estimated,
            proven_cheapest=plan.status is OptimizationStatus.OPTIMAL,
            max_stores=basket.max_stores,
            budget_cents=basket.budget_cents,
            left_out=[
                result.request.name
                for result, line in zip(results, chosen)
                if line is None
            ],
            saving_cents=max(saving, 0),
            saving_lines=compared,
            single_stores=self._single_stores(
                [result for result, _ in planned], basket.price_match_enabled
            ),
        )

    @staticmethod
    def _single_stores(
        results: list[PipelineResult],
        price_match: bool = False,
    ) -> list[SingleStore]:
        """Solve the same requests in each store alone, without the budget."""

        single_stores = []

        for store in Store:
            basket = BasketRequest(
                products=[result.request for result in results],
                max_stores=1,
                allowed_stores=[store],
                price_match_enabled=price_match,
            )
            answer = optimize_with_amounts(
                basket, [result.offers for result in results]
            )
            single_stores.append(
                SingleStore(
                    store=store,
                    store_name=STORE_NAMES[store],
                    total_cents=answer.total_cents,
                    missing=[
                        item.request.name for item in answer.missing_products
                    ],
                )
            )

        return sorted(
            single_stores,
            key=lambda item: (
                item.total_cents is None,
                len(item.missing),
                item.total_cents or 0,
            ),
        )
