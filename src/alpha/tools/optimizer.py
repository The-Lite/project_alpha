"""
Grocery basket optimization with OR-Tools CP-SAT.

Given the valid offers for each requested product, find the cheapest
combination that buys every product without exceeding the maximum number
of stores or the budget.

    x[p, o] = 1 if offer o is chosen for product p, otherwise 0
    y[s]    = 1 if store s is visited, otherwise 0

The full mathematical model is explained in docs/optimization.md and
built step by step in training/experiments/07_optimize_basket.ipynb.

This module is deterministic. It never calls an LLM and never reads a
catalogue file: every offer comes from the upstream pipeline.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ortools.sat.python import cp_model

from src.alpha.schemas.schema_basket import (
    BasketResult,
    MissingProduct,
    MissingReason,
    OptimizationStatus,
    SelectedOffer,
)
from src.alpha.schemas.schema_request import BasketRequest, ProductRequest
from src.alpha.schemas.schema_retrieval import RetrievedOffer
from src.alpha.schemas.schema_search import SearchStatus
from src.alpha.schemas.schema_store import Store
from src.alpha.tools.price_match import find_match
from src.alpha.tools.pricing import Price, covers_amount, price_for_request
from src.alpha.tools.search import ProductSearch

# Needed for type hints only: the optimizer does not depend on the LLM code.
if TYPE_CHECKING:
    from src.alpha.tools.pipeline import PipelineResult, RetrievalPipeline


DEFAULT_TIME_LIMIT_S = 10.0

# One worker and a fixed seed make repeated runs return the same basket,
# even when several baskets share the lowest price.
RANDOM_SEED = 42


# ============================================================
# 1. INPUT PREPARATION
# ============================================================

def is_eligible(
    offer: RetrievedOffer,
    request: ProductRequest,
    allowed_stores: list[Store] | None,
) -> bool:
    """
    Check the shopper's explicit store, brand and exact-size requirements.

    `request.amount` is not checked: it is a preference, not a requirement.

    Retrieval already applies these rules. They are checked again because
    an ineligible offer in the model could be selected for being cheap.
    """

    product = offer.product
    normalize = ProductSearch._normalize

    if allowed_stores is not None and offer.store not in allowed_stores:
        return False

    if request.brand is not None:
        if product.brand is None:
            return False
        if normalize(product.brand) != normalize(request.brand):
            return False

    if request.size is not None:
        if product.unit is None:
            return False
        if _normalize_size(product.unit) != _normalize_size(request.size):
            return False

    return True


def _normalize_size(size: str) -> str:
    """Same rule as ProductSearch: "1,5 KG" and "1.5kg" are equal."""

    return ProductSearch._normalize(size).replace(",", ".").replace(" ", "")


# ============================================================
# 2. OPTIMIZATION
# ============================================================

def _new_solver(time_limit_s: float) -> cp_model.CpSolver:

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit_s
    solver.parameters.num_workers = 1
    solver.parameters.random_seed = RANDOM_SEED

    return solver


def optimize_basket(
    basket: BasketRequest,
    candidates: list[list[RetrievedOffer]],
    time_limit_s: float = DEFAULT_TIME_LIMIT_S,
    fewest_stores: bool = False,
) -> BasketResult:
    """
    Choose the cheapest valid offer combination for a basket.

    `candidates[p]` holds the relevant offers for `basket.products[p]`.

    With `basket.price_match_enabled`, one store can sell an identical item
    at a competitor's price (see `price_match.py`). `fewest_stores` then
    chooses, among the baskets that share the lowest total, the one with the
    fewest stores to visit. Price matching turns it on.
    """

    fewest_stores = fewest_stores or basket.price_match_enabled

    # --------------------------------------------------------
    # Step 1: Validate and prepare the inputs.
    # --------------------------------------------------------

    input_error = None

    if len(candidates) != len(basket.products):
        input_error = (
            f"Expected {len(basket.products)} candidate lists, "
            f"received {len(candidates)}."
        )

    if input_error is not None:
        return BasketResult(
            status=OptimizationStatus.INVALID_INPUT,
            message=input_error,
        )

    eligible_offers: dict[int, list[RetrievedOffer]] = {}
    prices: dict[tuple[int, int], Price] = {}
    matched: dict[tuple[int, int], RetrievedOffer] = {}
    missing_products: list[MissingProduct] = []

    for p, request in enumerate(basket.products):

        eligible_offers[p] = []
        weight_needed = False

        for offer in candidates[p]:

            if not is_eligible(offer, request, basket.allowed_stores):
                continue

            # The solver needs the amount to pay, not a price per pound.
            price = price_for_request(offer.product, request)

            if price is None:
                weight_needed = True
                continue

            key = p, len(eligible_offers[p])

            if basket.price_match_enabled:
                match = find_match(offer, candidates[p], request)
                if match is not None:
                    matched[key], price = match

            prices[key] = price
            eligible_offers[p].append(offer)

        if eligible_offers[p]:
            continue

        if weight_needed:
            reason = MissingReason.WEIGHT_NEEDED
            message = "Sold by weight: a weight is needed to estimate the price."
        elif candidates[p]:
            reason = MissingReason.CONSTRAINTS_NOT_MET
            message = (
                "Offers exist, but none respects the requested brand, "
                "size and allowed stores."
            )
        else:
            reason = MissingReason.NO_CANDIDATES
            message = "No relevant offer was found for this product."

        missing_products.append(
            MissingProduct(
                product_index=p,
                request=request,
                reason=reason,
                message=message,
            )
        )

    # A basket missing one product is not a cheaper basket, it is a wrong
    # one. Stop and report every missing product.
    if missing_products:
        names = ", ".join(missing.request.name for missing in missing_products)
        return BasketResult(
            status=OptimizationStatus.MISSING_CANDIDATES,
            message=f"No usable offer for: {names}.",
            missing_products=missing_products,
        )

    # --------------------------------------------------------
    # Step 2: Create the CP-SAT model.
    # --------------------------------------------------------

    model = cp_model.CpModel()

    # --------------------------------------------------------
    # Step 3: Create the offer variables x[p, o].
    # --------------------------------------------------------

    x = {}
    price_cents = {}

    for p, offers in eligible_offers.items():
        for o in range(len(offers)):
            x[p, o] = model.new_bool_var(f"x_{p}_{o}")
            price_cents[p, o] = prices[p, o].cents

    # --------------------------------------------------------
    # Step 4: Create the store variables y[s].
    # --------------------------------------------------------

    # Group the offer variables by store: the constraints need them.
    offer_variables_by_store = {}

    for p, offers in eligible_offers.items():
        for o, offer in enumerate(offers):
            offer_variables_by_store.setdefault(offer.store, []).append(x[p, o])

    y = {}

    for store in offer_variables_by_store:
        y[store] = model.new_bool_var(f"y_{store.value}")

    # --------------------------------------------------------
    # Step 5: Choose exactly one offer per product.
    # --------------------------------------------------------

    # "At most one" would let the solver buy nothing for $0.
    for p, offers in eligible_offers.items():
        product_variables = [x[p, o] for o in range(len(offers))]
        model.add_exactly_one(product_variables)

    # --------------------------------------------------------
    # Step 6: Link the offers to their stores.
    # --------------------------------------------------------

    for store, offer_variables in offer_variables_by_store.items():

        # Choosing an offer (x = 1) forces its store to be visited (y = 1).
        for offer_variable in offer_variables:
            model.add(offer_variable <= y[store])

        # Without any chosen offer the sum is 0, which forces y = 0. The
        # price-only objective would otherwise tolerate useless visits.
        model.add(y[store] <= sum(offer_variables))

    # --------------------------------------------------------
    # Step 7: Limit the number of stores and the budget.
    # --------------------------------------------------------

    model.add(sum(y.values()) <= basket.max_stores)

    total_price = sum(price_cents[key] * x[key] for key in x)

    if basket.budget_cents is not None:
        model.add(total_price <= basket.budget_cents)

    # --------------------------------------------------------
    # Step 8: Minimize the total price.
    # --------------------------------------------------------

    model.minimize(total_price)

    # --------------------------------------------------------
    # Step 9: Solve.
    # --------------------------------------------------------

    solver = _new_solver(time_limit_s)
    solver_status = solver.solve(model)

    # The lowest total is now known. Keep it, and look for the basket with the
    # fewest stores; with as many stores, the one with the fewest matches to
    # ask for. An unproven total is left as it is.
    if fewest_stores and solver_status == cp_model.OPTIMAL:

        model.add(total_price == round(solver.objective_value))
        model.minimize(
            sum(y.values()) * (len(basket.products) + 1)
            + sum(x[key] for key in matched)
        )

        second = _new_solver(time_limit_s)

        if second.solve(model) in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            solver = second

    # --------------------------------------------------------
    # Step 10: Extract the result.
    # --------------------------------------------------------

    if solver_status == cp_model.INFEASIBLE:
        return BasketResult(
            status=OptimizationStatus.INFEASIBLE,
            message=(
                "No combination of offers respects the maximum number of "
                "stores and the budget."
            ),
        )

    if solver_status == cp_model.OPTIMAL:
        status = OptimizationStatus.OPTIMAL
        message = "This is the cheapest basket that respects every limit."

    elif solver_status == cp_model.FEASIBLE:
        status = OptimizationStatus.FEASIBLE
        message = "Valid basket found, but not proven to be the cheapest."

    else:
        return BasketResult(
            status=OptimizationStatus.SOLVER_FAILURE,
            message=(
                "The solver stopped without an answer "
                f"({solver.status_name(solver_status)})."
            ),
        )

    selected_offers: list[SelectedOffer] = []
    selected_stores: list[Store] = []
    total_cents = 0

    for p, offers in eligible_offers.items():
        for o, offer in enumerate(offers):
            if solver.value(x[p, o]) == 1:
                selected_offers.append(
                    SelectedOffer(
                        product_index=p,
                        request=basket.products[p],
                        offer=offer,
                        price_cents=price_cents[p, o],
                        estimated=prices[p, o].estimated,
                        matched_offer=matched.get((p, o)),
                    )
                )
                total_cents += price_cents[p, o]

    for store in Store:
        if store in y and solver.value(y[store]) == 1:
            selected_stores.append(store)

    remaining_budget_cents = None

    if basket.budget_cents is not None:
        remaining_budget_cents = basket.budget_cents - total_cents

    return BasketResult(
        status=status,
        message=message,
        selected_offers=selected_offers,
        selected_stores=selected_stores,
        total_cents=total_cents,
        remaining_budget_cents=remaining_budget_cents,
    )


def optimize_with_amounts(
    basket: BasketRequest,
    candidates: list[list[RetrievedOffer]],
    time_limit_s: float = DEFAULT_TIME_LIMIT_S,
    fewest_stores: bool = False,
) -> BasketResult:
    """
    Optimize while respecting the wanted amounts whenever possible.

    First, keep only the offers that give about the requested amount, so
    that 340 g is not called cheaper than 1 kg. A product with no such offer
    keeps all of them. If the budget or the store limit then makes the
    basket impossible, solve again with every offer: an amount is a
    preference, the budget and the store limit are not.
    """

    preferred: list[list[RetrievedOffer]] = []

    for request, offers in zip(basket.products, candidates):
        covering = [
            offer for offer in offers if covers_amount(offer.product, request)
        ]
        # An offer that breaks a real requirement must not hide the others.
        usable = [
            offer
            for offer in covering
            if is_eligible(offer, request, basket.allowed_stores)
        ]
        preferred.append(covering if usable else offers)

    result = optimize_basket(basket, preferred, time_limit_s, fewest_stores)

    if result.status is OptimizationStatus.INFEASIBLE and preferred != candidates:
        result = optimize_basket(basket, candidates, time_limit_s, fewest_stores)

    return result


# ============================================================
# 3. CONNECTION TO THE UPSTREAM PIPELINE
# ============================================================

def optimize_pipeline_results(
    basket: BasketRequest,
    results: list[PipelineResult],
    time_limit_s: float = DEFAULT_TIME_LIMIT_S,
) -> BasketResult:
    """
    Optimize a basket from the pipeline's results, one per product.

    Only offers accepted by the semantic filter are used. When filtering
    failed or was skipped, the product is reported as NOT_VALIDATED: the
    unfiltered offers are never used silently.
    """

    requests = [result.request for result in results]

    if requests != basket.products:
        return BasketResult(
            status=OptimizationStatus.INVALID_INPUT,
            message="The pipeline results do not match the requested products.",
        )

    candidates: list[list[RetrievedOffer]] = []

    for result in results:
        candidates.append(result.offers if result.succeeded else [])

    basket_result = optimize_with_amounts(basket, candidates, time_limit_s)

    # The optimizer only sees empty lists. Add what upstream knows about
    # why they are empty.
    for missing in basket_result.missing_products:

        result = results[missing.product_index]

        if result.status is SearchStatus.FOUND and not result.succeeded:
            missing.reason = MissingReason.NOT_VALIDATED
            missing.message = (
                "Offers were retrieved but not validated by the semantic "
                f"filter ({result.semantic_outcome.value}). "
                "The product may be available."
            )

        elif result.status is SearchStatus.PRODUCT_NOT_FOUND:
            missing.message = result.reason or missing.message

        elif result.status is not SearchStatus.FOUND:
            missing.reason = MissingReason.CONSTRAINTS_NOT_MET
            missing.message = result.reason or missing.message

            if result.suggested_brands:
                suggestions = ", ".join(result.suggested_brands)
                missing.message += f" Suggested brands: {suggestions}."

    return basket_result


def plan_basket(
    basket: BasketRequest,
    pipeline: RetrievalPipeline,
    time_limit_s: float = DEFAULT_TIME_LIMIT_S,
) -> BasketResult:
    """Run the whole flow: retrieve, filter, then optimize."""

    results = pipeline.run_basket(basket)

    return optimize_pipeline_results(basket, results, time_limit_s)
