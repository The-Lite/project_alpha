"""
The six steps of the agent. Each one is a LangGraph node.

A node receives the state and returns only the fields it changes. It calls
an existing component and holds no business logic of its own.
"""

import itertools
import logging
import re

from dataclasses import replace

from langchain_core.messages import AIMessage, HumanMessage

from src.alpha.agents import responses
from src.alpha.agents.guardrails import (
    BAD_PRODUCT,
    UNUSABLE_REPLY,
    Checked,
    check_fields,
    check_note,
    check_products,
    check_reply,
)
from src.alpha.agents.state import AgentState, InfeasibilityHelp, TurnStatus
from src.alpha.llm import IntentExtractor
from src.alpha.memory import PreferenceStore, same_product
from src.alpha.models.common import (
    ClassificationError,
    set_span_attributes,
    trace_span,
)
from src.alpha.schemas.schema_basket import BasketResult, OptimizationStatus
from src.alpha.schemas.schema_intent import (
    BasketIntent,
    ConversationBasket,
    IntentKind,
    Preferences,
)
from src.alpha.schemas.schema_request import ProductRequest
from src.alpha.schemas.schema_search import SearchStatus
from src.alpha.schemas.schema_store import Store
from src.alpha.tools.optimizer import optimize_with_amounts
from src.alpha.tools.pipeline import PipelineResult, RetrievalPipeline
from src.alpha.tools.pricing import covers_amount, parse_measure, price_for_request
from src.alpha.tools.semantic_filter import SemanticOutcome

logger = logging.getLogger(__name__)

# How many earlier messages the LLM sees. The basket itself is always sent
# in full, so nothing important depends on this number.
HISTORY_LENGTH = 6

DEFAULT_QUESTION = UNUSABLE_REPLY

# Alpha always looks for the cheapest basket, so asking for low prices is
# never "unsupported", whatever the LLM says.
SAVING_PATTERN = re.compile(
    r"moins ch[eè]r|[ée]conomi|(meilleur|bas) prix|prix (plus )?bas"
    r"|pr[ée]f[ée]rence de prix",
    re.IGNORECASE,
)


# ============================================================
# APPLYING CHANGES TO THE BASKET
# ============================================================

def apply_changes(
    basket: ConversationBasket | None,
    intent: BasketIntent,
    preferences: Preferences,
) -> tuple[ConversationBasket, list[str], str | None]:
    """
    Apply the requested changes and nothing else.

    Returns the new basket, notes for the user, and a question when a change
    is impossible. With a question, the original basket is returned: a
    message is applied completely or not at all.
    """

    notes: list[str] = []

    if basket is None or intent.start_over:
        new_basket = ConversationBasket()
        if preferences.max_stores is not None and intent.max_stores is None:
            new_basket.max_stores = preferences.max_stores
            limit = responses.count(preferences.max_stores, "magasin")
            notes.append(f"Préférence appliquée : {limit} au maximum.")
    else:
        new_basket = basket.model_copy(deep=True)

    original = basket or ConversationBasket()
    products = new_basket.products

    # Every number is checked before anything is changed.
    numbers = [change.number for change in intent.change] + intent.remove
    if any(number < 1 or number > len(products) for number in numbers):
        return original, [], "De quel produit de votre panier parlez-vous ?"

    if intent.max_stores is not None:
        if not 1 <= intent.max_stores <= len(Store):
            return original, [], (
                f"Je peux comparer de 1 à {len(Store)} magasins. "
                f"Combien voulez-vous en visiter au maximum ?"
            )
        new_basket.max_stores = intent.max_stores

    if intent.budget_dollars is not None:
        if intent.budget_dollars <= 0:
            return original, [], "Quel est votre budget maximal, en dollars ?"
        new_basket.budget_cents = round(intent.budget_dollars * 100)
    elif intent.remove_budget:
        new_basket.budget_cents = None

    if intent.price_match is not None:
        new_basket.price_match_enabled = intent.price_match

    for change in intent.change:
        old = products[change.number - 1]
        products[change.number - 1] = ProductRequest(
            name=change.name or old.name,
            brand=change.brand or (None if change.remove_brand else old.brand),
            # A new exact size replaces the amount, and the reverse.
            size=change.size
            or (None if change.remove_size or change.amount else old.size),
            amount=change.amount
            or (None if change.remove_size or change.size else old.amount),
        )

    # Removed after the changes, so the numbers still match.
    products = [
        product
        for number, product in enumerate(products, start=1)
        if number not in intent.remove
    ]

    for product in intent.add:

        product = product.model_copy()

        # « Prends 1 kg de poulet » when chicken is already listed gives a
        # detail about that line. It does not ask for chicken twice. Two
        # different brands stay two lines.
        same = [
            index
            for index, other in enumerate(products)
            if same_product(product.name, other.name)
            and (
                product.brand is None
                or other.brand is None
                or same_product(product.brand, other.brand)
            )
        ]

        if same:
            old = products[same[0]]
            has_new_size = product.size or product.amount
            updated = ProductRequest(
                name=old.name,
                brand=product.brand or old.brand,
                size=product.size if has_new_size else old.size,
                amount=product.amount if has_new_size else old.amount,
            )
            if updated == old:
                notes.append(f"« {old.name} » est déjà dans votre panier.")
            else:
                notes.append(
                    f"« {old.name} » était déjà dans votre panier : "
                    f"je l'ai mis à jour."
                )
            products[same[0]] = updated
            continue

        saved = PreferenceStore.find(preferences, product.name)

        # A preference only fills what the user left open.
        if saved is not None:
            applied = []
            if product.brand is None and saved.brand:
                product.brand = saved.brand
                applied.append(saved.brand)
            if product.size is None and product.amount is None and saved.size:
                # A usual size is a wish, not an exact requirement.
                product.amount = saved.size
                applied.append(saved.size)
            if applied:
                notes.append(
                    f"Préférence appliquée pour « {product.name} » : "
                    f"{', '.join(applied)}."
                )

        products.append(product)

    new_basket.products = products

    return new_basket, notes, None


def same_search(first: ProductRequest, second: ProductRequest) -> bool:
    """Whether two requests find the same offers. The amount has no effect."""

    return first.model_copy(update={"amount": None}) == second.model_copy(
        update={"amount": None}
    )


def check_changes(
    intent: BasketIntent,
    basket: ConversationBasket,
) -> Checked | None:
    """The question to ask instead of applying these changes. None if fine."""

    # The new basket first, then the texts it may not contain: a changed
    # product that is also removed, or a preference that would be saved.
    problem = check_products(basket.products)

    if problem is not None:
        return problem

    texts = [
        text
        for change in intent.change
        for text in (change.name, change.brand, change.size, change.amount)
    ]
    if intent.remember is not None:
        for item in intent.remember.products:
            texts += [item.product, item.brand, item.size]

    triggered = check_fields(*texts)

    return Checked(BAD_PRODUCT, triggered) if triggered else None


def valid_preferences(new: Preferences) -> Preferences:
    """Drop what cannot be saved: an impossible limit or an empty entry."""

    max_stores = new.max_stores
    if max_stores is not None and not 1 <= max_stores <= len(Store):
        max_stores = None

    return Preferences(
        max_stores=max_stores,
        products=[item for item in new.products if item.brand or item.size],
    )


# ============================================================
# NODES
# ============================================================

class AgentNodes:
    """The nodes, with the existing components they call."""

    def __init__(
        self,
        extractor: IntentExtractor,
        pipeline: RetrievalPipeline,
        preferences: PreferenceStore,
    ) -> None:
        self.extractor = extractor
        self.pipeline = pipeline
        self.preferences = preferences

    # --------------------------------------------------------
    # Node 1: what does the user want?
    # --------------------------------------------------------

    def understand_request(self, state: AgentState) -> dict:

        *earlier, current = state["messages"]

        history = "\n".join(
            f"{'Client' if isinstance(message, HumanMessage) else 'Alpha'} : "
            f"{message.content}"
            for message in earlier[-HISTORY_LENGTH:]
        )

        # Start the turn clean: these fields belong to the previous one.
        update = {
            "intent": None,
            "infeasibility": None,
            "notes": [],
            "error": None,
            "guardrails": [],
            "status": TurnStatus.IN_PROGRESS,
        }

        try:
            intent = self.extractor.extract(
                message=current.content,
                basket=state.get("basket") or ConversationBasket(),
                pending_question=state.get("pending_question"),
                history=history,
            )

        except ClassificationError as error:
            return {**update, "status": TurnStatus.ERROR, "error": str(error)}

        update["intent"] = intent
        notes = [
            check_note(request)
            for request in intent.unsupported
            if not SAVING_PATTERN.search(request)
        ]
        # The fixed sentence is said once, even for several blocked notes.
        update["notes"] = list(dict.fromkeys(note.text for note in notes))
        update["guardrails"] = [note.triggered for note in notes if note.triggered]

        if intent.kind is IntentKind.CLARIFY:
            update["status"] = TurnStatus.NEEDS_CLARIFICATION
            question = check_reply(
                intent.reply or DEFAULT_QUESTION, replacement=DEFAULT_QUESTION
            )
            update["pending_question"] = question.text
            if question.triggered:
                update["guardrails"].append(question.triggered)

        return update

    # --------------------------------------------------------
    # Node 2: update and validate the structured basket.
    # --------------------------------------------------------

    def update_basket(self, state: AgentState) -> dict:

        intent = state["intent"]
        notes = list(state["notes"])

        basket, change_notes, question = apply_changes(
            state.get("basket"), intent, self.preferences.load()
        )

        if question is not None:
            return {
                "status": TurnStatus.NEEDS_CLARIFICATION,
                "pending_question": question,
            }

        problem = check_changes(intent, basket)

        # Nothing is applied: neither the basket nor the preferences.
        if problem is not None:
            return {
                "status": TurnStatus.NEEDS_CLARIFICATION,
                "pending_question": problem.text,
                "guardrails": state["guardrails"] + [problem.triggered],
            }

        notes += change_notes

        if intent.remember is not None:
            new = valid_preferences(intent.remember)
            if not new.is_empty:
                self.preferences.remember(new)
                saved = "; ".join(responses.describe_preferences(new))
                notes.append(f"Préférence enregistrée : {saved}.")

        # Nothing to search: only a preference or an unsupported request.
        only_unsupported = bool(state["notes"])

        if not intent.changes_basket and (intent.remember or only_unsupported):
            return {
                "notes": notes,
                "status": TurnStatus.ANSWER,
            }

        # The previous result no longer matches the basket.
        update = {
            "basket": basket,
            "notes": notes,
            "basket_result": None,
            "partial_result": None,
            "pending_question": None,
        }

        if not basket.products:
            update["search_results"] = []
            update["status"] = TurnStatus.NEEDS_CLARIFICATION
            update["pending_question"] = "Quels produits voulez-vous acheter ?"

        return update

    # --------------------------------------------------------
    # Node 3: R2 retrieval. No LLM call.
    # --------------------------------------------------------

    def retrieve_products(self, state: AgentState) -> dict:

        with trace_span("retrieve_products", span_type="TOOL") as span:
            update = self._retrieve(state)
            set_span_attributes(
                span,
                candidates=[
                    {
                        "product": result.request.name,
                        "retrieved": len(result.retrieved_offers),
                        "status": result.status.value,
                    }
                    for result in update.get("search_results", [])
                ],
                error=update.get("error"),
            )

        return update

    def _retrieve(self, state: AgentState) -> dict:

        previous = state.get("search_results") or []
        results: list[PipelineResult] = []

        try:
            for request in state["basket"].products:

                # The catalogue does not change while the program runs, so
                # an unchanged product keeps its validated offers. Changing
                # the budget therefore costs no new filtering call.
                reusable = [
                    result
                    for result in previous
                    if result.succeeded and same_search(result.request, request)
                ]

                if reusable:
                    # Same offers, but the wanted amount may be new.
                    results.append(replace(reusable[0], request=request))
                else:
                    results.append(self.pipeline.retrieve(request))

        except Exception as error:
            logger.exception("Retrieval failed")
            return {
                "status": TurnStatus.ERROR,
                "error": f"Retrieval failed: {type(error).__name__}",
            }

        update = {"search_results": results}

        if all(result.status is not SearchStatus.FOUND for result in results):
            update["status"] = TurnStatus.MISSING_PRODUCTS

        return update

    # --------------------------------------------------------
    # Node 4: Claude checks what each candidate really is.
    # --------------------------------------------------------

    def filter_products(self, state: AgentState) -> dict:

        results: list[PipelineResult] = []
        error = None

        for result in state["search_results"]:

            # After a failure, stop calling a service that is down.
            already_done = result.semantic_outcome is SemanticOutcome.SUCCESS

            if error is None and not already_done:
                # `filter` fills the object it receives: give it a copy.
                result = self.pipeline.filter(replace(result))

                if result.status is SearchStatus.FOUND and not result.succeeded:
                    error = (
                        f"Semantic filtering failed for "
                        f"« {result.request.name} »: {result.semantic_error}"
                    )

            results.append(result)

        update = {"search_results": results}

        if error is not None:
            update["status"] = TurnStatus.ERROR
            update["error"] = error

        return update

    # --------------------------------------------------------
    # Node 5: CP-SAT chooses the offers.
    # --------------------------------------------------------

    def optimize(self, state: AgentState) -> dict:

        with trace_span("optimize", span_type="TOOL") as span:
            update = self._optimize(state)
            result = update.get("basket_result") or update.get("partial_result")
            set_span_attributes(
                span,
                accepted_offers={
                    f"{number}. {item.request.name}": [
                        offer.offer_id for offer in item.offers
                    ]
                    for number, item in enumerate(state["search_results"], start=1)
                },
                turn_status=update["status"].value,
                solver_status=result.status.value
                if result
                else update["status"].value
                if update["status"] is TurnStatus.INFEASIBLE
                else None,
                error=update.get("error"),
                partial="partial_result" in update,
                total_cents=result.total_cents if result else None,
                stores=[store.value for store in result.selected_stores]
                if result
                else [],
                selected_offers=[
                    line.offer.offer_id for line in result.selected_offers
                ]
                if result
                else [],
                # Offer to buy -> competitor's offer that sets its price.
                price_matches={
                    line.offer.offer_id: line.matched_offer.offer_id
                    for line in result.selected_offers
                    if line.matched_offer is not None
                }
                if result
                else {},
            )

        return update

    def _optimize(self, state: AgentState) -> dict:

        basket = state["basket"]
        priced = [
            result
            for result in state["search_results"]
            if responses.priced_offers(result)
        ]
        complete = len(priced) == len(state["search_results"])

        # One product waiting for an answer must not hide the others: solve
        # for those that have a price, and say that the basket is partial.
        if not complete:
            all_found = all(result.offers for result in state["search_results"])
            waiting = {
                "status": TurnStatus.NEEDS_WEIGHT
                if all_found
                else TurnStatus.MISSING_PRODUCTS
            }
            if not priced:
                return waiting

            basket = basket.model_copy(
                update={"products": [result.request for result in priced]}
            )

        candidates = [result.offers for result in priced]
        basket_result = optimize_with_amounts(basket, candidates)

        if basket_result.has_basket:

            notes = state["notes"] + self._explain_choices(basket_result, priced)

            if basket.price_match_enabled:
                notes += responses.explain_price_matching(
                    basket_result, self._without_matching(basket, candidates)
                )

            if not complete:
                return {
                    **waiting,
                    "partial_result": basket_result,
                    "notes": notes,
                }

            return {
                "basket_result": basket_result,
                "notes": notes,
                "status": TurnStatus.BASKET_READY,
            }

        # Also true for a partial basket: adding the waiting products can
        # only cost more and need as many stores or more.

        if basket_result.status is OptimizationStatus.INFEASIBLE:

            notes = list(state["notes"])
            left_out = [
                f"« {result.request.name} »"
                for result in state["search_results"]
                if result not in priced
            ]

            if left_out:
                notes.append(
                    f"Ce calcul n'inclut pas encore : {', '.join(left_out)}."
                )

            return {
                "notes": notes,
                "infeasibility": self._explain_infeasible(basket, candidates),
                "status": TurnStatus.INFEASIBLE,
            }

        return {
            "status": TurnStatus.ERROR,
            "error": f"Optimizer: {basket_result.message}",
        }

    @staticmethod
    def _without_matching(basket, candidates) -> BasketResult:
        """The same basket at regular prices, to say what matching changes."""

        regular = basket.model_copy(update={"price_match_enabled": False})

        return optimize_with_amounts(regular, candidates, fewest_stores=True)

    @staticmethod
    def _explain_choices(basket_result, priced) -> list[str]:
        """Say what the user should know about sizes and weights."""

        notes = []

        for line, result in zip(basket_result.selected_offers, priced):

            request = line.request
            product = line.offer.product

            if request.amount and parse_measure(request.amount) is None:
                notes.append(
                    f"« {request.name} » : je n'ai pas compris la quantité "
                    f"« {request.amount} », je n'en ai pas tenu compte."
                )
            elif not covers_amount(product, request):
                notes.append(
                    f"« {request.name} » : le format choisi ({product.unit}) "
                    f"n'atteint pas la quantité souhaitée ({request.amount}). "
                    f"Aucun panier respectant vos limites n'offre toutes les "
                    f"quantités souhaitées."
                )

            by_weight = responses.offers_without_price(result)

            if by_weight:
                notes.append(
                    f"« {request.name} » est aussi vendu au poids. Donnez un "
                    f"poids pour comparer :\n"
                    f"{responses.list_weight_prices(by_weight)}"
                )

        return notes

    @staticmethod
    def _explain_infeasible(basket, candidates) -> InfeasibilityHelp:
        """
        Solve again with one limit changed, to report facts.

        The user's basket is not modified: these are copies.
        """

        help_ = InfeasibilityHelp()

        # Which stores can sell each product, at a known price?
        sellers = [
            {
                offer.store
                for offer in offers
                if price_for_request(offer.product, request) is not None
            }
            for request, offers in zip(basket.products, candidates)
        ]

        def lacking(stores) -> list[str]:
            return [
                request.name
                for request, selling in zip(basket.products, sellers)
                if not selling & set(stores)
            ]

        closest = min(
            itertools.combinations(Store, basket.max_stores),
            key=lambda stores: len(lacking(stores)),
        )

        if lacking(closest):
            help_.closest_stores = list(closest)
            help_.not_sold_there = lacking(closest)

        if basket.budget_cents is not None:
            without_budget = basket.model_copy(update={"budget_cents": None})
            help_.minimum_cost_cents = optimize_with_amounts(
                without_budget, candidates
            ).total_cents

        for limit in range(basket.max_stores + 1, len(Store) + 1):
            more_stores = basket.model_copy(update={"max_stores": limit})
            if optimize_with_amounts(more_stores, candidates).has_basket:
                help_.stores_needed = limit
                break

        return help_

    # --------------------------------------------------------
    # Node 6: write the French answer.
    # --------------------------------------------------------

    def respond(self, state: AgentState) -> dict:

        status = state["status"]
        intent = state.get("intent")
        basket = state.get("basket") or ConversationBasket()
        result = state.get("basket_result")
        update: dict = {}

        if status is TurnStatus.ERROR:
            text = self._describe_error(state)

        elif status is TurnStatus.NEEDS_CLARIFICATION:
            text = state["pending_question"]

        elif status in (TurnStatus.MISSING_PRODUCTS, TurnStatus.NEEDS_WEIGHT):
            text = responses.ask_about_unpriced(state["search_results"])
            update["pending_question"] = text

        elif status is TurnStatus.INFEASIBLE:
            text = responses.ask_about_infeasible(basket, state["infeasibility"])
            update["pending_question"] = text

        elif status is TurnStatus.BASKET_READY:
            text = responses.describe_result(result)

        elif intent.kind is IntentKind.SHOW_BASKET:
            if result is not None:
                status = TurnStatus.BASKET_READY
                text = responses.describe_result(result)
            else:
                status = TurnStatus.ANSWER
                text = responses.describe_request(basket)
                if state.get("pending_question"):
                    text += f"\n\n{state['pending_question']}"

        elif intent.kind is IntentKind.GENERAL_QUESTION:
            status = TurnStatus.ANSWER
            # The prompt forbids prices and claims. This enforces it.
            text, triggered = check_reply(intent.reply or DEFAULT_QUESTION)
            if triggered:
                update["guardrails"] = state["guardrails"] + [triggered]

        elif intent.remember is not None:
            text = "C'est compris."

        else:
            text = "Je ne peux pas traiter cette demande pour le moment."

        return {**update, "status": status, "messages": [AIMessage(text)]}

    @staticmethod
    def _describe_error(state: AgentState) -> str:

        if state.get("intent") is None:
            problem = "Je n'ai pas pu analyser votre message."
        else:
            problem = (
                "Un problème technique m'empêche de terminer la recherche. "
                "Cela ne veut pas dire que vos produits sont introuvables."
            )

        return f"{problem} Votre panier est conservé : vous pouvez réessayer."
