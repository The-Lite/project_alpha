"""
French sentences, built from structured results.

No LLM here: every price, store and product comes from the catalogue or
from CP-SAT, so none of them can be invented.
"""

from src.alpha.agents.state import InfeasibilityHelp
from src.alpha.schemas.schema_basket import BasketResult, OptimizationStatus
from src.alpha.schemas.schema_intent import ConversationBasket, Preferences
from src.alpha.schemas.schema_product import RawProduct
from src.alpha.schemas.schema_request import ProductRequest
from src.alpha.schemas.schema_retrieval import RetrievedOffer
from src.alpha.schemas.schema_search import SearchStatus
from src.alpha.schemas.schema_store import Store
from src.alpha.tools.pipeline import PipelineResult
from src.alpha.tools.pricing import (
    comparable_price,
    is_sold_by_weight,
    price_for_request,
    price_to_cents,
)

STORE_NAMES = {
    Store.ECOMAX: "ÉcoMax",
    Store.FAMILIPRIX: "FamiliPrix",
    Store.MARCHE_RUISSEAU: "Marché Ruisseau",
    Store.PANIER_CENTRAL: "Panier Central",
    Store.RABAIS_PLUS: "Rabais Plus",
}

MAX_EXAMPLES = 3


def format_price(cents: int) -> str:
    """1566 -> "15,66 $", with integers only."""

    return f"{cents // 100},{cents % 100:02d} $"


def count(number: int, singular: str) -> str:
    """2, "magasin" -> "2 magasins"."""

    return f"{number} {singular}" + ("s" if number > 1 else "")


def format_unit_price(product: RawProduct) -> str:
    """ "15,99 $/kg", or "-" when the unit is unknown."""

    comparable = comparable_price(product)

    if comparable is None:
        return "-"

    cents, unit = comparable

    return f"{format_price(cents)}/{unit}"


def format_package(product: RawProduct, request: ProductRequest) -> str:
    """The package size, or the requested weight of a loose product."""

    if is_sold_by_weight(product):
        return f"au poids, {request.amount}"

    return product.unit or "-"


def priced_offers(result: PipelineResult) -> list[RetrievedOffer]:
    """Validated offers with a known or estimated price."""

    return [
        offer
        for offer in result.offers
        if price_for_request(offer.product, result.request) is not None
    ]


def offers_without_price(result: PipelineResult) -> list[RetrievedOffer]:
    """Offers sold by weight while no weight is known, cheapest first."""

    offers = [
        offer
        for offer in result.offers
        if price_for_request(offer.product, result.request) is None
    ]

    return sorted(offers, key=lambda offer: comparable_price(offer.product)[0])


# ============================================================
# RESULTS
# ============================================================

def describe_result(result: BasketResult) -> str:
    """Summarize a solved basket."""

    if result.status is OptimizationStatus.OPTIMAL:
        opening = "Voici le panier le moins cher"
    else:
        opening = "Voici un panier valide, sans garantie que ce soit le moins cher"

    about = "environ " if result.is_estimated else ""

    stores = ", ".join(STORE_NAMES[store] for store in result.selected_stores)

    text = (
        f"{opening} : {count(len(result.selected_offers), 'produit')} pour "
        f"{about}{format_price(result.total_cents)}, dans "
        f"{count(result.store_count, 'magasin')} ({stores})."
    )

    if result.remaining_budget_cents is not None:
        remaining = format_price(result.remaining_budget_cents)
        text += f" Il vous reste {about}{remaining}."

    return text


def explain_price_matching(
    result: BasketResult,
    regular: BasketResult,
) -> list[str]:
    """
    What to ask ÉcoMax, and what it changes.

    `regular` is the best basket without price matching.
    """

    notes = []

    for line in result.selected_offers:
        if line.matched_offer is None:
            continue
        about = "~ " if line.estimated else ""
        own_price = price_for_request(line.offer.product, line.request)
        notes.append(
            f"« {line.request.name} » : demandez à {STORE_NAMES[line.store]} "
            f"d'égaler le prix de {STORE_NAMES[line.matched_offer.store]}, "
            f"{about}{format_price(line.price_cents)} au lieu de "
            f"{about}{format_price(own_price.cents)}."
        )

    if not notes:
        return [
            "Égalisation des prix : aucun produit à faire égaler, elle ne "
            "réduirait ni le total ni le nombre de magasins."
        ]

    if regular.has_basket:
        about = "~ " if regular.is_estimated else ""
        notes.append(
            f"Sans égalisation des prix, le panier le moins cher coûterait "
            f"{about}{format_price(regular.total_cents)}, dans "
            f"{count(regular.store_count, 'magasin')}."
        )
    else:
        notes.append(
            "Sans égalisation des prix, aucun panier ne respecte vos limites."
        )

    return notes


def describe_request(basket: ConversationBasket) -> str:
    """List what the user asked for, before any result exists."""

    if not basket.products:
        return "Votre panier est vide."

    lines = ["Produits demandés :"]

    for product in basket.products:
        details = [
            value
            for value in (
                product.brand,
                f"format exact {product.size}" if product.size else None,
                f"environ {product.amount}" if product.amount else None,
            )
            if value
        ]
        line = f"- {product.name}"
        if details:
            line += f" ({', '.join(details)})"
        lines.append(line)

    return "\n".join(lines)


# ============================================================
# MISSING PRODUCTS
# ============================================================

def _distinct_names(offers: list[RetrievedOffer]) -> list[str]:
    names = list(dict.fromkeys(offer.product.name for offer in offers))
    return names[:MAX_EXAMPLES]


def describe_missing(result: PipelineResult) -> str:
    """Say why one product has no usable offer."""

    request = result.request

    if result.status is SearchStatus.PRODUCT_NOT_FOUND:
        return f"« {request.name} » ne figure pas dans mes catalogues."

    if result.status is SearchStatus.BRAND_CONFIRMATION_REQUIRED:
        brands = ", ".join(result.suggested_brands)
        return (
            f"Je ne connais pas la marque « {request.brand} » demandée pour "
            f"« {request.name} ». Vouliez-vous dire : {brands} ?"
        )

    if result.status is SearchStatus.BRAND_NOT_FOUND:
        return (
            f"La marque « {request.brand} » demandée pour « {request.name} » "
            f"ne figure pas dans mes catalogues."
        )

    if result.status is SearchStatus.CONSTRAINT_MISMATCH:
        details = " et ".join(
            value
            for value in (
                f"la marque « {request.brand} »" if request.brand else None,
                f"le format exact « {request.size} »" if request.size else None,
            )
            if value
        )
        return (
            f"J'ai trouvé « {request.name} », mais pas avec "
            f"{details or 'vos contraintes'}."
        )

    text = f"Je n'ai pas trouvé d'offre validée pour « {request.name} »."
    rejected = _distinct_names(result.rejected_offers)

    if rejected:
        text += f" Produits proches écartés : {', '.join(rejected)}."

    return text


def list_weight_prices(offers: list[RetrievedOffer]) -> str:
    """Advertised prices, all converted to kg so they can be compared."""

    examples = []

    for offer in offers[:MAX_EXAMPLES]:
        product = offer.product
        advertised = f"{format_price(price_to_cents(product.price))}/{product.unit}"
        per_kg = format_unit_price(product)
        if advertised != per_kg:
            advertised += f", soit {per_kg}"
        examples.append(
            f"- {product.name} : {advertised} ({STORE_NAMES[offer.store]})"
        )

    return "\n".join(examples)


def ask_about_unpriced(results: list[PipelineResult]) -> str:
    """
    Explain each product that has no price yet, then ask.

    Two cases: nothing suitable was found, or only a weight is missing.
    """

    unpriced = [result for result in results if not priced_offers(result)]
    missing = [result for result in unpriced if not result.offers]
    by_weight = [result for result in unpriced if result.offers]

    lines = [describe_missing(result) for result in missing]

    if len(missing) == 1:
        lines.append(
            "Voulez-vous modifier ce produit, accepter une autre variété ou "
            "le retirer du panier ?"
        )
    elif missing:
        lines.append(
            "Pour chacun, voulez-vous le modifier, accepter une autre "
            "variété ou le retirer du panier ?"
        )

    for result in by_weight:
        lines.append(
            f"« {result.request.name} » est vendu au poids. "
            f"Meilleurs prix :\n{list_weight_prices(offers_without_price(result))}"
        )

    if by_weight:
        lines.append(
            "Quel poids voulez-vous, par exemple 1 kg, pour que j'estime le total ?"
        )

    return "\n".join(lines)


# ============================================================
# INFEASIBLE BASKETS
# ============================================================

def ask_about_infeasible(
    basket: ConversationBasket,
    help_: InfeasibilityHelp,
) -> str:
    """Explain which limits block the basket, using solver facts only."""

    limit = count(basket.max_stores, "magasin")
    lines = []

    if help_.not_sold_there:
        # No budget would help: do not blame it.
        stores = " et ".join(STORE_NAMES[store] for store in help_.closest_stores)
        names = ", ".join(f"« {name} »" for name in help_.not_sold_there)
        who = (
            "Aucun magasin ne vend à lui seul"
            if basket.max_stores == 1
            else f"Aucune combinaison de {limit} ne vend"
        )
        lines.append(f"{who} tous les produits de votre panier.")
        lines.append(f"Le plus complet : {stores}, mais il y manque {names}.")
    elif basket.budget_cents is None:
        lines.append(
            f"Aucune combinaison ne réunit tous les produits dans {limit}."
        )
    else:
        budget = format_price(basket.budget_cents)
        lines.append(
            f"Votre budget de {budget} ne permet pas d'obtenir tous les "
            f"produits demandés dans {limit}."
        )
        if help_.minimum_cost_cents is not None:
            lines.append(
                f"Avec la même limite de magasins, le panier le moins cher "
                f"coûte {format_price(help_.minimum_cost_cents)}."
            )

    if help_.stores_needed is not None:
        stores = count(help_.stores_needed, "magasin")
        lines.append(
            f"C'est possible en visitant jusqu'à {stores}, sans changer le reste."
        )

    choices = []

    if help_.minimum_cost_cents is not None and basket.budget_cents is not None:
        choices.append("augmenter le budget")
    if help_.stores_needed is not None:
        choices.append("visiter plus de magasins")
    if help_.not_sold_there:
        choices.append("retirer ce qui manque")
    choices.append("modifier votre panier")

    if len(choices) > 1:
        options = ", ".join(choices[:-1]) + " ou " + choices[-1]
    else:
        options = choices[0]

    lines.append(f"Voulez-vous {options} ?")

    return "\n".join(lines)


# ============================================================
# PREFERENCES
# ============================================================

def describe_preferences(preferences: Preferences) -> list[str]:
    """One line per saved preference."""

    lines = []

    if preferences.max_stores is not None:
        lines.append(f"{count(preferences.max_stores, 'magasin')} au maximum")

    for product in preferences.products:
        details = [value for value in (product.brand, product.size) if value]
        lines.append(f"{product.product} : {', '.join(details)}")

    return lines
