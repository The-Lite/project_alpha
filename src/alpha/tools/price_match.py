"""
The simulated price matching policy.

ÉcoMax sells a product at a competitor's price when it is exactly the same
item: same brand, name and size. The shopper then avoids a trip. It applies
only when the user asks for it, and it is a rule of this demo, not a claim
about a real store.
"""

from src.alpha.schemas.schema_product import RawProduct
from src.alpha.schemas.schema_request import ProductRequest
from src.alpha.schemas.schema_retrieval import RetrievedOffer
from src.alpha.schemas.schema_store import Store
from src.alpha.tools.flyer_reference import product_key, size_key
from src.alpha.tools.pricing import Price, price_for_request

MATCHING_STORE = Store.ECOMAX


def identity(product: RawProduct) -> tuple[str, str, str]:
    """Two offers with the same identity are the same item in two stores."""

    return (*product_key(product.brand, product.name), size_key(product.unit))


def find_match(
    offer: RetrievedOffer,
    offers: list[RetrievedOffer],
    request: ProductRequest,
) -> tuple[RetrievedOffer, Price] | None:
    """
    The cheapest competitor's offer that this one can be matched with.

    None when the store does not match prices, when no store sells the same
    item for less, or when the brand or size is unknown: without them,
    nothing proves that it is the same item.
    """

    product = offer.product

    if offer.store is not MATCHING_STORE or not product.brand or not product.unit:
        return None

    own_price = price_for_request(product, request)

    if own_price is None:
        return None

    cheaper = []

    for other in offers:
        if other.store is offer.store or identity(other.product) != identity(product):
            continue
        price = price_for_request(other.product, request)
        if price is not None and price.cents < own_price.cents:
            cheaper.append((price.cents, other.offer_id, other, price))

    if not cheaper:
        return None

    _, _, other, price = min(cheaper, key=lambda item: item[:2])

    return other, price
