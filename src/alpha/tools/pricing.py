"""
What an offer really costs for the requested amount.

The catalogue has two kinds of prices:

- "2 lb", "1 kg", "2 L": a package. Its price is what the shopper pays.
- "lb", "kg" (no number): a price per weight. The amount to pay depends on
  the weight, so it can only be estimated, and only if a weight is known.

Weights are converted to grams and volumes to millilitres, with Decimal.
"""

import re

from decimal import ROUND_HALF_UP, Decimal
from typing import NamedTuple

from src.alpha.schemas.schema_product import RawProduct
from src.alpha.schemas.schema_request import ProductRequest

# unit -> (what it measures, how many base units it contains)
UNITS = {
    "g": ("weight", Decimal(1)),
    "kg": ("weight", Decimal(1000)),
    "lb": ("weight", Decimal("453.59237")),
    "ml": ("volume", Decimal(1)),
    "l": ("volume", Decimal(1000)),
    "unité": ("count", Decimal(1)),
}

ALIASES = {
    "gramme": "g",
    "kilo": "kg",
    "kilogramme": "kg",
    "livre": "lb",
    "lbs": "lb",
    "litre": "l",
    "millilitre": "ml",
    "unite": "unité",
}

# "12 x 355 mL", "1,5 kg", "lb"
MEASURE = re.compile(
    r"(?:(\d+)\s*[x×]\s*)?(\d+(?:[.,]\d+)?)?\s*([^\W\d_]+)", re.IGNORECASE
)

# A 454 g package is a fair answer to "500 g". A 340 g one is not.
TOLERANCE = Decimal("0.9")


class Measure(NamedTuple):
    kind: str
    quantity: Decimal
    # False for "lb" alone: a price per pound, not a package.
    has_number: bool


class Price(NamedTuple):
    cents: int
    estimated: bool


def parse_measure(text: str | None) -> Measure | None:
    """Read a unit or an amount. None when it is not understood."""

    match = MEASURE.fullmatch((text or "").strip())

    if match is None:
        return None

    packs, number, word = match.groups()
    word = word.casefold()
    word = ALIASES.get(word) or ALIASES.get(word.rstrip("s")) or word

    if word not in UNITS and word.rstrip("s") in UNITS:
        word = word.rstrip("s")

    if word not in UNITS:
        return None

    kind, factor = UNITS[word]
    quantity = Decimal((number or "1").replace(",", ".")) * int(packs or 1)

    if quantity <= 0:
        return None

    return Measure(kind, quantity * factor, number is not None)


def is_sold_by_weight(product: RawProduct) -> bool:
    """True for a price per lb or kg, false for a package."""

    unit = parse_measure(product.unit)

    return unit is not None and unit.kind == "weight" and not unit.has_number


def price_to_cents(price: Decimal) -> int:
    """Convert a catalogue price exactly. CP-SAT only accepts integers."""

    cents = price * 100

    if cents != cents.to_integral_value():
        raise ValueError(f"Price has more than two decimals: {price}")

    return int(cents)


def _to_cents(dollars: Decimal) -> int:
    """Round a calculated price to the nearest cent."""

    return int((dollars * 100).quantize(Decimal(1), rounding=ROUND_HALF_UP))


def price_for_request(
    product: RawProduct,
    request: ProductRequest,
) -> Price | None:
    """
    The amount to pay for this offer.

    None when the product is sold by weight and no weight was requested.
    """

    if not is_sold_by_weight(product):
        return Price(price_to_cents(product.price), estimated=False)

    wanted = parse_measure(request.amount)

    if wanted is None or wanted.kind != "weight":
        return None

    per_gram = product.price / parse_measure(product.unit).quantity

    return Price(_to_cents(per_gram * wanted.quantity), estimated=True)


def covers_amount(product: RawProduct, request: ProductRequest) -> bool:
    """
    Whether this offer gives about the requested amount, or more.

    Without this check, a 340 g package would beat 1 kg simply because it
    is smaller. It is a preference: see `optimize_with_amounts`.
    """

    wanted = parse_measure(request.amount)

    if wanted is None:
        return True

    unit = parse_measure(product.unit)

    if unit is None or unit.kind != wanted.kind:
        return False

    if is_sold_by_weight(product):
        return True

    return unit.quantity >= wanted.quantity * TOLERANCE


def comparable_price(product: RawProduct) -> tuple[int, str] | None:
    """Price in cents per kg, L or unit, to compare different packages."""

    unit = parse_measure(product.unit)

    if unit is None:
        return None

    size, label = {
        "weight": (Decimal(1000), "kg"),
        "volume": (Decimal(1000), "L"),
        "count": (Decimal(1), "unité"),
    }[unit.kind]

    return _to_cents(product.price / unit.quantity * size), label
