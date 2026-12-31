"""
The personalized flyer, as facts.

Nothing here is a sentence: reasons and differences are codes, amounts are
integer cents. The web page turns them into English or French, so a text can
never disagree with the numbers.
"""

from enum import Enum

from pydantic import BaseModel, ConfigDict, Field

from src.alpha.schemas.schema_request import ProductRequest
from src.alpha.schemas.schema_store import Store


class _Fact(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ============================================================
# ORIGINAL STORE FLYER
# ============================================================

class ReferenceStatus(str, Enum):
    """How well the printed flyer confirms a catalogue offer."""

    # Same brand, name, size and price on the printed page.
    VERIFIED = "verified"

    # The product is printed, at another price.
    PRICE_DIFFERS = "price_differs"

    # The store has a flyer, but this product is not in it.
    NOT_PRINTED = "not_printed"


class FlyerReference(_Fact):
    """Where to look in the original store flyer."""

    status: ReferenceStatus
    pages: list[str] = Field(description="Image URL of each page, in order.")
    page: int = Field(ge=1, description="Page to open, from 1.")

    # Left, top, width and height, as fractions of the page.
    box: tuple[float, float, float, float] | None = None
    printed_price_cents: int | None = None

    valid_from: str
    valid_to: str
    expired: bool


# ============================================================
# OFFERS
# ============================================================

class UnitPrice(_Fact):
    cents: int
    unit: str


class OfferCard(_Fact):
    """One product in one store, ready to display."""

    offer_id: str
    store: Store
    store_name: str
    name: str
    brand: str | None
    unit: str | None
    price_cents: int

    # The catalogue price is per lb or kg, not for a package.
    sold_by_weight: bool
    unit_price: UnitPrice | None

    # What the requested amount costs. None if a weight is missing.
    pay_cents: int | None
    pay_estimated: bool = False

    # With price matching: the competitor whose price is paid here.
    # `pay_cents` is then that price, and `price_cents` stays the regular one.
    matched_store_name: str | None = None

    # Drawing taken from a store flyer. None: the page draws a generic one.
    art_url: str | None = None
    reference: FlyerReference | None = None


class ReasonCode(str, Enum):
    ALL_WORDS = "all_words"
    SYNONYM = "synonym"
    CATEGORY = "category"
    CLOSE_SPELLING = "close_spelling"
    IN_PLAN = "in_plan"
    LOWEST_PRICE = "lowest_price"
    BELOW_AMOUNT = "below_amount"


class Reason(_Fact):
    code: ReasonCode
    # LOWEST_PRICE: how many stores sell this same product.
    count: int | None = None


class Match(_Fact):
    """Section A: a validated answer to one request."""

    request: ProductRequest
    request_index: int
    offer: OfferCard
    main: bool = Field(description="The first choice for this request.")
    reasons: list[Reason]


# ============================================================
# COMPARISONS AND ALTERNATIVES
# ============================================================

class Basis(str, Enum):
    """What the two prices of a comparison measure."""

    # Same package: the difference is money at the till.
    PACKAGE = "package"

    # Sold by weight, for the requested weight: an estimate.
    REQUESTED_WEIGHT = "requested_weight"

    # Price per lb, kg, L or unit.
    PER_UNIT = "per_unit"


class Comparison(_Fact):
    """Section B: the same product, in the same size, in several stores."""

    request_index: int
    request_name: str
    basis: Basis
    unit: str | None = Field(description="Unit of the prices, for PER_UNIT.")

    # Every store that sells it, cheapest first, one offer per store.
    offers: list[OfferCard] = Field(min_length=2)
    prices_cents: list[int] = Field(min_length=2)

    # Position of the offer compared with the cheapest one.
    against: int = Field(ge=1)
    against_in_plan: bool = Field(
        description="The plan uses the dearer store, to respect its limits."
    )
    price_matched: bool = Field(
        default=False,
        description="That dearer store sells it at the lowest price, by matching.",
    )
    saving_cents: int = Field(gt=0)
    saving_percent: int


class AlternativeKind(str, Enum):
    # Validated for the request, and cheaper per kg, L or unit.
    BETTER_VALUE = "better_value"

    # The requested brand or size does not exist: found without it.
    CONSTRAINT_RELAXED = "constraint_relaxed"

    # Nothing passed the relevance check. Close, but another product.
    NEAR_MISS = "near_miss"


class Alternative(_Fact):
    """Section C: never a replacement, always a suggestion."""

    request: ProductRequest
    request_index: int
    kind: AlternativeKind
    offer: OfferCard

    # The first choice it is compared with, if there is one.
    instead_of: OfferCard | None
    different_brand: bool
    different_size: bool
    different_product: bool

    # Requirements the user stated and this offer does not respect.
    unmet: list[str] = Field(
        default_factory=list, description="product, brand, size or amount"
    )

    @property
    def meets_request(self) -> bool:
        return not self.unmet


class Unavailable(_Fact):
    """A request without any validated offer."""

    request: ProductRequest
    request_index: int
    status: str
    suggested_brands: list[str] = Field(default_factory=list)


# ============================================================
# STRATEGY
# ============================================================

class PlanLine(_Fact):
    request_name: str
    offer: OfferCard


class StorePlan(_Fact):
    store: Store
    store_name: str
    lines: list[PlanLine]
    subtotal_cents: int


class SingleStore(_Fact):
    """What the same requests would cost in this store alone."""

    store: Store
    store_name: str
    total_cents: int | None
    missing: list[str] = Field(default_factory=list)


class Strategy(_Fact):
    """Section D, taken from the CP-SAT result."""

    stores: list[StorePlan]
    total_cents: int
    estimated: bool
    proven_cheapest: bool
    max_stores: int
    budget_cents: int | None

    # Requests the plan does not include yet.
    left_out: list[str]

    # The same products at their next cheapest store, minus the plan.
    # An estimate: only the store can confirm a price.
    saving_cents: int
    saving_lines: int = Field(description="Products that could be compared.")

    single_stores: list[SingleStore]


class PersonalFlyer(_Fact):
    matches: list[Match] = Field(default_factory=list)
    comparisons: list[Comparison] = Field(default_factory=list)
    alternatives: list[Alternative] = Field(default_factory=list)
    unavailable: list[Unavailable] = Field(default_factory=list)
    strategy: Strategy | None = None
