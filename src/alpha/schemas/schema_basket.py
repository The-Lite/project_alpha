"""
Typed output of the basket optimizer.

The input side already exists: `BasketRequest` says what the shopper
wants and `RetrievedOffer` is one priced product in one store. This
module only adds the answer.

All amounts are integer cents. Products are identified by their position
in `BasketRequest.products`, not by name, so asking twice for "lait"
gives two separate lines.
"""

from enum import Enum

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.alpha.schemas.schema_request import NonNegativeCents, ProductRequest
from src.alpha.schemas.schema_retrieval import RetrievedOffer
from src.alpha.schemas.schema_store import Store


class OptimizationStatus(str, Enum):
    """How the optimization ended."""

    # The cheapest possible basket, proven by the solver.
    OPTIMAL = "optimal"

    # A valid basket, but time ran out before proving it is the cheapest.
    FEASIBLE = "feasible"

    # Every product has offers, but no combination respects all limits.
    INFEASIBLE = "infeasible"

    # At least one product has no usable offer, so nothing was solved.
    MISSING_CANDIDATES = "missing_candidates"

    # The inputs are inconsistent or ask for something unsupported.
    INVALID_INPUT = "invalid_input"

    # The solver stopped without an answer. This is NOT "infeasible".
    SOLVER_FAILURE = "solver_failure"


class MissingReason(str, Enum):
    """Why a requested product has no usable offer."""

    # Upstream looked and found nothing relevant.
    NO_CANDIDATES = "no_candidates"

    # Offers exist, but none respects the brand, size or allowed stores.
    CONSTRAINTS_NOT_MET = "constraints_not_met"

    # Offers were retrieved, but semantic filtering failed or was skipped.
    # The product may well be available: nobody has checked yet.
    NOT_VALIDATED = "not_validated"

    # Sold by weight only, and the user gave no weight: no price to compute.
    WEIGHT_NEEDED = "weight_needed"


class MissingProduct(BaseModel):
    """One requested product that could not enter the optimization."""

    model_config = ConfigDict(extra="forbid")

    product_index: int = Field(ge=0)
    request: ProductRequest
    reason: MissingReason
    message: str


class SelectedOffer(BaseModel):
    """The offer chosen for one requested product."""

    model_config = ConfigDict(extra="forbid")

    product_index: int = Field(ge=0)
    request: ProductRequest
    offer: RetrievedOffer
    price_cents: NonNegativeCents

    # True when the price was calculated from a price per lb or kg.
    estimated: bool = False

    # The competitor's offer whose price is paid here, with price matching.
    # `offer` stays the one to pick up, at its own regular price.
    matched_offer: RetrievedOffer | None = None

    @property
    def store(self) -> Store:
        return self.offer.store


class BasketResult(BaseModel):
    """The optimizer's complete answer for one basket."""

    model_config = ConfigDict(extra="forbid")

    status: OptimizationStatus

    message: str = Field(description="Plain explanation of the status.")

    selected_offers: list[SelectedOffer] = Field(
        default_factory=list,
        description="One line per requested product, in request order.",
    )

    selected_stores: list[Store] = Field(default_factory=list)

    total_cents: NonNegativeCents | None = Field(
        default=None,
        description="Basket cost. Null when there is no basket.",
    )

    remaining_budget_cents: NonNegativeCents | None = Field(
        default=None,
        description="Budget minus total. Null without a budget or a basket.",
    )

    missing_products: list[MissingProduct] = Field(default_factory=list)

    @property
    def has_basket(self) -> bool:
        """Whether a complete, valid basket was found."""

        return self.status in (
            OptimizationStatus.OPTIMAL,
            OptimizationStatus.FEASIBLE,
        )

    @property
    def is_estimated(self) -> bool:
        """Whether the total contains at least one estimated price."""

        return any(line.estimated for line in self.selected_offers)

    @property
    def store_count(self) -> int:
        """Number of stores the shopper has to visit."""

        return len(self.selected_stores)

    @model_validator(mode="after")
    def _basket_matches_status(self):
        # A failed status must never carry a partial basket, and a
        # successful one must never lack its content.
        if self.has_basket != bool(self.selected_offers):
            raise ValueError("Only a solved basket may carry selected offers.")

        if self.has_basket != (self.total_cents is not None):
            raise ValueError("Only a solved basket may carry a total.")

        return self
