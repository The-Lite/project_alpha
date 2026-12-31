"""
Typed retrieval contracts.

Retrieval answers one question: *which catalogue offers could
plausibly satisfy this request?* It never decides whether an offer
actually means what the user asked for — that is the semantic
filter's job (`src/alpha/tools/semantic_filter.py`).

Three rules shape this module.

1. One offer is one (store, product) pair. Two stores selling the
   same product name are two offers with two prices, and they are
   never merged: the downstream CP-SAT optimizer needs both.
2. `offer_id` is a stable content hash. The same catalogue always
   produces the same identifier, across processes and runs, so a
   retrieval artifact logged last week still joins today's run.
3. `RetrievalResult` is a superset of the existing `SearchResult`,
   not a replacement. `as_search_result()` bridges back to the
   original contract, so the deterministic baseline and every
   existing consumer keep working unchanged.
"""

import hashlib

from decimal import Decimal
from enum import Enum

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.alpha.schemas.schema_product import RawProduct
from src.alpha.schemas.schema_request import ProductRequest
from src.alpha.schemas.schema_search import SearchResult, SearchStatus
from src.alpha.schemas.schema_store import Store


# ============================================================
# 1. RETRIEVER IDENTIFIERS
# ============================================================

class RetrieverName(str, Enum):
    """The retrieval variants compared in the experiments."""

    R1_DETERMINISTIC = "R1_deterministic"
    R2_LEXICAL = "R2_lexical"
    R3_HYBRID = "R3_hybrid"


class MatchSource(str, Enum):
    """Why a retriever kept an offer. One offer can have several."""

    # Every requested token is present in the product name.
    EXACT_TOKEN = "exact_token"

    # Matched after expanding the query with the fr-CA lexicon.
    SYNONYM = "synonym"

    # Matched after expanding a category term to its members.
    HYPERNYM = "hypernym"

    # Matched by approximate token similarity (typo tolerance).
    FUZZY = "fuzzy"

    # Matched by embedding similarity.
    EMBEDDING = "embedding"


# ============================================================
# 2. STABLE OFFER IDENTITY
# ============================================================

def canonical_price(price: Decimal) -> str:
    """
    Render a price so that equal values always render identically.

    `Decimal("3.4")` and `Decimal("3.40")` are numerically equal but
    format differently, which would give one offer two identifiers
    the day a catalogue file is rewritten with a different decimal
    scale. Trailing zeros are therefore stripped, and an integral
    value is kept in plain notation rather than `normalize()`'s
    exponent form (`Decimal("100").normalize()` is `1E+2`).
    """

    normalized = price.normalize()

    if normalized == normalized.to_integral_value():
        normalized = normalized.quantize(Decimal(1))

    return f"{normalized:f}"


def offer_id_for(
    store: Store,
    product: RawProduct,
) -> str:
    """
    Build a stable, store-scoped identifier for one catalogue offer.

    The hash covers everything that distinguishes an offer inside a
    store: name, brand, unit and price. The store prefix stays
    readable so an artifact row can be understood without a join.

    Stability matters more than brevity here: the identifier is
    written into MLflow artifacts and compared across runs, so it
    must not depend on list order, dict order, process state or the
    decimal scale a price happens to be written with.
    """

    payload = "|".join(
        (
            product.name,
            product.brand or "",
            product.unit or "",
            canonical_price(product.price),
        )
    )

    digest = hashlib.sha1(
        payload.encode("utf-8"),
        usedforsecurity=False,
    ).hexdigest()

    return f"{store.value}#{digest[:12]}"


# ============================================================
# 3. ONE RETRIEVED OFFER
# ============================================================

class RetrievedOffer(BaseModel):
    """One catalogue product, in one store, kept by a retriever."""

    model_config = ConfigDict(extra="forbid")

    offer_id: str = Field(
        min_length=1,
        description="Stable content hash of the (store, product) pair.",
    )

    store: Store

    product: RawProduct

    score: float = Field(
        ge=0.0,
        description=(
            "Retriever confidence, comparable only within one "
            "retriever. 1.0 means an exact lexical match."
        ),
    )

    sources: list[MatchSource] = Field(
        min_length=1,
        description="Why this offer was kept. Sorted, deduplicated.",
    )

    @model_validator(mode="after")
    def _normalize_sources(self):
        unique = sorted({source.value for source in self.sources})
        object.__setattr__(
            self,
            "sources",
            [MatchSource(value) for value in unique],
        )
        return self

    @classmethod
    def build(
        cls,
        store: Store,
        product: RawProduct,
        score: float,
        sources: list[MatchSource],
    ) -> "RetrievedOffer":
        """Construct an offer with its identifier derived, not passed."""

        return cls(
            offer_id=offer_id_for(store, product),
            store=store,
            product=product,
            score=score,
            sources=sources,
        )


# ============================================================
# 4. A RETRIEVAL RESULT
# ============================================================

class RetrievalResult(BaseModel):
    """
    A retriever's complete answer for one product request.

    `offers` is ranked and deterministic: descending score, then
    store name, then product name, then `offer_id`. Two runs over
    the same catalogue produce byte-identical ordering.
    """

    model_config = ConfigDict(extra="forbid")

    retriever: RetrieverName

    status: SearchStatus

    request: ProductRequest

    offers: list[RetrievedOffer] = Field(
        default_factory=list,
        description="Ranked candidate offers, best first.",
    )

    suggested_brands: list[str] = Field(
        default_factory=list,
        description="Possible brand names requiring user confirmation.",
    )

    reason: str | None = Field(
        default=None,
        description="Why the retrieval could not be completed.",
    )

    truncated: bool = Field(
        default=False,
        description="Whether a configured candidate limit dropped offers.",
    )

    latency_s: float | None = Field(
        default=None,
        ge=0.0,
        description="Wall-clock retrieval time, when measured.",
    )

    @model_validator(mode="after")
    def _validate_offers(self):
        identifiers = [offer.offer_id for offer in self.offers]

        if len(identifiers) != len(set(identifiers)):
            raise ValueError("Duplicate offer IDs in a retrieval result.")

        if self.status is SearchStatus.FOUND and not self.offers:
            raise ValueError("A FOUND result must carry at least one offer.")

        if self.status is not SearchStatus.FOUND and self.offers:
            raise ValueError("Only a FOUND result may carry offers.")

        return self

    # --------------------------------------------------------
    # Views
    # --------------------------------------------------------

    @property
    def offer_ids(self) -> list[str]:
        """Ranked identifiers, for artifacts and set comparisons."""

        return [offer.offer_id for offer in self.offers]

    def matches_by_store(self) -> dict[Store, list[RawProduct]]:
        """Group the offers the way `SearchResult` expects them."""

        grouped: dict[Store, list[RawProduct]] = {}

        for offer in self.offers:
            grouped.setdefault(offer.store, []).append(offer.product)

        return grouped

    def as_search_result(self) -> SearchResult:
        """
        Project back onto the original `SearchResult` contract.

        Lets every existing consumer of `ProductSearch.search()`
        accept any retriever without a change.
        """

        return SearchResult(
            status=self.status,
            request=self.request,
            matches=self.matches_by_store(),
            suggested_brands=list(self.suggested_brands),
            reason=self.reason,
        )
