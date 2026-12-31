"""
The retrieval contract and the machinery every variant shares.

What lives here
---------------
* `Retriever` — the protocol the pipeline depends on.
* `RetrievalConfig` — every tunable knob, in one place, loggable to
  MLflow through `as_params()`. No retrieval threshold may be a literal
  buried in a function body.
* `ScoredMatch` / `apply_constraints` — the shared tail of R2 and R3:
  take the name matches a variant produced, run them through the frozen
  `ProductSearch`'s own store / brand / size enforcement, rank, dedupe,
  limit, and build a validated `RetrievalResult`.

Why the constraint tail is shared
---------------------------------
Only *name matching* differs between R1, R2 and R3. Brand resolution,
brand filtering, size matching and the status precedence they produce
(`BRAND_NOT_FOUND`, `BRAND_CONFIRMATION_REQUIRED`, `CONSTRAINT_MISMATCH`)
are user-visible contract, already implemented and already tested in
`ProductSearch`. Reimplementing them would be the fastest way to make the
three retrievers disagree about something no experiment is measuring, so
this module calls the frozen implementation instead of copying it.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from src.alpha.schemas.schema_product import RawProduct
from src.alpha.schemas.schema_request import ProductRequest
from src.alpha.schemas.schema_retrieval import (
    MatchSource,
    RetrievalResult,
    RetrievedOffer,
    RetrieverName,
    offer_id_for,
)
from src.alpha.schemas.schema_search import SearchStatus
from src.alpha.schemas.schema_store import Store
from src.alpha.tools.search import ProductSearch


# ============================================================
# 1. CONFIGURATION
# ============================================================

#: Default embedding model. Multilingual, French-capable, 768 dimensions.
DEFAULT_EMBEDDING_MODEL = "google/text-multilingual-embedding-002"

DEFAULT_EMBEDDING_ENDPOINT = "https://ai-gateway.vercel.sh/v1/embeddings"


@dataclass
class RetrievalConfig:
    """
    Every retrieval knob, with a defensible default.

    The defaults were chosen from the mechanism each knob controls, not
    by sweeping them against the labelled set:

    * `min_token_coverage = 0.5` — a query must share at least half of
      its content tokens with a product name. For the two-token queries
      this corpus is full of ("blanc de poulet") that means one shared
      noun is enough to become a candidate; the semantic filter is what
      rejects the wrong cut.
    * `allow_partial_on_hypernym = False` — a category variant is
      already a widening of the query. Letting it *also* match partially
      widens twice and admits products sharing no token with anything the
      user said: widening `viande hachée` to `poulet haché` and then
      accepting a half-match pulls in every chicken product in the
      catalogue. Members must therefore be matched in full. Synonym
      variants are exempt: equivalence is not a widening.
    * `fuzzy_token_cutoff = 0.82` — `SequenceMatcher` territory where a
      one-character typo in a 6-10 letter French noun still matches but
      distinct words do not. Deliberately stricter than the 0.8 the
      frozen brand matcher uses, because a brand mistake is recoverable
      (the user is asked to confirm) and a token mistake is silent.
    * `embedding_min_similarity = 0.55` — cosine floor under which the
      multilingual model's neighbours stop being groceries of the same
      kind. Embedding candidates are additive, so this trades candidate
      count, not correctness.
    """

    # ---- Candidate budget ----
    max_candidates: int | None = 60

    # ---- R2 lexical ----
    use_lexicon: bool = True
    lexicon_path: Path | None = None
    min_token_coverage: float = 0.5
    allow_partial_on_hypernym: bool = False
    max_query_variants: int = 64
    enable_fuzzy: bool = True
    fuzzy_token_cutoff: float = 0.82
    max_fuzzy_tokens: int = 1

    # ---- Score weights (ranking only; never gate a candidate) ----
    score_exact: float = 1.0
    score_synonym: float = 0.9
    score_hypernym: float = 0.8
    score_partial_floor: float = 0.3
    score_partial_span: float = 0.4
    score_fuzzy_weight: float = 0.6

    # ---- R3 hybrid ----
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    embedding_endpoint: str = DEFAULT_EMBEDDING_ENDPOINT
    embedding_top_k: int = 25
    embedding_min_similarity: float = 0.55
    embedding_batch_size: int = 32
    embedding_timeout_s: float = 60.0
    cache_dir: Path | None = None

    # ---- Free-form notes, logged as-is ----
    notes: dict[str, Any] = field(default_factory=dict)

    def as_params(self) -> dict[str, Any]:
        """
        Flatten into MLflow-loggable scalars.

        Paths become strings, `None` becomes the literal "none" (MLflow
        stringifies params anyway and a missing key is harder to compare
        across runs than an explicit one), and `notes` is expanded into
        `note.<key>` entries.
        """

        params: dict[str, Any] = {}

        for descriptor in fields(self):

            if descriptor.name == "notes":
                continue

            value = getattr(self, descriptor.name)

            if value is None:
                params[descriptor.name] = "none"
            elif isinstance(value, Path):
                params[descriptor.name] = str(value)
            else:
                params[descriptor.name] = value

        for key, value in self.notes.items():
            params[f"note.{key}"] = value

        return params


# ============================================================
# 2. THE PROTOCOL
# ============================================================

@runtime_checkable
class Retriever(Protocol):
    """Anything that can turn a request into ranked candidate offers."""

    name: RetrieverName

    def retrieve(
        self,
        request: ProductRequest,
        allowed_stores: list[Store] | None = None,
    ) -> RetrievalResult:
        ...


# ============================================================
# 3. SHARED RANKING AND CONSTRAINT ENFORCEMENT
# ============================================================

@dataclass
class ScoredMatch:
    """One (store, product) pair a name matcher accepted."""

    store: Store
    product: RawProduct
    score: float
    sources: set[MatchSource]

    @property
    def offer_id(self) -> str:
        return offer_id_for(self.store, self.product)


def merge_matches(
    *groups: list[ScoredMatch],
) -> list[ScoredMatch]:
    """
    Union several candidate groups on `offer_id`.

    Deduplication happens on `offer_id` and nothing else. Two stores
    selling the identical product name stay two candidates: they carry
    two prices and the CP-SAT optimizer downstream needs both. When the
    same offer arrives twice, the higher score wins and the match
    sources are unioned, so a candidate found both lexically and by
    embedding is labelled with both.
    """

    merged: dict[str, ScoredMatch] = {}

    for group in groups:
        for match in group:

            existing = merged.get(match.offer_id)

            if existing is None:
                merged[match.offer_id] = ScoredMatch(
                    store=match.store,
                    product=match.product,
                    score=match.score,
                    sources=set(match.sources),
                )
                continue

            existing.score = max(existing.score, match.score)
            existing.sources |= match.sources

    return list(merged.values())


def rank_matches(matches: list[ScoredMatch]) -> list[ScoredMatch]:
    """
    Order candidates reproducibly: score desc, then store, name, id.

    The tiebreakers matter more than they look. Catalogue iteration
    order, dict ordering and set iteration all leak into candidate order
    otherwise, and an MLflow artifact that reorders between runs cannot
    be diffed.
    """

    return sorted(
        matches,
        key=lambda match: (
            -match.score,
            match.store.value,
            match.product.name,
            match.offer_id,
        ),
    )


def apply_constraints(
    *,
    retriever: RetrieverName,
    request: ProductRequest,
    name_matches: list[ScoredMatch],
    search: ProductSearch,
    allowed_stores: list[Store] | None,
    max_candidates: int | None,
    latency_s: float | None = None,
) -> RetrievalResult:
    """
    Run name matches through the frozen constraint pipeline.

    The step order, the statuses and their precedence reproduce
    `ProductSearch.search` exactly — store restriction before brand
    resolution, brand resolution before brand filtering, size last — and
    the brand and size predicates are the frozen object's own methods,
    not copies. A retriever may widen *what is a candidate*; it may not
    weaken what the user explicitly asked for.
    """

    # ---- Step 1: anything matched the name at all? ----

    if not name_matches:
        return RetrievalResult(
            retriever=retriever,
            status=SearchStatus.PRODUCT_NOT_FOUND,
            request=request,
            reason="No products match the requested name.",
            latency_s=latency_s,
        )

    # ---- Step 2: store restriction. ----

    matches = [
        match
        for match in name_matches
        if allowed_stores is None or match.store in allowed_stores
    ]

    if not matches:
        return RetrievalResult(
            retriever=retriever,
            status=SearchStatus.CONSTRAINT_MISMATCH,
            request=request,
            reason="The product exists, but not in the allowed stores.",
            latency_s=latency_s,
        )

    # ---- Step 3: brand resolution. ----

    resolved_brands: set[str] | None = None

    if request.brand is not None:

        exact_brands, suggested_brands = search._resolve_brand(request.brand)

        if exact_brands:
            resolved_brands = exact_brands

        elif suggested_brands:
            return RetrievalResult(
                retriever=retriever,
                status=SearchStatus.BRAND_CONFIRMATION_REQUIRED,
                request=request,
                suggested_brands=suggested_brands,
                reason="The requested brand could not be identified exactly.",
                latency_s=latency_s,
            )

        else:
            return RetrievalResult(
                retriever=retriever,
                status=SearchStatus.BRAND_NOT_FOUND,
                request=request,
                reason="Unknown requested brand.",
                latency_s=latency_s,
            )

    # ---- Step 4: brand restriction. ----

    matches = [
        match
        for match in matches
        if search._matches_brand(resolved_brands, match.product.brand)
    ]

    if not matches:
        return RetrievalResult(
            retriever=retriever,
            status=SearchStatus.CONSTRAINT_MISMATCH,
            request=request,
            reason=(
                "The product exists, but not with the requested "
                "brand in the allowed stores."
            ),
            latency_s=latency_s,
        )

    # ---- Step 5: package-size restriction. ----

    matches = [
        match
        for match in matches
        if search._matches_size(request.size, match.product.unit)
    ]

    if not matches:
        return RetrievalResult(
            retriever=retriever,
            status=SearchStatus.CONSTRAINT_MISMATCH,
            request=request,
            reason=(
                "The product exists, but the requested package size "
                "is unavailable under the current brand and store "
                "restrictions."
            ),
            latency_s=latency_s,
        )

    # ---- Step 6: rank, limit, build. ----

    ranked = rank_matches(matches)

    truncated = max_candidates is not None and len(ranked) > max_candidates

    if truncated:
        ranked = ranked[:max_candidates]

    return RetrievalResult(
        retriever=retriever,
        status=SearchStatus.FOUND,
        request=request,
        offers=[
            RetrievedOffer.build(
                store=match.store,
                product=match.product,
                score=match.score,
                sources=sorted(match.sources, key=lambda source: source.value),
            )
            for match in ranked
        ],
        truncated=truncated,
        latency_s=latency_s,
    )
