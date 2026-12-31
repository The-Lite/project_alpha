"""
Retrieval + semantic filtering, wired into one production entry point.

This is the integrated component this milestone delivers. It accepts the
existing `ProductRequest` plus the catalogue context, and returns
validated, relevant product offers ready for downstream basket
optimization. It stops there: no optimizer, no pricing decision, no
store selection.

    request  ->  retrieve  ->  semantically filter  ->  validated offers

Two boundaries are load-bearing.

1. **Retrieval decides plausibility; the filter decides meaning.**
   Retrieval deliberately recalls `lait au chocolat` for `lait` and
   `soupe au poulet` for `poulet`. Rejecting them is the filter's job,
   and `PipelineResult` keeps both populations so an evaluation can
   attribute a loss to the right stage.

2. **A classification failure is not a rejection.** When the semantic
   stage cannot produce a validated answer, `offers` is empty and
   `semantic_outcome` says why. The caller — never this module —
   decides whether to fall back to the unfiltered candidates, ask the
   user, or abort. `fallback_offers` is offered explicitly for that
   choice and is never silently substituted.

`RetrievalPipeline` never constructs a provider client and never reads
a credential: it is given a built retriever and, optionally, a built
`SemanticFilterService`. `build_default_pipeline()` is the one place
that assembles the selected configuration (R2 + Claude Haiku + the
pinned registry prompt).

    pipeline = build_default_pipeline()
    results = pipeline.run_basket(basket)
"""

import time

from dataclasses import dataclass, field
from typing import Any

from src.alpha.schemas.schema_request import BasketRequest, ProductRequest
from src.alpha.schemas.schema_retrieval import (
    RetrievedOffer,
    RetrieverName,
)
from src.alpha.schemas.schema_search import SearchStatus
from src.alpha.schemas.schema_store import Store
from src.alpha.tools.catalog import ProductCatalog
from src.alpha.tools.retrieval import DEFAULT_RETRIEVER, build_retriever
from src.alpha.tools.retrieval.base import Retriever
from src.alpha.tools.semantic_filter import (
    PROVIDER_CLAUDE,
    REPO_ROOT,
    SemanticFilterReport,
    SemanticFilterService,
    SemanticModelConfig,
    SemanticOutcome,
    build_semantic_service,
    load_registered_prompt,
    mlflow_store_uri,
)

DEFAULT_CATALOG_DIR = REPO_ROOT / "Project_Alpha_Products_V3"


# ============================================================
# RESULT
# ============================================================

@dataclass
class PipelineResult:
    """
    What one request produced, stage by stage.

    `offers` is the deliverable: offers that were retrieved AND passed a
    validated semantic classification. Everything else is there so a
    failure can be attributed rather than guessed at.
    """

    request: ProductRequest

    retriever: RetrieverName

    status: SearchStatus

    # Validated, relevant offers. Empty when retrieval found nothing or
    # when semantic filtering did not succeed.
    offers: list[RetrievedOffer] = field(default_factory=list)

    # Everything retrieval proposed, before semantic filtering.
    retrieved_offers: list[RetrievedOffer] = field(default_factory=list)

    # Offers retrieval proposed and the filter rejected. Populated only
    # on a successful classification, so a rejection is always a real
    # model decision and never an unanswered call.
    rejected_offers: list[RetrievedOffer] = field(default_factory=list)

    semantic_outcome: SemanticOutcome = SemanticOutcome.SKIPPED

    semantic_error: str | None = None

    semantic_attempts: int = 0

    semantic_metadata: Any | None = None

    suggested_brands: list[str] = field(default_factory=list)

    reason: str | None = None

    retrieval_latency_s: float | None = None

    semantic_latency_s: float | None = None

    truncated: bool = False

    # --------------------------------------------------------
    # Views
    # --------------------------------------------------------

    @property
    def succeeded(self) -> bool:
        """Whether the request produced trustworthy, filtered offers."""

        return (
            self.status is SearchStatus.FOUND
            and self.semantic_outcome is SemanticOutcome.SUCCESS
        )

    @property
    def semantic_failed(self) -> bool:
        """
        Whether retrieval worked but the semantic stage could not answer.

        The one case where `offers` being empty does NOT mean "nothing
        relevant exists". The caller must branch on this before telling
        a user a product is unavailable.
        """

        return self.status is SearchStatus.FOUND and self.semantic_outcome in (
            SemanticOutcome.INVALID_OUTPUT,
            SemanticOutcome.API_FAILURE,
        )

    @property
    def fallback_offers(self) -> list[RetrievedOffer]:
        """
        The unfiltered candidates, for a caller that chooses to degrade.

        Explicitly opt-in. These offers have NOT passed semantic
        filtering, so using them trades precision for availability. The
        pipeline never makes that trade on the caller's behalf.
        """

        if not self.semantic_failed:
            return []

        return list(self.retrieved_offers)

    @property
    def total_latency_s(self) -> float | None:
        """End-to-end wall clock, when both stages were measured."""

        if self.retrieval_latency_s is None:
            return None

        return self.retrieval_latency_s + (self.semantic_latency_s or 0.0)

    def offers_by_store(self) -> dict[Store, list[RetrievedOffer]]:
        """
        Group the validated offers by store, preserving every price.

        Equivalent products in different stores stay separate: the
        CP-SAT optimizer compares their prices.
        """

        grouped: dict[Store, list[RetrievedOffer]] = {}

        for offer in self.offers:
            grouped.setdefault(offer.store, []).append(offer)

        return grouped

    def as_params(self) -> dict[str, Any]:
        """Flat, loggable summary of one request's journey."""

        return {
            "retriever": self.retriever.value,
            "status": self.status.value,
            "retrieved_count": len(self.retrieved_offers),
            "accepted_count": len(self.offers),
            "rejected_count": len(self.rejected_offers),
            "semantic_outcome": self.semantic_outcome.value,
            "semantic_attempts": self.semantic_attempts,
            "retrieval_latency_s": self.retrieval_latency_s,
            "semantic_latency_s": self.semantic_latency_s,
            "truncated": self.truncated,
        }


# ============================================================
# PIPELINE
# ============================================================

class RetrievalPipeline:
    """
    Retrieve candidate offers, then keep the semantically relevant ones.

    Construct it with any `Retriever` (R1, R2 or R3) and any
    `SemanticFilterService`. Passing `semantic=None` runs retrieval
    only, which is how the retrieval-only experiment measures a
    retriever without paying for a model call.
    """

    def __init__(
        self,
        retriever: Retriever,
        semantic: SemanticFilterService | None = None,
    ) -> None:
        self.retriever = retriever
        self.semantic = semantic

    # --------------------------------------------------------

    def run(
        self,
        request: ProductRequest,
        allowed_stores: list[Store] | None = None,
    ) -> PipelineResult:
        """
        Execute both stages for one product request.

        The semantic query is the user's own words (`request.name`), not
        an expanded or normalized form: the filter must judge what the
        shopper asked for, not what retrieval guessed they meant.
        """

        return self.filter(self.retrieve(request, allowed_stores))

    # --------------------------------------------------------

    def retrieve(
        self,
        request: ProductRequest,
        allowed_stores: list[Store] | None = None,
    ) -> PipelineResult:
        """
        First stage only: find the candidates, without any model call.

        `offers` stays empty until `filter()` has validated them.
        """

        started_at = time.perf_counter()

        retrieval = self.retriever.retrieve(
            request,
            allowed_stores=allowed_stores,
        )

        retrieval_latency_s = (
            retrieval.latency_s
            if retrieval.latency_s is not None
            else time.perf_counter() - started_at
        )

        return PipelineResult(
            request=request,
            retriever=retrieval.retriever,
            status=retrieval.status,
            retrieved_offers=list(retrieval.offers),
            suggested_brands=list(retrieval.suggested_brands),
            reason=retrieval.reason,
            retrieval_latency_s=retrieval_latency_s,
            truncated=retrieval.truncated,
        )

    # --------------------------------------------------------

    def filter(self, result: PipelineResult) -> PipelineResult:
        """Second stage only: classify what `retrieve()` found."""

        # Retrieval found nothing, or a constraint excluded everything.
        # There is nothing to classify and nothing to report as
        # irrelevant: the request simply has no candidate.
        if result.status is not SearchStatus.FOUND:
            return result

        # Retrieval-only mode: every candidate passes through
        # unfiltered, and the outcome says plainly that no semantic
        # judgement was made.
        if self.semantic is None:
            result.offers = list(result.retrieved_offers)
            result.semantic_outcome = SemanticOutcome.SKIPPED
            result.semantic_error = "No semantic filter configured."
            return result

        return self._apply_semantic_filter(result)

    # --------------------------------------------------------

    def run_basket(self, basket: BasketRequest) -> list[PipelineResult]:
        """
        Run every requested product, in request order.

        `results[i]` always answers `basket.products[i]`: a product with
        no candidate, or whose classification failed, keeps its place
        and its explicit status. Check `succeeded` on each result before
        optimizing. Budget and maximum stores belong to the optimizer.
        """

        results: list[PipelineResult] = []

        for product in basket.products:
            results.append(
                self.run(product, allowed_stores=basket.allowed_stores)
            )

        return results

    # --------------------------------------------------------

    def _apply_semantic_filter(
        self,
        result: PipelineResult,
    ) -> PipelineResult:
        """Classify the retrieved offers and record what came back."""

        assert self.semantic is not None

        started_at = time.perf_counter()

        report: SemanticFilterReport[RetrievedOffer] = (
            self.semantic.filter_offers(
                query=result.request.name,
                offers=result.retrieved_offers,
                get_name=lambda offer: offer.product.name,
            )
        )

        result.semantic_latency_s = time.perf_counter() - started_at
        result.semantic_outcome = report.outcome
        result.semantic_error = report.error
        result.semantic_attempts = report.attempts
        result.semantic_metadata = report.metadata

        # `SemanticFilterReport` guarantees empty offers unless the
        # outcome is SUCCESS, so this branch is the only one that may
        # hand anything downstream.
        if report.outcome is not SemanticOutcome.SUCCESS:
            return result

        accepted_ids = {offer.offer_id for offer in report.offers}

        result.offers = [
            offer
            for offer in result.retrieved_offers
            if offer.offer_id in accepted_ids
        ]

        result.rejected_offers = [
            offer
            for offer in result.retrieved_offers
            if offer.offer_id not in accepted_ids
        ]

        return result


# ============================================================
# DEFAULT CONFIGURATION
# ============================================================

def build_default_pipeline(
    catalog: ProductCatalog | None = None,
) -> RetrievalPipeline:
    """
    Build the selected pipeline: R2, Claude Haiku and Prompt V2.

    Without a catalogue, the project's JSON catalogues are loaded. The
    prompt comes from the MLflow Prompt Registry at its pinned version.

    Raises:
        PromptRegistryError: that prompt version is unavailable.
        CredentialsError: no gateway credential is configured.
    """

    _load_environment()

    if catalog is None:
        catalog = ProductCatalog(DEFAULT_CATALOG_DIR)
        catalog.load()

    prompt = load_registered_prompt()

    # `model` is left unset: the Claude adapter's default is Haiku.
    config = SemanticModelConfig(
        provider=PROVIDER_CLAUDE,
        prompt_version=str(prompt.version),
        prompt_uri=prompt.uri,
    )

    return RetrievalPipeline(
        retriever=build_retriever(DEFAULT_RETRIEVER, catalog),
        semantic=build_semantic_service(config, prompt_text=prompt.text),
    )


def _load_environment() -> None:
    """Read `.env` and point MLflow traces at the project's store."""

    from dotenv import load_dotenv

    # Variables already set in the environment win over the file.
    load_dotenv(REPO_ROOT / ".env")

    import mlflow

    # Respect a caller that already chose a store. Otherwise MLflow
    # would create a stray mlflow.db in the current directory.
    if not mlflow.is_tracking_uri_set():
        mlflow.set_tracking_uri(mlflow_store_uri())
