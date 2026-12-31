"""
R1 — the frozen deterministic baseline.

This retriever adds nothing. It calls `ProductSearch.search()` and
re-expresses the `SearchResult` it gets back as a `RetrievalResult`, so
that the experiment harness can treat the historical baseline and the new
variants through one interface.

The guarantee this file exists to provide: for any request and any store
restriction, the candidate *set* R1 returns is exactly the set
`ProductSearch.search()` returns — same products, same stores, same
status, same reason, same suggested brands. Ordering is normalised
(score, store, name, offer_id) because `SearchResult.matches` is a dict
of lists with no defined order, but no product is ever added or dropped.
Nothing in `text.py` or the lexicon is imported here; R2 and R3 cannot
move the baseline.

Scores are all 1.0: every R1 match is a full token-subset match by
construction, and `MatchSource.EXACT_TOKEN` is the only source it can
report.
"""

from __future__ import annotations

import time

from src.alpha.schemas.schema_request import ProductRequest
from src.alpha.schemas.schema_retrieval import (
    MatchSource,
    RetrievalResult,
    RetrievedOffer,
    RetrieverName,
)
from src.alpha.schemas.schema_search import SearchStatus
from src.alpha.schemas.schema_store import Store
from src.alpha.tools.catalog import ProductCatalog
from src.alpha.tools.retrieval.base import (
    RetrievalConfig,
    ScoredMatch,
    rank_matches,
)
from src.alpha.tools.search import ProductSearch


class DeterministicRetriever:
    """Adapter over the frozen `ProductSearch`."""

    name = RetrieverName.R1_DETERMINISTIC

    def __init__(
        self,
        catalog: ProductCatalog,
        config: RetrievalConfig | None = None,
        search: ProductSearch | None = None,
    ) -> None:

        self._catalog = catalog
        self._config = config or RetrievalConfig()
        self._search = search or ProductSearch(catalog)

    # --------------------------------------------------------

    @property
    def config(self) -> RetrievalConfig:
        return self._config

    @property
    def search(self) -> ProductSearch:
        """The frozen engine, shared with the other retrievers."""

        return self._search

    # --------------------------------------------------------

    def retrieve(
        self,
        request: ProductRequest,
        allowed_stores: list[Store] | None = None,
    ) -> RetrievalResult:
        """Delegate to `ProductSearch`, then adapt the result."""

        started = time.perf_counter()

        result = self._search.search(request, allowed_stores)

        elapsed = time.perf_counter() - started

        if result.status is not SearchStatus.FOUND:
            return RetrievalResult(
                retriever=self.name,
                status=result.status,
                request=result.request,
                suggested_brands=list(result.suggested_brands),
                reason=result.reason,
                latency_s=elapsed,
            )

        matches = [
            ScoredMatch(
                store=store,
                product=product,
                score=self._config.score_exact,
                sources={MatchSource.EXACT_TOKEN},
            )
            for store, products in result.matches.items()
            for product in products
        ]

        ranked = rank_matches(matches)

        # R1 is the reproducibility anchor: it reports every candidate the
        # frozen engine found. A candidate budget would make the baseline
        # a function of configuration, which is exactly what it must not
        # be, so `max_candidates` is intentionally not applied here.

        return RetrievalResult(
            retriever=self.name,
            status=SearchStatus.FOUND,
            request=result.request,
            offers=[
                RetrievedOffer.build(
                    store=match.store,
                    product=match.product,
                    score=match.score,
                    sources=[MatchSource.EXACT_TOKEN],
                )
                for match in ranked
            ],
            suggested_brands=list(result.suggested_brands),
            reason=result.reason,
            truncated=False,
            latency_s=elapsed,
        )
