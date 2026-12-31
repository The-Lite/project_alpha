"""
R3 — hybrid lexical + embedding retrieval.

R2 can only recover a vocabulary gap that somebody wrote down. R3 adds a
second, complementary recall channel: the semantic neighbourhood of the
query in a multilingual embedding space, which needs no lexicon entry at
all. `brocoli` is near `chou-fleur` whether or not anyone curated that
pair.

Merging strategy
----------------
**Union, not re-ranking.** The lexical and embedding channels are run
independently over the same catalogue and their candidate sets are
unioned on `offer_id`:

* the mandate is recall, and an intersection or a weighted re-rank can
  only *remove* candidates a channel found;
* the two channels fail in uncorrelated ways — lexical misses unlisted
  vocabulary, embeddings miss exact lexical constraints like a package
  qualifier — so a union is exactly the shape that covers both;
* `apply_constraints` runs *after* the union, so widening the candidate
  set can never widen what the user explicitly constrained.

Scores are not comparable across channels, so they are not blended.
A lexical hit keeps its lexical score; an embedding-only hit is scored
`score_hypernym * cosine`, which places a strong embedding neighbour
below every full lexical match and above a weak partial one; an offer
found by both keeps the higher score and carries both match sources.
Deduplication is on `offer_id` alone — never across stores.

Resource profile (measured on this catalogue)
---------------------------------------------
* model `google/text-multilingual-embedding-002`, 768 dimensions
* ~140 distinct product names -> one (140, 768) float32 array, ~0.4 MB
* index build: one batched pass (`embedding_batch_size`, default 32),
  then cached to `runtime/cache/` and never recomputed
* per query: one embedding call for the query text plus an O(n*d) dot
  product. The HTTP round trip dominates; the arithmetic is negligible.

Failure behaviour
-----------------
The index is built eagerly in `__init__`. A missing credential or a dead
endpoint therefore raises `EmbeddingUnavailableError` out of
`build_retriever(...)`, before any query runs. R3 never degrades into
"lexical results labelled hybrid": an experiment either measures the real
hybrid retriever or reports R3 as blocked.
"""

from __future__ import annotations

import time

from src.alpha.schemas.schema_request import ProductRequest
from src.alpha.schemas.schema_retrieval import (
    MatchSource,
    RetrievalResult,
    RetrieverName,
)
from src.alpha.schemas.schema_store import Store
from src.alpha.tools.catalog import ProductCatalog
from src.alpha.tools.retrieval.base import (
    RetrievalConfig,
    ScoredMatch,
    apply_constraints,
    merge_matches,
)
from src.alpha.tools.retrieval.embeddings import (
    EmbeddingIndex,
    EmbeddingUnavailableError,
    GatewayEmbeddingClient,
)
from src.alpha.tools.retrieval.r2_lexical import LexicalRetriever
from src.alpha.tools.retrieval.text import Lexicon
from src.alpha.tools.search import ProductSearch


class HybridRetriever:
    """Lexical recall unioned with embedding recall."""

    name = RetrieverName.R3_HYBRID

    # ========================================================
    # 1. CONSTRUCTION — fails here, or not at all
    # ========================================================

    def __init__(
        self,
        catalog: ProductCatalog,
        config: RetrievalConfig | None = None,
        search: ProductSearch | None = None,
        lexicon: Lexicon | None = None,
        client: GatewayEmbeddingClient | None = None,
        index: EmbeddingIndex | None = None,
    ) -> None:

        self._catalog = catalog
        self._config = config or RetrievalConfig()
        self._search = search or ProductSearch(catalog)

        self._lexical = LexicalRetriever(
            catalog=catalog,
            config=self._config,
            search=self._search,
            lexicon=lexicon,
        )

        self._client = client or GatewayEmbeddingClient(
            model=self._config.embedding_model,
            endpoint=self._config.embedding_endpoint,
            batch_size=self._config.embedding_batch_size,
            timeout_s=self._config.embedding_timeout_s,
        )

        # name -> every offer that carries it. Built before the index so
        # that an embedding failure cannot leave a half-built retriever.
        self._offers_by_name: dict[str, list[tuple[Store, object]]] = {}

        for store in sorted(catalog.catalog, key=lambda item: item.value):
            for product in catalog.catalog[store]:
                self._offers_by_name.setdefault(product.name, []).append(
                    (store, product)
                )

        self._index = index or EmbeddingIndex.build(
            names=sorted(self._offers_by_name),
            client=self._client,
            cache_dir=self._config.cache_dir,
        )

    # --------------------------------------------------------

    @property
    def config(self) -> RetrievalConfig:
        return self._config

    @property
    def index(self) -> EmbeddingIndex:
        return self._index

    @property
    def lexical(self) -> LexicalRetriever:
        return self._lexical

    @property
    def search(self) -> ProductSearch:
        return self._search

    def index_params(self) -> dict[str, object]:
        """Index facts worth logging next to a run's metrics."""

        return {
            "embedding_model": self._index.model,
            "embedding_dimensions": self._index.dimensions,
            "embedding_index_size": len(self._index),
            "embedding_cache_key": self._index.cache_key,
            "embedding_cache_hit": self._index.from_cache,
        }

    # ========================================================
    # 2. RETRIEVAL
    # ========================================================

    def retrieve(
        self,
        request: ProductRequest,
        allowed_stores: list[Store] | None = None,
    ) -> RetrievalResult:

        started = time.perf_counter()

        lexical_matches = self._lexical.match_by_name(request.name)
        embedding_matches = self._embedding_matches(request.name)

        result = apply_constraints(
            retriever=self.name,
            request=request,
            name_matches=merge_matches(lexical_matches, embedding_matches),
            search=self._search,
            allowed_stores=allowed_stores,
            max_candidates=self._config.max_candidates,
            latency_s=None,
        )

        return result.model_copy(
            update={"latency_s": time.perf_counter() - started}
        )

    # --------------------------------------------------------

    def _embedding_matches(self, query: str) -> list[ScoredMatch]:
        """
        Nearest catalogue names to the query, expanded back to offers.

        An embedding failure at query time is raised, not absorbed: a
        silently lexical-only answer labelled `R3_hybrid` would corrupt
        every number computed from it.
        """

        vector = self._client.embed([query])

        if vector.shape[0] != 1:
            raise EmbeddingUnavailableError(
                "Query embedding returned no vector."
            )

        neighbours = self._index.search(
            vector[0],
            top_k=self._config.embedding_top_k,
            min_similarity=self._config.embedding_min_similarity,
        )

        matches: list[ScoredMatch] = []

        for name, similarity in neighbours:
            for store, product in self._offers_by_name.get(name, []):
                matches.append(
                    ScoredMatch(
                        store=store,
                        product=product,
                        score=self._config.score_hypernym * similarity,
                        sources={MatchSource.EMBEDDING},
                    )
                )

        return matches
