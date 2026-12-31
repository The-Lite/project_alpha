"""
R2 — enhanced lexical retrieval.

R1 fails on one structural rule: *every* normalized query token must be
present in the product name. That rule has no model of French vocabulary,
so a Quebec shopper asking for `gruau`, `patates`, `liqueur` or `chips`
reaches nothing, and a shopper asking for a category (`pâtes`, `poisson`,
`viande hachée`) reaches nothing either, because catalogues label the
member, never the category.

R2 keeps subset matching as its strongest signal and adds four
mechanisms around it, each of which can be switched off through
`RetrievalConfig`:

1. **Stop-word-free, order-independent token sets.** Function words
   (`de`, `du`, `à`, `sans`…) are dropped before comparison, so
   `blanc de poulet` is the two-token query it really is. Matching has
   always been set-based, hence order-independent; what changes is that
   `de` no longer counts as evidence.

2. **Richer French morphology.** `-s`, `-x`, `-aux`/`-eaux` plurals, plus
   an invariant list so `jus`, `pois`, `noix`, `riz` and `maïs` keep
   their stems. The frozen baseline strips a trailing `s` and nothing
   else.

3. **Lexicon expansion** (`src/alpha/resources/fr_ca_lexicon.json`).
   Bidirectional synonyms rewrite a query into an equivalent surface
   form; directional hypernyms widen a category query to its members and
   never the reverse. See `text.Lexicon`.

4. **Partial token coverage and bounded fuzzy matching.** A product whose
   name shares at least `min_token_coverage` of the query's content
   tokens becomes a candidate, and at most `max_fuzzy_tokens` of the
   remaining tokens may be satisfied by an approximate match above
   `fuzzy_token_cutoff`. This is how typos and unlisted paraphrases
   survive without a lexicon entry for every one of them.

What R2 deliberately does **not** do
------------------------------------
It does not try to decide meaning. `lait` reaches `Lait au chocolat`,
`poulet` reaches `Croquettes de poulet panées`, `patates` reaches
`Patates douces`, `jus d'orange sans pulpe` reaches the *avec pulpe*
variant — all of them on purpose. Raw versus prepared, plain versus
flavoured, and generic versus inappropriate variant are the semantic
filter's decisions, and a retriever that pre-empted them would make those
errors invisible instead of fixable. Explicit brand, size and
allowed-store constraints are the exception: those are enforced exactly as
the frozen engine enforces them, via `base.apply_constraints`.
"""

from __future__ import annotations

import time

from dataclasses import dataclass

from src.alpha.schemas.schema_product import RawProduct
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
)
from src.alpha.tools.retrieval.text import (
    Lexicon,
    QueryVariant,
    best_fuzzy_match,
    content_tokens,
)
from src.alpha.tools.search import ProductSearch


#: Which `MatchSource` a lexicon relation maps to.
_RELATION_SOURCE = {
    "exact": MatchSource.EXACT_TOKEN,
    "synonym": MatchSource.SYNONYM,
    "hypernym": MatchSource.HYPERNYM,
}


@dataclass(frozen=True)
class _IndexedProduct:
    """A catalogue offer with its tokens computed once, at build time."""

    store: Store
    product: RawProduct
    tokens: frozenset[str]


class LexicalRetriever:
    """Word-order-independent lexical retrieval with fr-CA vocabulary."""

    name = RetrieverName.R2_LEXICAL

    # ========================================================
    # 1. CONSTRUCTION
    # ========================================================

    def __init__(
        self,
        catalog: ProductCatalog,
        config: RetrievalConfig | None = None,
        search: ProductSearch | None = None,
        lexicon: Lexicon | None = None,
    ) -> None:

        self._catalog = catalog
        self._config = config or RetrievalConfig()
        self._search = search or ProductSearch(catalog)

        if lexicon is not None:
            self._lexicon = lexicon
        elif self._config.use_lexicon:
            self._lexicon = Lexicon.load(self._config.lexicon_path)
        else:
            self._lexicon = Lexicon.empty()

        # Tokenising 250 product names per query is pure waste: the
        # catalogue is immutable for the life of the process, so the token
        # sets are built once here.
        self._index: tuple[_IndexedProduct, ...] = tuple(
            _IndexedProduct(
                store=store,
                product=product,
                tokens=content_tokens(product.name),
            )
            for store in sorted(catalog.catalog, key=lambda item: item.value)
            for product in catalog.catalog[store]
        )

    # --------------------------------------------------------

    @property
    def config(self) -> RetrievalConfig:
        return self._config

    @property
    def lexicon(self) -> Lexicon:
        return self._lexicon

    @property
    def search(self) -> ProductSearch:
        return self._search

    @property
    def index(self) -> tuple[_IndexedProduct, ...]:
        return self._index

    # ========================================================
    # 2. RETRIEVAL
    # ========================================================

    def retrieve(
        self,
        request: ProductRequest,
        allowed_stores: list[Store] | None = None,
    ) -> RetrievalResult:
        """Find candidates by name, then enforce the hard constraints."""

        started = time.perf_counter()

        name_matches = self.match_by_name(request.name)

        result = apply_constraints(
            retriever=self.name,
            request=request,
            name_matches=name_matches,
            search=self._search,
            allowed_stores=allowed_stores,
            max_candidates=self._config.max_candidates,
            latency_s=None,
        )

        return result.model_copy(
            update={"latency_s": time.perf_counter() - started}
        )

    # ========================================================
    # 3. NAME MATCHING
    # ========================================================

    def expand_query(self, query: str) -> list[QueryVariant]:
        """The rewritten forms of a query, exact variant first."""

        return self._lexicon.expand(
            query,
            max_variants=self._config.max_query_variants,
        )

    def match_by_name(self, query: str) -> list[ScoredMatch]:
        """
        Score every catalogue offer against every query variant.

        One offer can be reached by several variants (a hypernym member
        that is also a lexical substring, say). The best score wins and
        the sources are unioned, so an artifact row records *all* the
        reasons a candidate was kept, not just the first one found.
        """

        variants = self.expand_query(query)

        if not variants:
            return []

        best: dict[str, ScoredMatch] = {}

        for entry in self._index:

            score = 0.0
            sources: set[MatchSource] = set()

            for variant in variants:

                variant_score, variant_sources = self._score_variant(
                    variant,
                    entry.tokens,
                )

                if variant_score <= 0.0:
                    continue

                if variant_score > score:
                    score = variant_score

                sources |= variant_sources

            if score <= 0.0:
                continue

            match = ScoredMatch(
                store=entry.store,
                product=entry.product,
                score=score,
                sources=sources,
            )

            existing = best.get(match.offer_id)

            if existing is None:
                best[match.offer_id] = match
            else:
                existing.score = max(existing.score, match.score)
                existing.sources |= match.sources

        return list(best.values())

    # --------------------------------------------------------

    def _score_variant(
        self,
        variant: QueryVariant,
        product_tokens: frozenset[str],
    ) -> tuple[float, set[MatchSource]]:
        """
        Score one rewritten query against one product name.

        Returns `(0.0, set())` when the variant does not reach the
        product at all. Three tiers, strongest first:

        * full containment -> the relation's own weight (1.0 exact,
          0.9 synonym, 0.8 hypernym), so a faithful match always outranks
          a widened one;
        * partial coverage at or above `min_token_coverage` -> a score in
          `[floor, floor + span]` scaled by the coverage ratio;
        * coverage reachable only by approximating at most
          `max_fuzzy_tokens` tokens -> the partial score damped by
          `score_fuzzy_weight` and the similarity actually achieved.
        """

        config = self._config
        relation_source = _RELATION_SOURCE[variant.relation]

        query_tokens = variant.tokens

        if not query_tokens:
            return 0.0, set()

        matched = query_tokens & product_tokens
        missing = query_tokens - product_tokens

        # ---- Tier 1: every token present. ----

        if not missing:

            weight = {
                "exact": config.score_exact,
                "synonym": config.score_synonym,
                "hypernym": config.score_hypernym,
            }[variant.relation]

            return weight, {relation_source}

        # A hypernym variant is already a widening of what the user said.
        # Unless explicitly allowed, it must land in full: a half-matched
        # category member shares no token with the original query.
        if (
            variant.relation == "hypernym"
            and not config.allow_partial_on_hypernym
        ):
            return 0.0, set()

        coverage = len(matched) / len(query_tokens)

        # ---- Tier 2: enough tokens present to be plausible. ----

        if coverage >= config.min_token_coverage:

            score = config.score_partial_floor + (
                config.score_partial_span * coverage
            )

            # A widened variant that only partially lands must not
            # outrank a faithful one, so the relation caps it.
            score = min(score, config.score_synonym)

            return score, {relation_source}

        # ---- Tier 3: approximate the missing tokens. ----

        if not config.enable_fuzzy or config.max_fuzzy_tokens <= 0:
            return 0.0, set()

        approximated = 0
        similarity_total = 0.0

        for token in sorted(missing):

            if approximated >= config.max_fuzzy_tokens:
                break

            _, similarity = best_fuzzy_match(
                token,
                product_tokens,
                config.fuzzy_token_cutoff,
            )

            if similarity > 0.0:
                approximated += 1
                similarity_total += similarity

        if approximated == 0:
            return 0.0, set()

        fuzzy_coverage = (len(matched) + approximated) / len(query_tokens)

        if fuzzy_coverage < config.min_token_coverage:
            return 0.0, set()

        mean_similarity = similarity_total / approximated

        score = (
            config.score_partial_floor
            + config.score_partial_span * fuzzy_coverage
        ) * config.score_fuzzy_weight * mean_similarity

        return score, {relation_source, MatchSource.FUZZY}
