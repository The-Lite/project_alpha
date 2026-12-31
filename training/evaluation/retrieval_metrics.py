"""
Retrieval evaluation metrics — the pieces Agent 1's analysis does not cover.

Scope and non-duplication
-------------------------
`training/evaluation/retrieval_analysis.py` already owns:

* `load_catalog`, `load_pairs`, `LabelledPair` — the frozen inputs,
* `measure_recall` — headline labelled-pair recall, candidate volume and
  latency per retriever,
* `FailureDiagnoser` / `analyse_retrieval_failures` — the root-cause
  taxonomy for every R1 miss.

This module adds only what an MLflow comparison of R1 / R2 / R3 needs on
top of that, and imports the rest rather than reimplementing it:

* `capture_retrieval` — run each distinct query **once** and keep the
  ranked candidate list, so recall@K, per-query artifacts and a frozen
  candidate set for the downstream semantic experiments all come from
  one pass of real retrieval.
* `RetrievalEvaluation` — recall@K, recall grouped by any key (dataset
  category, or Agent 1's diagnosed root cause), candidate-volume and
  latency statistics, and flat MLflow metric dictionaries.
* `profile_retriever_build` — index initialisation wall time and peak
  allocated memory, which is the one R3-specific cost nothing else
  measures.

Naming rule enforced throughout
-------------------------------
Every recall number produced here is **labelled-pair recall**: the share
of the 49 pairs labelled relevant in
`training/datasets/semantic_relevance.jsonl` whose candidate product the
retriever actually returned. It is *not* exhaustive catalogue recall.
The 93 pairs annotate 32 queries against a 250-offer catalogue without
being an exhaustive annotation of it, so an unlabelled candidate is not
evidence of a false positive and no precision-like quantity is computed
here. Every metric key therefore carries the `labelled_pair_` prefix, and
`UNLABELLED_CANDIDATE_POLICY` states the rule for any report built on
top of this module.
"""

from __future__ import annotations

import statistics
import sys
import time
import tracemalloc

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence


REPO_ROOT = Path(__file__).resolve().parents[2]

for _path in (str(REPO_ROOT), str(REPO_ROOT / "src")):
    if _path not in sys.path:
        sys.path.insert(0, _path)


from src.alpha.schemas.schema_request import ProductRequest  # noqa: E402
from src.alpha.schemas.schema_retrieval import (  # noqa: E402
    RetrievalResult,
    RetrieverName,
)
from src.alpha.schemas.schema_store import Store  # noqa: E402
from src.alpha.tools.catalog import ProductCatalog  # noqa: E402
from src.alpha.tools.retrieval import (  # noqa: E402
    RetrievalConfig,
    build_retriever,
)
from src.alpha.tools.retrieval.text import normalize  # noqa: E402

from training.evaluation.retrieval_analysis import LabelledPair  # noqa: E402


#: The interpretation rule every consumer of this module inherits.
UNLABELLED_CANDIDATE_POLICY = (
    "The 93 labelled pairs are not an exhaustive annotation of the "
    "250-offer catalogue. A retrieved candidate that no pair mentions is "
    "unlabelled, not irrelevant. Recall reported here is labelled-pair "
    "retrieval recall only; catalogue-wide retrieval precision is not "
    "computable from these labels and is not reported."
)

#: Candidate budgets at which recall@K is reported. 60 is the default
#: `RetrievalConfig.max_candidates`, so recall@60 equals full recall
#: unless a run raises that budget.
DEFAULT_K_VALUES = (5, 10, 20, 30, 60)


# ============================================================
# 1. ONE PASS OF REAL RETRIEVAL, KEPT
# ============================================================

@dataclass
class QueryRetrieval:
    """What one retriever returned for one query, ranked best first."""

    query: str
    retriever: str
    status: str
    #: Normalized product names in rank order, first occurrence kept.
    #: Two stores selling the same name collapse to one entry here
    #: because the labels are per name; `offer_count` keeps the real
    #: offer volume, which is what the semantic filter and the optimizer
    #: actually see.
    ranked_names: list[str] = field(default_factory=list)
    #: Rank, 1-based, of each normalized name.
    rank_of_name: dict[str, int] = field(default_factory=dict)
    offer_count: int = 0
    latency_s: float | None = None
    truncated: bool = False
    result: RetrievalResult | None = None

    @property
    def distinct_name_count(self) -> int:
        return len(self.ranked_names)


def capture_retrieval(
    retriever: Any,
    queries: Sequence[str],
    *,
    allowed_stores: list[Store] | None = None,
) -> dict[str, QueryRetrieval]:
    """
    Run every distinct query once and keep the ranked candidate list.

    One call per *distinct* query, never one per labelled pair: a query
    with six pairs must not weigh six times in candidate-volume or
    latency statistics, and must not be charged six embedding calls.

    The returned mapping is the frozen candidate set the semantic and
    end-to-end experiments reuse, so the same retrieval is never paid
    for twice and the four semantic conditions are compared on identical
    candidates.
    """

    captured: dict[str, QueryRetrieval] = {}

    for query in queries:

        if query in captured:
            continue

        result = retriever.retrieve(
            ProductRequest(name=query),
            allowed_stores=allowed_stores,
        )

        ranked: list[str] = []
        rank_of: dict[str, int] = {}

        for offer in result.offers:
            key = normalize(offer.product.name)
            if key not in rank_of:
                rank_of[key] = len(ranked) + 1
                ranked.append(key)

        captured[query] = QueryRetrieval(
            query=query,
            retriever=getattr(
                retriever, "name", RetrieverName.R1_DETERMINISTIC
            ).value,
            status=result.status.value,
            ranked_names=ranked,
            rank_of_name=rank_of,
            offer_count=len(result.offers),
            latency_s=result.latency_s,
            truncated=result.truncated,
            result=result,
        )

    return captured


# ============================================================
# 2. EVALUATION OVER THE LABELLED PAIRS
# ============================================================

def _percentile(values: Sequence[float], fraction: float) -> float | None:
    """Nearest-rank percentile, `None` for an empty sequence."""

    if not values:
        return None

    ordered = sorted(values)
    position = max(0, round(fraction * (len(ordered) - 1)))

    return float(ordered[position])


@dataclass
class RetrievalEvaluation:
    """
    Labelled-pair retrieval quality and cost for one retriever.

    Built from a single `capture_retrieval` pass, so every number below
    describes the same candidate sets the downstream experiments use.
    """

    retriever: str
    captured: dict[str, QueryRetrieval]
    pairs: Sequence[LabelledPair]
    k_values: Sequence[int] = DEFAULT_K_VALUES

    # ---- Per-pair outcome, computed in __post_init__ ----
    #: pair id -> rank of its candidate, or None when never retrieved.
    rank_by_pair: dict[str, int | None] = field(default_factory=dict)

    def __post_init__(self) -> None:

        for pair in self.pairs:

            if not pair.relevant:
                continue

            entry = self.captured.get(pair.query)

            if entry is None:
                self.rank_by_pair[pair.id] = None
                continue

            self.rank_by_pair[pair.id] = entry.rank_of_name.get(
                normalize(pair.candidate)
            )

    # --------------------------------------------------------
    # Labelled-pair recall
    # --------------------------------------------------------

    @property
    def labelled_relevant_pairs(self) -> int:
        return len(self.rank_by_pair)

    @property
    def labelled_relevant_retrieved(self) -> int:
        return sum(
            1 for rank in self.rank_by_pair.values() if rank is not None
        )

    @property
    def labelled_relevant_missed(self) -> int:
        return self.labelled_relevant_pairs - self.labelled_relevant_retrieved

    @property
    def missed_pair_ids(self) -> list[str]:
        return [
            pair_id
            for pair_id, rank in self.rank_by_pair.items()
            if rank is None
        ]

    @property
    def labelled_pair_recall(self) -> float | None:
        if not self.labelled_relevant_pairs:
            return None
        return self.labelled_relevant_retrieved / self.labelled_relevant_pairs

    def recall_at_k(self, k: int) -> float | None:
        """
        Share of labelled relevant pairs whose candidate ranks within K.

        Meaningful only because `apply_constraints` ranks offers
        reproducibly (score, then store, name and offer id). Ranks are
        over distinct product *names*, which is the granularity the
        labels use.
        """

        if not self.labelled_relevant_pairs:
            return None

        hits = sum(
            1
            for rank in self.rank_by_pair.values()
            if rank is not None and rank <= k
        )

        return hits / self.labelled_relevant_pairs

    @property
    def recall_at_k_table(self) -> dict[int, float | None]:
        return {k: self.recall_at_k(k) for k in self.k_values}

    # --------------------------------------------------------
    # Grouped recall
    # --------------------------------------------------------

    def recall_by(
        self,
        key_for_pair: Callable[[LabelledPair], str],
    ) -> dict[str, dict[str, Any]]:
        """
        Labelled-pair recall grouped by any key.

        Pass `lambda pair: pair.category` for the dataset's own semantic
        challenge categories, or a lookup into Agent 1's diagnosed root
        causes for recall by retrieval failure category.
        """

        grouped: dict[str, dict[str, Any]] = {}

        for pair in self.pairs:

            if not pair.relevant:
                continue

            key = key_for_pair(pair)

            bucket = grouped.setdefault(
                key,
                {"group": key, "relevant_pairs": 0, "retrieved": 0,
                 "missed_ids": []},
            )

            bucket["relevant_pairs"] += 1

            if self.rank_by_pair.get(pair.id) is not None:
                bucket["retrieved"] += 1
            else:
                bucket["missed_ids"].append(pair.id)

        for bucket in grouped.values():
            bucket["labelled_pair_recall"] = (
                bucket["retrieved"] / bucket["relevant_pairs"]
                if bucket["relevant_pairs"]
                else None
            )

        return dict(sorted(grouped.items()))

    # --------------------------------------------------------
    # Candidate volume and latency
    # --------------------------------------------------------

    @property
    def offer_counts(self) -> list[int]:
        return [entry.offer_count for entry in self.captured.values()]

    @property
    def latencies_s(self) -> list[float]:
        return [
            entry.latency_s
            for entry in self.captured.values()
            if entry.latency_s is not None
        ]

    def _volume(self) -> dict[str, float | int | None]:
        counts = self.offer_counts

        return {
            "distinct_queries": len(self.captured),
            "total_candidate_offers": sum(counts),
            "mean_candidates_per_query": (
                statistics.fmean(counts) if counts else None
            ),
            "p95_candidates_per_query": _percentile(counts, 0.95),
            "max_candidates_per_query": max(counts, default=None),
            "truncated_queries": sum(
                1 for entry in self.captured.values() if entry.truncated
            ),
            "queries_with_no_candidate": sum(
                1 for entry in self.captured.values() if entry.offer_count == 0
            ),
        }

    def _latency(self) -> dict[str, float | None]:
        latencies = self.latencies_s

        return {
            "mean_retrieval_latency_ms": (
                1000.0 * statistics.fmean(latencies) if latencies else None
            ),
            "p95_retrieval_latency_ms": (
                None
                if not latencies
                else 1000.0 * _percentile(latencies, 0.95)
            ),
            "max_retrieval_latency_ms": (
                1000.0 * max(latencies) if latencies else None
            ),
        }

    # --------------------------------------------------------
    # Flat outputs
    # --------------------------------------------------------

    def as_metrics(self) -> dict[str, float | int]:
        """MLflow-loggable metrics. Unavailable values are omitted."""

        metrics: dict[str, Any] = {
            "labelled_relevant_pairs": self.labelled_relevant_pairs,
            "labelled_relevant_retrieved": self.labelled_relevant_retrieved,
            "labelled_relevant_missed": self.labelled_relevant_missed,
            "labelled_pair_retrieval_recall": self.labelled_pair_recall,
            **self._volume(),
            **self._latency(),
        }

        for k, value in self.recall_at_k_table.items():
            metrics[f"labelled_pair_retrieval_recall_at_{k}"] = value

        return {
            key: value
            for key, value in metrics.items()
            if isinstance(value, (int, float)) and not isinstance(value, bool)
        }

    def as_row(self) -> dict[str, Any]:
        """One comparison-table row, with unambiguous column names."""

        row: dict[str, Any] = {
            "retriever": self.retriever,
            "labelled_relevant_pairs": self.labelled_relevant_pairs,
            "labelled_relevant_retrieved": self.labelled_relevant_retrieved,
            "labelled_relevant_missed": self.labelled_relevant_missed,
            "labelled_pair_retrieval_recall": self.labelled_pair_recall,
        }

        for k, value in self.recall_at_k_table.items():
            row[f"labelled_pair_recall_at_{k}"] = value

        row.update(self._volume())
        row.update(self._latency())

        return row

    def per_query_rows(self) -> list[dict[str, Any]]:
        """One row per distinct query, for an MLflow artifact."""

        relevant_by_query: dict[str, list[LabelledPair]] = {}

        for pair in self.pairs:
            if pair.relevant:
                relevant_by_query.setdefault(pair.query, []).append(pair)

        rows: list[dict[str, Any]] = []

        for query, entry in self.captured.items():

            relevant = relevant_by_query.get(query, [])

            retrieved = [
                pair
                for pair in relevant
                if self.rank_by_pair.get(pair.id) is not None
            ]

            rows.append(
                {
                    "retriever": self.retriever,
                    "query": query,
                    "status": entry.status,
                    "candidate_offers": entry.offer_count,
                    "distinct_candidate_names": entry.distinct_name_count,
                    "truncated": entry.truncated,
                    "latency_ms": (
                        None
                        if entry.latency_s is None
                        else 1000.0 * entry.latency_s
                    ),
                    "labelled_relevant_pairs": len(relevant),
                    "labelled_relevant_retrieved": len(retrieved),
                    "labelled_relevant_missed": len(relevant) - len(retrieved),
                    "unlabelled_candidate_names": max(
                        0,
                        entry.distinct_name_count
                        - len(
                            {
                                normalize(pair.candidate)
                                for pair in relevant
                            }
                            & set(entry.rank_of_name)
                        ),
                    ),
                    "best_relevant_rank": min(
                        (
                            self.rank_by_pair[pair.id]
                            for pair in retrieved
                        ),
                        default=None,
                    ),
                    "worst_relevant_rank": max(
                        (
                            self.rank_by_pair[pair.id]
                            for pair in retrieved
                        ),
                        default=None,
                    ),
                }
            )

        return sorted(rows, key=lambda row: row["query"])

    def missed_rows(self) -> list[dict[str, Any]]:
        """One row per labelled relevant pair this retriever never returned."""

        by_id = {pair.id: pair for pair in self.pairs}

        return [
            {
                "retriever": self.retriever,
                "id": pair_id,
                "query": by_id[pair_id].query,
                "candidate": by_id[pair_id].candidate,
                "category": by_id[pair_id].category,
                "retrieval_status": self.captured[
                    by_id[pair_id].query
                ].status,
            }
            for pair_id in self.missed_pair_ids
        ]

    def rank_rows(self) -> list[dict[str, Any]]:
        """Rank of every labelled relevant candidate, missed ones included."""

        by_id = {pair.id: pair for pair in self.pairs}

        return [
            {
                "retriever": self.retriever,
                "id": pair_id,
                "query": by_id[pair_id].query,
                "candidate": by_id[pair_id].candidate,
                "category": by_id[pair_id].category,
                "rank": rank,
                "retrieved": rank is not None,
            }
            for pair_id, rank in sorted(self.rank_by_pair.items())
        ]


def evaluate_retrieval(
    retriever: Any,
    pairs: Sequence[LabelledPair],
    *,
    queries: Sequence[str] | None = None,
    captured: dict[str, QueryRetrieval] | None = None,
    allowed_stores: list[Store] | None = None,
    k_values: Sequence[int] = DEFAULT_K_VALUES,
) -> RetrievalEvaluation:
    """
    Evaluate one retriever on the labelled pairs.

    Pass `captured` to score a retrieval pass that already happened —
    that is how the end-to-end notebook scores retrieval without paying
    for a second pass of embedding calls.
    """

    if captured is None:
        queries = (
            list(queries)
            if queries is not None
            else sorted({pair.query for pair in pairs})
        )
        captured = capture_retrieval(
            retriever, queries, allowed_stores=allowed_stores
        )

    return RetrievalEvaluation(
        retriever=getattr(
            retriever, "name", RetrieverName.R1_DETERMINISTIC
        ).value,
        captured=captured,
        pairs=list(pairs),
        k_values=tuple(k_values),
    )


# ============================================================
# 3. INDEX INITIALISATION COST
# ============================================================

@dataclass
class BuildProfile:
    """Construction wall time and peak allocation for one retriever."""

    retriever: str
    init_seconds: float
    peak_allocated_bytes: int
    current_allocated_bytes: int
    index_params: dict[str, Any] = field(default_factory=dict)
    index_vector_bytes: int | None = None

    def as_metrics(self) -> dict[str, float | int]:
        metrics: dict[str, float | int] = {
            "index_init_seconds": self.init_seconds,
            "index_peak_allocated_mb": self.peak_allocated_bytes / 1_048_576,
            "index_retained_allocated_mb": (
                self.current_allocated_bytes / 1_048_576
            ),
        }

        if self.index_vector_bytes is not None:
            metrics["index_vector_mb"] = self.index_vector_bytes / 1_048_576

        return metrics

    def as_params(self) -> dict[str, Any]:
        return dict(self.index_params)


def profile_retriever_build(
    name: str,
    catalog: ProductCatalog,
    config: RetrievalConfig | None = None,
) -> tuple[Any, BuildProfile]:
    """
    Build a retriever while measuring init time and peak allocation.

    `tracemalloc` measures Python-allocated bytes, which is the right
    scope here: the quantity that matters is the in-process footprint of
    the embedding index, and the project constraint forbids an external
    vector database precisely because the index must stay in memory.

    `EmbeddingUnavailableError` is deliberately **not** caught: a caller
    must report R3 as blocked rather than measure a degraded retriever.
    """

    tracemalloc.start()
    started = time.perf_counter()

    try:
        retriever = build_retriever(name, catalog, config)
        init_seconds = time.perf_counter() - started
        current, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    index = getattr(retriever, "index", None)
    vectors = getattr(index, "vectors", None)

    return retriever, BuildProfile(
        retriever=getattr(
            retriever, "name", RetrieverName.R1_DETERMINISTIC
        ).value,
        init_seconds=init_seconds,
        peak_allocated_bytes=peak,
        current_allocated_bytes=current,
        index_params=(
            retriever.index_params()
            if hasattr(retriever, "index_params")
            else {}
        ),
        index_vector_bytes=(
            int(vectors.nbytes) if vectors is not None else None
        ),
    )


# ============================================================
# 4. GROUPING HELPERS
# ============================================================

def root_cause_lookup(failures: Iterable[Any]) -> dict[str, str]:
    """
    Map pair id -> diagnosed root cause from Agent 1's analysis.

    Accepts `FailureRecord` objects or their `asdict()` form, so a cached
    `runtime/analysis/retrieval_error_analysis.json` works as input too.
    """

    lookup: dict[str, str] = {}

    for failure in failures:
        if isinstance(failure, dict):
            lookup[failure["id"]] = failure["root_cause"]
        else:
            lookup[failure.id] = failure.root_cause

    return lookup


def root_cause_key(
    lookup: dict[str, str],
    retrieved_label: str = "not_an_R1_failure",
) -> Callable[[LabelledPair], str]:
    """
    Group pairs by the R1 root cause, for recall-by-failure-category.

    Pairs R1 already retrieved are not failures and are grouped under
    `retrieved_label` rather than being dropped, so each group's
    `relevant_pairs` still sums to the full labelled positive set.
    """

    return lambda pair: lookup.get(pair.id, retrieved_label)
