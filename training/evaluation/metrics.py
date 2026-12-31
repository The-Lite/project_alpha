"""
Reusable evaluation metrics for the semantic search experiments.

Pure functions and small records over plain Python sequences: no
provider, no MLflow and no pandas dependency, so the same code
runs in a notebook and in a unit test.

Three rules shape this module.

1. An unavailable number is `None`, never zero. A precision with
   no positive prediction, a cost with no published rate and a
   token count the provider did not report are all reported as
   unavailable.
2. A failed prediction is never a negative classification. API
   errors and invalid responses are counted in
   `ReliabilityReport` and excluded from the confusion matrix,
   and prediction coverage says how much of the dataset a score
   actually covers.
3. Actual and estimated costs are kept in separate fields and are
   never summed together.
"""

import statistics

from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence


# ============================================================
# 1. CLASSIFICATION METRICS
# ============================================================

@dataclass(frozen=True)
class ConfusionMatrix:
    """Binary confusion matrix where "relevant" is the positive class."""

    true_positives: int
    true_negatives: int
    false_positives: int
    false_negatives: int

    @property
    def total(self) -> int:
        return (
            self.true_positives
            + self.true_negatives
            + self.false_positives
            + self.false_negatives
        )

    @property
    def accuracy(self) -> float | None:
        if self.total == 0:
            return None
        return (self.true_positives + self.true_negatives) / self.total

    @property
    def precision(self) -> float | None:
        predicted_positive = self.true_positives + self.false_positives
        if predicted_positive == 0:
            return None
        return self.true_positives / predicted_positive

    @property
    def recall(self) -> float | None:
        actual_positive = self.true_positives + self.false_negatives
        if actual_positive == 0:
            return None
        return self.true_positives / actual_positive

    @property
    def f1(self) -> float | None:
        precision = self.precision
        recall = self.recall

        if precision is None or recall is None:
            return None

        if precision + recall == 0:
            return 0.0

        return 2 * precision * recall / (precision + recall)

    def to_metrics(self) -> dict[str, float | int]:
        """Flat, MLflow-loggable metrics, omitting unavailable ones."""

        metrics: dict[str, float | int] = {
            "true_positives": self.true_positives,
            "true_negatives": self.true_negatives,
            "false_positives": self.false_positives,
            "false_negatives": self.false_negatives,
            "evaluated_predictions": self.total,
        }

        for name in ("accuracy", "precision", "recall", "f1"):
            value = getattr(self, name)
            if value is not None:
                metrics[name] = value

        return metrics

    def to_grid(self) -> list[dict[str, Any]]:
        """Long-form rows for plotting or artifact logging."""

        return [
            {
                "actual": "relevant",
                "predicted": "relevant",
                "count": self.true_positives,
            },
            {
                "actual": "relevant",
                "predicted": "not_relevant",
                "count": self.false_negatives,
            },
            {
                "actual": "not_relevant",
                "predicted": "relevant",
                "count": self.false_positives,
            },
            {
                "actual": "not_relevant",
                "predicted": "not_relevant",
                "count": self.true_negatives,
            },
        ]


def confusion_matrix(
    y_true: Sequence[bool],
    y_predicted: Sequence[bool],
) -> ConfusionMatrix:
    """
    Build a confusion matrix from aligned label sequences.

    Only predictions that were actually produced belong here.
    Pass failed predictions to `ReliabilityReport` instead; a
    missing prediction must not be scored as a rejection.
    """

    if len(y_true) != len(y_predicted):
        raise ValueError(
            f"Length mismatch: {len(y_true)} labels, "
            f"{len(y_predicted)} predictions."
        )

    true_positives = 0
    true_negatives = 0
    false_positives = 0
    false_negatives = 0

    for actual, predicted in zip(y_true, y_predicted):

        actual = bool(actual)
        predicted = bool(predicted)

        if actual and predicted:
            true_positives += 1
        elif not actual and not predicted:
            true_negatives += 1
        elif predicted and not actual:
            false_positives += 1
        else:
            false_negatives += 1

    return ConfusionMatrix(
        true_positives=true_positives,
        true_negatives=true_negatives,
        false_positives=false_positives,
        false_negatives=false_negatives,
    )


def class_distribution(labels: Iterable[bool]) -> dict[str, int]:
    """Count positives and negatives in a label column."""

    labels = [bool(label) for label in labels]

    return {
        "examples": len(labels),
        "relevant": sum(labels),
        "not_relevant": len(labels) - sum(labels),
    }


def metrics_by_category(
    records: Sequence[dict[str, Any]],
    label_key: str = "relevant",
    prediction_key: str = "predicted",
    category_key: str = "category",
) -> dict[str, ConfusionMatrix]:
    """
    Confusion matrix per semantic challenge category.

    Records without a prediction are skipped, so a category's
    matrix total can be smaller than its number of examples. Read
    the coverage alongside it.
    """

    grouped: dict[str, list[dict[str, Any]]] = {}

    for record in records:

        if record.get(prediction_key) is None:
            continue

        grouped.setdefault(
            str(record.get(category_key, "unknown")),
            [],
        ).append(record)

    return {
        category: confusion_matrix(
            [bool(row[label_key]) for row in rows],
            [bool(row[prediction_key]) for row in rows],
        )
        for category, rows in sorted(grouped.items())
    }


# ============================================================
# 2. RELIABILITY METRICS
# ============================================================

@dataclass
class ReliabilityReport:
    """
    How often the provider answered usably at all.

    Call-level counters describe `classify()` attempts.
    Prediction-level counters describe individual candidates, and
    give the coverage behind every classification score.
    """

    calls_attempted: int = 0
    calls_completed: int = 0

    api_errors: int = 0
    invalid_structured_output: int = 0
    invalid_candidate_ids: int = 0

    predictions_expected: int = 0
    predictions_completed: int = 0

    failures: list[dict[str, Any]] = field(default_factory=list)

    def record_success(self, predictions: int) -> None:
        self.calls_attempted += 1
        self.calls_completed += 1
        self.predictions_expected += predictions
        self.predictions_completed += predictions

    def record_failure(
        self,
        kind: str,
        predictions: int,
        detail: str = "",
        context: dict[str, Any] | None = None,
    ) -> None:
        """
        Record a call that produced no usable prediction.

        `kind` is one of `api_error`, `invalid_structured_output`
        or `invalid_candidate_ids`.
        """

        self.calls_attempted += 1
        self.predictions_expected += predictions

        if kind == "api_error":
            self.api_errors += 1
        elif kind == "invalid_structured_output":
            self.invalid_structured_output += 1
        elif kind == "invalid_candidate_ids":
            self.invalid_candidate_ids += 1
        else:
            raise ValueError(f"Unknown failure kind: {kind!r}")

        self.failures.append(
            {
                "kind": kind,
                "detail": detail,
                "predictions_lost": predictions,
                **(context or {}),
            }
        )

    def _rate(self, numerator: int) -> float | None:
        if self.calls_attempted == 0:
            return None
        return numerator / self.calls_attempted

    @property
    def api_error_rate(self) -> float | None:
        return self._rate(self.api_errors)

    @property
    def structured_output_validation_rate(self) -> float | None:
        """Share of attempts whose structured output was parseable."""

        if self.calls_attempted == 0:
            return None

        reached_provider = self.calls_attempted - self.api_errors

        if reached_provider == 0:
            return None

        parseable = reached_provider - self.invalid_structured_output

        return parseable / reached_provider

    @property
    def candidate_id_validation_rate(self) -> float | None:
        """Share of parseable answers whose IDs matched the request."""

        if self.calls_attempted == 0:
            return None

        parseable = (
            self.calls_attempted
            - self.api_errors
            - self.invalid_structured_output
        )

        if parseable == 0:
            return None

        return (parseable - self.invalid_candidate_ids) / parseable

    @property
    def prediction_coverage(self) -> float | None:
        """Share of expected candidate verdicts actually obtained."""

        if self.predictions_expected == 0:
            return None

        return self.predictions_completed / self.predictions_expected

    def to_metrics(self) -> dict[str, float | int]:
        metrics: dict[str, float | int] = {
            "calls_attempted": self.calls_attempted,
            "calls_completed": self.calls_completed,
            "api_errors": self.api_errors,
            "invalid_structured_output": self.invalid_structured_output,
            "invalid_candidate_ids": self.invalid_candidate_ids,
            "predictions_expected": self.predictions_expected,
            "predictions_completed": self.predictions_completed,
            "predictions_failed": (
                self.predictions_expected - self.predictions_completed
            ),
        }

        for name in (
            "api_error_rate",
            "structured_output_validation_rate",
            "candidate_id_validation_rate",
            "prediction_coverage",
        ):
            value = getattr(self, name)
            if value is not None:
                metrics[name] = value

        return metrics


# ============================================================
# 3. PERFORMANCE AND COST METRICS
# ============================================================

def percentile(values: Sequence[float], fraction: float) -> float | None:
    """
    Linear-interpolated percentile.

    `fraction` is in [0, 1]; 0.95 gives P95. Returns `None` for an
    empty sequence rather than a misleading zero.
    """

    if not 0.0 <= fraction <= 1.0:
        raise ValueError("fraction must be between 0 and 1.")

    if not values:
        return None

    ordered = sorted(values)

    if len(ordered) == 1:
        return float(ordered[0])

    position = fraction * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower

    return float(
        ordered[lower] * (1 - weight) + ordered[upper] * weight
    )


@dataclass
class PerformanceReport:
    """
    Latency, call volume, token usage and cost for one approach.

    Actual and estimated costs stay in separate fields. A provider
    that reports neither tokens nor cost leaves them `None`; they
    are never inferred.
    """

    total_runtime_s: float = 0.0
    latencies_s: list[float] = field(default_factory=list)
    api_calls: int = 0

    input_tokens: int | None = None
    output_tokens: int | None = None

    cost_usd_actual: float | None = None
    cost_usd_estimated: float | None = None

    def record_call(
        self,
        latency_s: float,
        input_tokens: int | None = None,
        output_tokens: int | None = None,
        cost_usd: float | None = None,
        cost_is_estimated: bool | None = None,
        api_calls: int = 1,
    ) -> None:
        """Accumulate one provider call's measurements."""

        self.latencies_s.append(float(latency_s))
        self.api_calls += api_calls

        if input_tokens is not None:
            self.input_tokens = (self.input_tokens or 0) + int(input_tokens)

        if output_tokens is not None:
            self.output_tokens = (self.output_tokens or 0) + int(output_tokens)

        if cost_usd is None:
            return

        if cost_is_estimated is True:
            self.cost_usd_estimated = (
                self.cost_usd_estimated or 0.0
            ) + float(cost_usd)

        elif cost_is_estimated is False:
            self.cost_usd_actual = (
                self.cost_usd_actual or 0.0
            ) + float(cost_usd)

        # cost_is_estimated None means the provenance is unknown,
        # so the amount is deliberately dropped rather than filed
        # under the wrong heading.

    @property
    def mean_latency_s(self) -> float | None:
        if not self.latencies_s:
            return None
        return statistics.fmean(self.latencies_s)

    @property
    def median_latency_s(self) -> float | None:
        if not self.latencies_s:
            return None
        return statistics.median(self.latencies_s)

    @property
    def p95_latency_s(self) -> float | None:
        return percentile(self.latencies_s, 0.95)

    def to_metrics(self) -> dict[str, float | int]:
        metrics: dict[str, float | int] = {
            "total_runtime_s": self.total_runtime_s,
            "api_calls": self.api_calls,
        }

        for name in (
            "mean_latency_s",
            "median_latency_s",
            "p95_latency_s",
            "input_tokens",
            "output_tokens",
            "cost_usd_actual",
            "cost_usd_estimated",
        ):
            value = getattr(self, name)
            if value is not None:
                metrics[name] = value

        return metrics


# ============================================================
# 4. SEMANTIC FILTERING METRICS
# ============================================================

@dataclass
class FilteringReport:
    """
    What the deterministic retrieval and the semantic filter did
    to the offer set, independently of classification quality.
    """

    total_retrieved_offers: int = 0
    unique_semantic_candidates: int = 0
    relevant_offers_restored: int = 0
    queries: int = 0

    def record_query(
        self,
        retrieved_offers: int,
        unique_candidates: int,
        restored_offers: int,
    ) -> None:
        self.queries += 1
        self.total_retrieved_offers += retrieved_offers
        self.unique_semantic_candidates += unique_candidates
        self.relevant_offers_restored += restored_offers

    @property
    def deduplication_rate(self) -> float | None:
        """Share of retrieved offers collapsed into shared candidates."""

        if self.total_retrieved_offers == 0:
            return None

        return 1 - (
            self.unique_semantic_candidates / self.total_retrieved_offers
        )

    @property
    def restored_offer_rate(self) -> float | None:
        """Share of retrieved offers surviving the semantic filter."""

        if self.total_retrieved_offers == 0:
            return None

        return self.relevant_offers_restored / self.total_retrieved_offers

    def to_metrics(self) -> dict[str, float | int]:
        metrics: dict[str, float | int] = {
            "queries": self.queries,
            "total_retrieved_offers": self.total_retrieved_offers,
            "unique_semantic_candidates": self.unique_semantic_candidates,
            "relevant_offers_restored": self.relevant_offers_restored,
        }

        for name in ("deduplication_rate", "restored_offer_rate"):
            value = getattr(self, name)
            if value is not None:
                metrics[name] = value

        return metrics


# ============================================================
# 5. SUMMARY
# ============================================================

def summarize(
    approach: str,
    matrix: ConfusionMatrix | None = None,
    reliability: ReliabilityReport | None = None,
    performance: PerformanceReport | None = None,
    filtering: FilteringReport | None = None,
) -> dict[str, Any]:
    """
    Merge the reports of one approach into one flat row.

    Used both for MLflow metrics and for the comparison DataFrame.
    """

    summary: dict[str, Any] = {"approach": approach}

    for report in (matrix, reliability, performance, filtering):
        if report is not None:
            summary.update(report.to_metrics())

    return summary
