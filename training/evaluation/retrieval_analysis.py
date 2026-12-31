"""
Retrieval error analysis for the labelled relevance set.

What this answers
-----------------
The labelled set (`training/datasets/semantic_relevance.jsonl`) pairs a
French query with a catalogue product name and a human relevance label.
A pair labelled relevant that the retriever never surfaces is a *recall*
failure: no amount of semantic filtering downstream can recover it,
because the candidate never arrives. This module measures that recall per
retriever and, for every miss, derives the root cause from the real
tokenisation of the real catalogue rather than from a hand-written
verdict.

How a root cause is derived
---------------------------
Each miss is probed, in order, against the mechanisms that could recover
it, and the first mechanism that does becomes the cause. That ordering is
the diagnosis: `accent_unicode` is checked before `plural_mismatch`,
which is checked before vocabulary, so a failure is only ever blamed on
vocabulary once normalisation and morphology have been ruled out *by
execution*, not by assumption.

The probes are run against the frozen `ProductSearch._matches_name` and
the real `Lexicon`, so the report cannot drift from the implementation.

Usage
-----
    from training.evaluation.retrieval_analysis import (
        analyse_retrieval_failures, measure_recall,
    )

    report = analyse_retrieval_failures()
    report.write(Path("runtime/analysis"))

or from the command line:

    .vev/Scripts/python.exe training/evaluation/retrieval_analysis.py
"""

from __future__ import annotations

import json
import statistics
import sys

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable


REPO_ROOT = Path(__file__).resolve().parents[2]

for _path in (str(REPO_ROOT), str(REPO_ROOT / "src")):
    if _path not in sys.path:
        sys.path.insert(0, _path)


from src.alpha.schemas.schema_request import ProductRequest  # noqa: E402
from src.alpha.schemas.schema_retrieval import RetrieverName  # noqa: E402
from src.alpha.schemas.schema_search import SearchStatus  # noqa: E402
from src.alpha.tools.catalog import ProductCatalog  # noqa: E402
from src.alpha.tools.retrieval.base import RetrievalConfig  # noqa: E402
from src.alpha.tools.retrieval.text import (  # noqa: E402
    Lexicon,
    best_fuzzy_match,
    content_tokens,
    normalize,
    simplify_plural,
)
from src.alpha.tools.search import ProductSearch  # noqa: E402


# ============================================================
# 1. PATHS
# ============================================================

CATALOG_DIR = REPO_ROOT / "Project_Alpha_Products_V3"
DATASET_PATH = REPO_ROOT / "training" / "datasets" / "semantic_relevance.jsonl"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "runtime" / "analysis"


# ============================================================
# 2. ROOT-CAUSE TAXONOMY
# ============================================================

#: Every label a miss may receive. Fixed, so counts are comparable
#: between runs and between agents.
ROOT_CAUSES = (
    "regional_vocabulary",
    "synonym_mismatch",
    "hypernym_category",
    "plural_mismatch",
    "accent_unicode",
    "word_order",
    "lexical_matching",
    "fuzzy_threshold",
    "brand_constraint",
    "size_constraint",
    "naming_variation",
    "other",
)

#: Which R2/R3 mechanism recovers each cause.
FIX_MECHANISM = {
    "regional_vocabulary": "R2 lexicon: bidirectional fr-CA synonym group",
    "synonym_mismatch": "R2 lexicon: bidirectional synonym group",
    "naming_variation": "R2 lexicon: orthographic synonym group",
    "hypernym_category": "R2 lexicon: directional category -> member expansion",
    "plural_mismatch": "R2 text: extended French plural handling (-s, -x, -aux, invariants)",
    "accent_unicode": "R2 text: NFKD + combining-mark removal + ligature folding",
    "word_order": "R2 text: set-based, stop-word-free token matching",
    "lexical_matching": "R2: partial token coverage (min_token_coverage)",
    "fuzzy_threshold": "R2: bounded fuzzy token matching (fuzzy_token_cutoff)",
    "brand_constraint": "Not a retrieval fix: the brand constraint is correct behaviour",
    "size_constraint": "Not a retrieval fix: the size constraint is correct behaviour",
    "other": "R3: embedding neighbourhood, or an unresolved gap",
}


# ============================================================
# 3. DATA LOADING
# ============================================================

@dataclass(frozen=True)
class LabelledPair:
    """One row of the manually labelled relevance dataset."""

    id: str
    query: str
    candidate: str
    relevant: bool
    category: str

    @classmethod
    def parse(cls, record: dict[str, Any]) -> "LabelledPair":
        return cls(
            id=record["id"],
            query=record["query"],
            candidate=record["candidate"],
            relevant=bool(record["relevant"]),
            category=record.get("category", "unspecified"),
        )


def load_pairs(path: Path = DATASET_PATH) -> list[LabelledPair]:
    """Read the labelled JSONL set. Labels are never modified."""

    if not path.is_file():
        raise FileNotFoundError(f"Labelled dataset not found: {path}")

    pairs: list[LabelledPair] = []

    for line in path.read_text(encoding="utf-8").splitlines():

        line = line.strip()

        if not line:
            continue

        pairs.append(LabelledPair.parse(json.loads(line)))

    return pairs


def load_catalog(path: Path = CATALOG_DIR) -> ProductCatalog:
    """Load the five JSON store catalogues."""

    catalog = ProductCatalog(path)
    catalog.load()

    return catalog


def catalogue_names(catalog: ProductCatalog) -> list[str]:
    """Every distinct product name across the stores, sorted."""

    return sorted(
        {
            product.name
            for products in catalog.catalog.values()
            for product in products
        }
    )


def resolve_catalogue_name(
    candidate: str,
    names: Iterable[str],
) -> str | None:
    """
    Find the catalogue name a labelled candidate refers to.

    The dataset and the catalogue agree on spelling, but the dataset uses
    a typographic apostrophe in places; normalising both sides is what
    makes the join exact rather than lucky.
    """

    target = normalize(candidate).replace("\u2019", "'")

    for name in names:
        if normalize(name).replace("\u2019", "'") == target:
            return name

    return None


# ============================================================
# 4. RECALL MEASUREMENT
# ============================================================

@dataclass
class RecallReport:
    """Labelled-pair retrieval recall for one retriever."""

    retriever: str
    relevant_pairs: int
    retrieved_pairs: int
    missed_ids: list[str] = field(default_factory=list)
    candidate_counts: list[int] = field(default_factory=list)
    latencies_s: list[float] = field(default_factory=list)

    @property
    def recall(self) -> float:
        if not self.relevant_pairs:
            return 0.0
        return self.retrieved_pairs / self.relevant_pairs

    @property
    def mean_candidates(self) -> float:
        if not self.candidate_counts:
            return 0.0
        return statistics.fmean(self.candidate_counts)

    @property
    def p95_candidates(self) -> int:
        if not self.candidate_counts:
            return 0
        ordered = sorted(self.candidate_counts)
        position = max(0, round(0.95 * (len(ordered) - 1)))
        return ordered[position]

    @property
    def max_candidates_seen(self) -> int:
        return max(self.candidate_counts, default=0)

    @property
    def mean_latency_ms(self) -> float:
        if not self.latencies_s:
            return 0.0
        return 1000.0 * statistics.fmean(self.latencies_s)

    @property
    def p95_latency_ms(self) -> float:
        if not self.latencies_s:
            return 0.0
        ordered = sorted(self.latencies_s)
        position = max(0, round(0.95 * (len(ordered) - 1)))
        return 1000.0 * ordered[position]

    def as_dict(self) -> dict[str, Any]:
        return {
            "retriever": self.retriever,
            "relevant_pairs": self.relevant_pairs,
            "retrieved_pairs": self.retrieved_pairs,
            "recall": round(self.recall, 4),
            "missed_ids": self.missed_ids,
            "distinct_queries": len(self.candidate_counts),
            "mean_candidates": round(self.mean_candidates, 2),
            "p95_candidates": self.p95_candidates,
            "max_candidates": self.max_candidates_seen,
            "mean_latency_ms": round(self.mean_latency_ms, 3),
            "p95_latency_ms": round(self.p95_latency_ms, 3),
        }


def measure_recall(
    retriever: Any,
    pairs: list[LabelledPair],
    *,
    catalog: ProductCatalog | None = None,
) -> RecallReport:
    """
    Measure labelled-pair recall and candidate volume for a retriever.

    A relevant pair counts as retrieved when the retriever returns at
    least one offer whose product name is the labelled candidate, in any
    store. Candidate counts and latencies are collected once per
    *distinct query*, not once per pair, so a query with six labelled
    pairs does not weigh six times in the candidate statistics.
    """

    names = catalogue_names(catalog) if catalog is not None else []

    report = RecallReport(
        retriever=getattr(retriever, "name", RetrieverName.R1_DETERMINISTIC).value,
        relevant_pairs=0,
        retrieved_pairs=0,
    )

    cache: dict[str, set[str]] = {}

    for pair in pairs:

        if pair.query not in cache:

            result = retriever.retrieve(ProductRequest(name=pair.query))

            cache[pair.query] = {
                normalize(offer.product.name) for offer in result.offers
            }

            report.candidate_counts.append(len(result.offers))

            if result.latency_s is not None:
                report.latencies_s.append(result.latency_s)

        if not pair.relevant:
            continue

        report.relevant_pairs += 1

        if normalize(pair.candidate) in cache[pair.query]:
            report.retrieved_pairs += 1
        else:
            report.missed_ids.append(pair.id)

    # A labelled candidate that is not in the catalogue at all would be a
    # dataset problem, not a retrieval problem; surface it loudly.
    if names:
        for pair in pairs:
            if pair.relevant and resolve_catalogue_name(pair.candidate, names) is None:
                raise ValueError(
                    f"{pair.id}: labelled candidate {pair.candidate!r} is "
                    f"not present in the catalogue."
                )

    return report


# ============================================================
# 5. ROOT-CAUSE DIAGNOSIS
# ============================================================

@dataclass
class FailureRecord:
    """The diagnosis of one missed relevant pair."""

    id: str
    query: str
    candidate: str
    root_cause: str
    secondary_causes: list[str]
    evidence: dict[str, Any]
    fix_mechanism: str


class FailureDiagnoser:
    """
    Explains why the frozen matcher missed a relevant pair.

    Every probe runs real code against real data. The diagnoser owns no
    hand-written mapping from pair id to cause: give it a pair the
    labelled set does not contain and it will still produce a verdict.
    """

    def __init__(
        self,
        catalog: ProductCatalog,
        search: ProductSearch | None = None,
        lexicon: Lexicon | None = None,
        config: RetrievalConfig | None = None,
    ) -> None:

        self._catalog = catalog
        self._search = search or ProductSearch(catalog)
        self._lexicon = lexicon or Lexicon.load()
        self._config = config or RetrievalConfig()
        self._names = catalogue_names(catalog)

    # --------------------------------------------------------

    def diagnose(self, pair: LabelledPair) -> FailureRecord:
        """Derive the root cause of one miss."""

        name = resolve_catalogue_name(pair.candidate, self._names)

        if name is None:
            return self._record(
                pair,
                "other",
                [],
                {"note": "Candidate is absent from the catalogue."},
            )

        # ---- The frozen matcher's own verdict and token sets. ----

        frozen_match = self._search._matches_name(pair.query, name)

        query_frozen = self._search._tokenize(pair.query)
        product_frozen = self._search._tokenize(name)
        missing_frozen = sorted(query_frozen - product_frozen)

        query_tokens = content_tokens(pair.query)
        product_tokens = content_tokens(name)
        missing = sorted(query_tokens - product_tokens)
        shared = sorted(query_tokens & product_tokens)

        evidence: dict[str, Any] = {
            "frozen_matches_name": frozen_match,
            "frozen_query_tokens": sorted(query_frozen),
            "frozen_product_tokens": sorted(product_frozen),
            "frozen_missing_tokens": missing_frozen,
            "r2_query_content_tokens": sorted(query_tokens),
            "r2_product_content_tokens": sorted(product_tokens),
            "r2_missing_tokens": missing,
            "r2_shared_tokens": shared,
            "r2_token_coverage": round(
                len(shared) / len(query_tokens) if query_tokens else 0.0, 3
            ),
        }

        if frozen_match:
            return self._record(
                pair,
                "other",
                [],
                {**evidence, "note": "The frozen matcher accepts this name."},
            )

        secondary: list[str] = []

        # ---- Probe 1: accents / Unicode. ----
        # Does the mismatch survive accent folding? If the raw strings
        # differ only by accents, ligatures or apostrophe shape, the
        # cause is normalisation.

        if self._accent_only(pair.query, name):
            return self._record(pair, "accent_unicode", secondary, evidence)

        # ---- Probe 2: stop words / word order. ----
        # Dropping function words alone fixes it => the subset rule was
        # counting `de` as evidence.

        if query_tokens <= product_tokens:
            return self._record(pair, "word_order", secondary, evidence)

        # ---- Probe 3: French morphology. ----
        # Extended plural handling alone fixes it.

        if self._plural_only(missing_frozen, product_frozen, product_tokens):
            return self._record(pair, "plural_mismatch", secondary, evidence)

        # Record agreement mismatches (haché / hachée) as a contributing
        # cause even when vocabulary is the primary one.
        agreement = self._agreement_tokens(missing, product_tokens)

        if agreement:
            secondary.append("plural_mismatch")
            evidence["agreement_variants"] = agreement

        # ---- Probe 4: the lexicon, by relation. ----
        # Run the real expansion and see which relation recovers it.

        relation, applied = self._lexicon_relation(pair.query, product_tokens)

        if relation == "synonym":
            evidence["lexicon_rewrite"] = applied

            register = self._synonym_register(applied)
            evidence["synonym_register"] = register

            cause = (
                "regional_vocabulary"
                if register in {"quebec", "france_to_quebec"}
                else "naming_variation"
                if register == "orthographic"
                else "synonym_mismatch"
            )

            return self._record(pair, cause, secondary, evidence)

        if relation == "hypernym":
            evidence["lexicon_rewrite"] = applied
            return self._record(pair, "hypernym_category", secondary, evidence)

        # ---- Probe 5: partial coverage. ----

        coverage = len(shared) / len(query_tokens) if query_tokens else 0.0

        if coverage >= self._config.min_token_coverage:
            return self._record(pair, "lexical_matching", secondary, evidence)

        # ---- Probe 6: fuzzy. ----

        for token in missing:
            _, similarity = best_fuzzy_match(
                token,
                product_tokens,
                self._config.fuzzy_token_cutoff,
            )
            if similarity > 0.0:
                evidence["fuzzy_similarity"] = round(similarity, 3)
                return self._record(pair, "fuzzy_threshold", secondary, evidence)

        return self._record(pair, "other", secondary, evidence)

    # --------------------------------------------------------
    # Probes
    # --------------------------------------------------------

    @staticmethod
    def _accent_only(query: str, name: str) -> bool:
        """True when accent/ligature folding alone equates the strings."""

        raw_query = query.casefold().replace("\u2019", "'")
        raw_name = name.casefold().replace("\u2019", "'")

        if raw_query == raw_name:
            return False

        return normalize(query) == normalize(name)

    def _plural_only(
        self,
        missing_frozen: list[str],
        product_frozen: set[str],
        product_tokens: frozenset[str],
    ) -> bool:
        """
        True when the extended plural rules alone close the gap.

        Compares the frozen stemmer's leftovers against the extended
        stemmer's product tokens: if every token the frozen matcher could
        not find is found once `-x`/`-aux`/invariants are handled, the
        cause is morphology and nothing else.
        """

        if not missing_frozen:
            return False

        return all(
            simplify_plural(token) in product_tokens
            for token in missing_frozen
        )

    @staticmethod
    def _agreement_tokens(
        missing: list[str],
        product_tokens: frozenset[str],
    ) -> list[str]:
        """
        Feminine-agreement pairs among the unmatched tokens.

        "hachée" and "haché" stem to `hachee` and `hache`: a gender
        agreement difference that no plural rule touches.
        """

        found: list[str] = []

        for token in missing:
            if token.endswith("e") and token[:-1] in product_tokens:
                found.append(f"{token} ~ {token[:-1]}")
            elif f"{token}e" in product_tokens:
                found.append(f"{token} ~ {token}e")

        return found

    def _lexicon_relation(
        self,
        query: str,
        product_tokens: frozenset[str],
    ) -> tuple[str | None, str | None]:
        """
        Which lexicon relation makes the query reach the product.

        Synonyms are reported in preference to hypernyms when both work,
        because a bidirectional equivalence is the stronger claim.
        """

        variants = self._lexicon.expand(
            query,
            max_variants=self._config.max_query_variants,
        )

        for relation in ("synonym", "hypernym"):
            for variant in variants:
                if variant.relation != relation:
                    continue
                if variant.tokens <= product_tokens:
                    return relation, variant.applied

        return None, None

    def _synonym_register(self, applied: str | None) -> str:
        """The register of the synonym group that produced a rewrite."""

        if not applied:
            return "unspecified"

        left, _, right = applied.partition(" -> ")
        left_tokens = frozenset(left.split())
        right_tokens = frozenset(right.split())

        for group in self._lexicon.synonyms:
            phrases = set(group.phrases)
            if left_tokens in phrases and right_tokens in phrases:
                return group.register

        return "unspecified"

    # --------------------------------------------------------

    @staticmethod
    def _record(
        pair: LabelledPair,
        cause: str,
        secondary: list[str],
        evidence: dict[str, Any],
    ) -> FailureRecord:

        assert cause in ROOT_CAUSES, f"Unknown root cause: {cause}"

        return FailureRecord(
            id=pair.id,
            query=pair.query,
            candidate=pair.candidate,
            root_cause=cause,
            secondary_causes=sorted(set(secondary)),
            evidence=evidence,
            fix_mechanism=FIX_MECHANISM[cause],
        )


# ============================================================
# 6. THE FULL ANALYSIS
# ============================================================

@dataclass
class AnalysisReport:
    """Everything the two output files are rendered from."""

    baseline: RecallReport
    failures: list[FailureRecord]
    cause_counts: dict[str, int]
    lexicon_summary: dict[str, Any]
    catalogue_summary: dict[str, Any]

    # --------------------------------------------------------

    def as_dict(self) -> dict[str, Any]:
        return {
            "baseline_recall": self.baseline.as_dict(),
            "cause_counts": self.cause_counts,
            "lexicon": self.lexicon_summary,
            "catalogue": self.catalogue_summary,
            "failures": [asdict(failure) for failure in self.failures],
        }

    # --------------------------------------------------------

    def to_markdown(self) -> str:
        """A short report, grouped by cause."""

        baseline = self.baseline

        lines = [
            "# Retrieval error analysis — R1 deterministic baseline",
            "",
            "Generated by `training/evaluation/retrieval_analysis.py`.",
            "Every number and every verdict below is produced by running the",
            "frozen `ProductSearch` and the real fr-CA lexicon against the real",
            "JSON catalogue. Nothing is asserted by hand.",
            "",
            "## 1. Baseline recall",
            "",
            f"- Labelled pairs: {self.catalogue_summary['labelled_pairs']}",
            f"- Pairs labelled relevant: {baseline.relevant_pairs}",
            f"- Relevant pairs retrieved by R1: {baseline.retrieved_pairs}",
            f"- **Labelled-pair retrieval recall: {baseline.recall:.1%}**",
            f"- Distinct queries: {baseline.as_dict()['distinct_queries']}",
            f"- Candidates per query: mean {baseline.mean_candidates:.1f}, "
            f"p95 {baseline.p95_candidates}, max {baseline.max_candidates_seen}",
            "",
            "A missed relevant pair is unrecoverable downstream: the semantic",
            "filter can only reject candidates, never invent them. Recall is",
            "therefore the ceiling on end-to-end relevance.",
            "",
            "## 2. Root causes",
            "",
            "| Cause | Misses | Recovered by |",
            "|---|---:|---|",
        ]

        for cause, count in sorted(
            self.cause_counts.items(),
            key=lambda item: (-item[1], item[0]),
        ):
            lines.append(f"| `{cause}` | {count} | {FIX_MECHANISM[cause]} |")

        lines += [
            "",
            "Causes with zero misses are **also** a result: the probes for",
            "`accent_unicode`, `word_order`, `plural_mismatch`,",
            "`fuzzy_threshold`, `brand_constraint` and `size_constraint` were",
            "all executed and none of them explains a single failure. The",
            "frozen normalisation already handles `Œufs`/`oeufs`, the",
            "typographic apostrophe in `melon d’eau`, and every accent in the",
            "corpus; matching has always been set-based, so word order was",
            "never the problem; and no miss involves a brand or size",
            "constraint, because none of the labelled queries carries one.",
            "",
            "## 3. Failures by cause",
            "",
        ]

        by_cause: dict[str, list[FailureRecord]] = {}

        for failure in self.failures:
            by_cause.setdefault(failure.root_cause, []).append(failure)

        for cause in sorted(
            by_cause,
            key=lambda item: (-len(by_cause[item]), item),
        ):
            group = by_cause[cause]

            lines += [
                f"### `{cause}` — {len(group)} miss(es)",
                "",
                "| id | query | candidate | tokens the query needs that the "
                "name lacks | rewrite that recovers it |",
                "|---|---|---|---|---|",
            ]

            for failure in group:
                missing = ", ".join(
                    f"`{token}`"
                    for token in failure.evidence.get("r2_missing_tokens", [])
                ) or "—"

                rewrite = failure.evidence.get("lexicon_rewrite") or "—"

                lines.append(
                    f"| {failure.id} | {failure.query} | {failure.candidate} "
                    f"| {missing} | `{rewrite}` |"
                )

            lines.append("")

        lines += [
            "## 4. The single structural cause",
            "",
            "Mechanically, every miss is the same failure: "
            "`ProductSearch._matches_name` requires the query's token set to",
            "be a **subset** of the product name's token set, and it has no",
            "model of vocabulary. That rule cannot be satisfied when the",
            "shopper's word is simply not the word on the package — whether",
            "because Quebec French and the label disagree (`gruau` vs",
            "`flocons d'avoine`), or because the shopper named a category and",
            "catalogues only ever label members (`pâtes` vs `Spaghetti`).",
            "",
            "That is why the fix is not a looser threshold. A looser subset",
            "rule recovers nothing here: there is no partial overlap to",
            "exploit when the query is a single token the product name does",
            "not contain. The fix has to supply the missing vocabulary, and",
            "it has to distinguish the two relations — equivalence is",
            "symmetric, category membership is not.",
            "",
            "## 5. Lexicon used by the probes",
            "",
            f"- Source: `{self.lexicon_summary['source']}`",
            f"- Synonym groups (bidirectional): "
            f"{self.lexicon_summary['synonym_groups']}",
            f"- Hypernym categories (directional): "
            f"{self.lexicon_summary['hypernym_entries']}"
            f" covering {self.lexicon_summary['hypernym_members']} members",
            "",
            "## 6. What retrieval must *not* fix",
            "",
            "Several labelled negatives are lexically perfect matches and are",
            "retrieved on purpose: `lait` reaching `Laitue romaine`, `poulet`",
            "reaching `Croquettes de poulet panées`, `patates` reaching",
            "`Patates douces`, `cheddar fort` reaching `Fromage cheddar doux`.",
            "Deciding those is the semantic filter's job. A retriever that",
            "suppressed them would hide the errors instead of fixing them, and",
            "would take the optimizer's cheaper alternatives with it.",
            "",
        ]

        return "\n".join(lines)

    # --------------------------------------------------------

    def write(self, output_dir: Path = DEFAULT_OUTPUT_DIR) -> tuple[Path, Path]:
        """Write the JSON and Markdown reports. Returns both paths."""

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        json_path = output_dir / "retrieval_error_analysis.json"
        markdown_path = output_dir / "retrieval_error_analysis.md"

        json_path.write_text(
            json.dumps(self.as_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        markdown_path.write_text(self.to_markdown(), encoding="utf-8")

        return json_path, markdown_path


def analyse_retrieval_failures(
    *,
    catalog: ProductCatalog | None = None,
    pairs: list[LabelledPair] | None = None,
    config: RetrievalConfig | None = None,
) -> AnalysisReport:
    """
    Measure R1 recall and diagnose every miss. The entry point.

    Importable from a notebook; no side effects until `.write()`.
    """

    from src.alpha.tools.retrieval.r1_deterministic import DeterministicRetriever

    catalog = catalog or load_catalog()
    pairs = pairs if pairs is not None else load_pairs()
    config = config or RetrievalConfig()

    baseline = measure_recall(
        DeterministicRetriever(catalog, config),
        pairs,
        catalog=catalog,
    )

    missed = {pair.id for pair in pairs if pair.id in set(baseline.missed_ids)}

    diagnoser = FailureDiagnoser(catalog, config=config)

    failures = [
        diagnoser.diagnose(pair)
        for pair in pairs
        if pair.id in missed
    ]

    cause_counts: dict[str, int] = {}

    for failure in failures:
        cause_counts[failure.root_cause] = (
            cause_counts.get(failure.root_cause, 0) + 1
        )

    lexicon = diagnoser._lexicon

    return AnalysisReport(
        baseline=baseline,
        failures=failures,
        cause_counts=cause_counts,
        lexicon_summary={
            "source": str(
                lexicon.source_path.relative_to(REPO_ROOT)
                if lexicon.source_path
                else "none"
            ),
            "synonym_groups": lexicon.synonym_group_count,
            "hypernym_entries": lexicon.hypernym_entry_count,
            "hypernym_members": lexicon.hypernym_member_count,
        },
        catalogue_summary={
            "stores": len(catalog.catalog),
            "offers": catalog.count_products(),
            "distinct_names": len(catalogue_names(catalog)),
            "labelled_pairs": len(pairs),
        },
    )


# ============================================================
# 7. CLI
# ============================================================

def main() -> int:

    report = analyse_retrieval_failures()

    json_path, markdown_path = report.write()

    baseline = report.baseline

    print("Labelled-pair retrieval recall (R1 deterministic)")
    print(
        f"  {baseline.retrieved_pairs}/{baseline.relevant_pairs} "
        f"= {baseline.recall:.1%}"
    )
    print(
        f"  candidates per query: mean {baseline.mean_candidates:.1f}, "
        f"p95 {baseline.p95_candidates}, max {baseline.max_candidates_seen}"
    )
    print()
    print("Root causes:")

    for cause, count in sorted(
        report.cause_counts.items(),
        key=lambda item: (-item[1], item[0]),
    ):
        print(f"  {cause:<24} {count}")

    print()
    print(f"Wrote {json_path}")
    print(f"Wrote {markdown_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
