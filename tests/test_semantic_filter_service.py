"""
Unit tests for the semantic filtering service
(`src/alpha/tools/semantic_filter.py`).

Every classifier here is a scripted double: no network, no credential,
no provider SDK call. `tests/test_semantic_models.py` covers the
adapters themselves; this file covers the execution policy wrapped
around them.

The property under test, stated once
------------------------------------
**A failure is never a rejection.** If the provider did not answer, or
answered something unusable, the report must say so and carry no offers
and no verdicts. The alternative — reporting "no relevant product" when
the truth is "we never got an answer" — produces an empty basket that
looks like a correct one, and it is the single most expensive bug this
component can have. `SUCCESS` with an empty `offers` list is the only
state that genuinely means "the model rejected every candidate", and the
two must never be confusable.
"""

import sys

from dataclasses import dataclass
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

for entry in (str(ROOT), str(ROOT / "src")):
    if entry not in sys.path:
        sys.path.insert(0, entry)

from src.alpha.models.common import (  # noqa: E402
    CallMetadata,
    CredentialsError,
    InvalidResponseError,
    ProviderError,
)
from src.alpha.schemas.schema_relevance import (  # noqa: E402
    RelevanceResult,
    RelevanceVerdict,
)
from src.alpha.tools.semantic_filter import (  # noqa: E402
    DEFAULT_PROMPT_VERSION,
    PROVIDER_CLAUDE,
    PROVIDER_JEV,
    RelevanceValidationError,
    SemanticFilter,
    SemanticFilterReport,
    SemanticFilterService,
    SemanticModelConfig,
    SemanticOutcome,
    build_semantic_service,
    load_prompt_text,
    normalize_provider,
    prompt_path,
)


# ============================================================
# FIXTURES AND TEST DOUBLES
# ============================================================

@dataclass(frozen=True)
class Offer:
    """A minimal stand-in for a retrieved offer."""

    store: str
    name: str
    price: str


@pytest.fixture
def offers() -> list[Offer]:
    """Two stores, three distinct product names, four offers."""

    return [
        Offer("EcoMax", "Pommes de terre jaunes", "4.89"),
        Offer("Rabais_Plus", "Pommes de terre jaunes", "4.49"),
        Offer("EcoMax", "Patates douces", "1.99"),
        Offer("EcoMax", "Croustilles nature", "2.99"),
    ]


@pytest.fixture
def semantic_filter() -> SemanticFilter:
    return SemanticFilter(normalize=str.casefold)


def get_name(offer: Offer) -> str:
    return offer.name


class ScriptedClassifier:
    """
    A classifier that replays a fixed script of answers and failures.

    Each element is either a callable taking the request and returning a
    `RelevanceResult`, or an exception instance to raise. Calls are
    counted so retry behaviour is observable.
    """

    def __init__(self, script: list) -> None:
        self.script = list(script)
        self.requests: list = []
        self.last_call: CallMetadata | None = None

    def classify(self, request):

        self.requests.append(request)

        self.last_call = CallMetadata(
            provider="scripted",
            model_requested="scripted/model",
            latency_s=0.0,
        )

        step = (
            self.script.pop(0)
            if self.script
            else self.script_exhausted()
        )

        if isinstance(step, BaseException):
            raise step

        return step(request)

    @staticmethod
    def script_exhausted():
        raise AssertionError("The classifier was called too many times.")

    @property
    def calls(self) -> int:
        return len(self.requests)


def accept(*accepted_names: str):
    """Build an answer accepting the named candidates, rejecting others."""

    def answer(request) -> RelevanceResult:
        return RelevanceResult(
            verdicts=[
                RelevanceVerdict(
                    candidate_id=candidate.candidate_id,
                    reason="Même aliment demandé.",
                    is_relevant=candidate.name in accepted_names,
                )
                for candidate in request.candidates
            ]
        )

    return answer


def accept_all(request) -> RelevanceResult:
    return RelevanceResult(
        verdicts=[
            RelevanceVerdict(
                candidate_id=candidate.candidate_id,
                reason="Produit pertinent.",
                is_relevant=True,
            )
            for candidate in request.candidates
        ]
    )


def reject_all(request) -> RelevanceResult:
    return RelevanceResult(
        verdicts=[
            RelevanceVerdict(
                candidate_id=candidate.candidate_id,
                reason="Autre catégorie alimentaire.",
                is_relevant=False,
            )
            for candidate in request.candidates
        ]
    )


def make_service(script: list, **kwargs) -> SemanticFilterService:
    return SemanticFilterService(
        classifier=ScriptedClassifier(script),
        semantic_filter=SemanticFilter(normalize=str.casefold),
        **kwargs,
    )


# ============================================================
# 1. THE FOUR OUTCOMES ARE DISTINGUISHABLE
# ============================================================

def test_success_is_reported_with_offers(offers):
    service = make_service([accept("Pommes de terre jaunes")])

    report = service.filter_offers("patates", offers, get_name)

    assert report.outcome is SemanticOutcome.SUCCESS
    assert report.succeeded is True
    assert report.needs_fallback is False
    assert report.error is None
    assert report.attempts == 1
    assert len(report.offers) == 2


def test_invalid_output_carries_no_offers(offers):
    service = make_service(
        [
            InvalidResponseError("schema violation"),
            InvalidResponseError("schema violation"),
        ]
    )

    report = service.filter_offers("patates", offers, get_name)

    assert report.outcome is SemanticOutcome.INVALID_OUTPUT
    assert report.offers == []
    assert report.verdicts == []
    assert report.needs_fallback is True
    assert "InvalidResponseError" in report.error


def test_api_failure_carries_no_offers(offers):
    service = make_service(
        [ProviderError("HTTP 503"), ProviderError("HTTP 503")]
    )

    report = service.filter_offers("patates", offers, get_name)

    assert report.outcome is SemanticOutcome.API_FAILURE
    assert report.offers == []
    assert report.verdicts == []
    assert report.needs_fallback is True


def test_nothing_to_classify_is_skipped(semantic_filter):
    service = make_service([])

    report = service.filter_offers("patates", [], get_name)

    assert report.outcome is SemanticOutcome.SKIPPED
    assert report.attempts == 0
    assert report.candidate_count == 0
    assert report.error is None
    # Nothing was asked of the provider.
    assert service.classifier.calls == 0
    # SKIPPED is not a failure: there was simply no candidate.
    assert report.needs_fallback is False


def test_the_four_outcomes_have_distinct_values():
    assert len({outcome.value for outcome in SemanticOutcome}) == 4


# ============================================================
# 2. THE HARD INVARIANT
# ============================================================

@pytest.mark.parametrize(
    "outcome",
    [
        SemanticOutcome.INVALID_OUTPUT,
        SemanticOutcome.API_FAILURE,
        SemanticOutcome.SKIPPED,
    ],
)
def test_a_non_success_report_cannot_carry_offers(outcome, offers):
    with pytest.raises(RelevanceValidationError):
        SemanticFilterReport(outcome=outcome, offers=list(offers))


@pytest.mark.parametrize(
    "outcome",
    [
        SemanticOutcome.INVALID_OUTPUT,
        SemanticOutcome.API_FAILURE,
        SemanticOutcome.SKIPPED,
    ],
)
def test_a_non_success_report_cannot_carry_verdicts(outcome):
    verdict = RelevanceVerdict(
        candidate_id="0",
        reason="Produit pertinent.",
        is_relevant=True,
    )

    with pytest.raises(RelevanceValidationError):
        SemanticFilterReport(outcome=outcome, verdicts=[verdict])


def test_rejecting_everything_is_a_success_not_a_failure(offers):
    # The distinction the pipeline turns on: "the model said no to all
    # of them" is an answer. It is NOT the same as "we have no answer",
    # and only `outcome` tells them apart — `offers` is empty in both.
    service = make_service([reject_all])

    report = service.filter_offers("patates", offers, get_name)

    assert report.outcome is SemanticOutcome.SUCCESS
    assert report.offers == []
    assert len(report.verdicts) == 3
    assert all(not verdict.is_relevant for verdict in report.verdicts)
    assert report.needs_fallback is False
    assert report.error is None


def test_an_empty_offer_list_is_indistinguishable_without_the_outcome(
    offers,
):
    rejected = make_service([reject_all]).filter_offers(
        "patates", offers, get_name
    )
    failed = make_service(
        [ProviderError("down"), ProviderError("down")]
    ).filter_offers("patates", offers, get_name)

    assert rejected.offers == failed.offers == []
    assert rejected.outcome is not failed.outcome
    assert rejected.succeeded and not failed.succeeded


# ============================================================
# 3. MALFORMED ANSWERS
# ============================================================

def invent_ids(request) -> RelevanceResult:
    return RelevanceResult(
        verdicts=[
            RelevanceVerdict(
                candidate_id=f"hallucinated-{index}",
                reason="Inventé.",
                is_relevant=True,
            )
            for index, _ in enumerate(request.candidates)
        ]
    )


def bracketed_ids(request) -> RelevanceResult:
    """The exact production failure: `[0]` instead of `0`."""

    return RelevanceResult(
        verdicts=[
            RelevanceVerdict(
                candidate_id=f"[{candidate.candidate_id}]",
                reason="Même aliment demandé.",
                is_relevant=True,
            )
            for candidate in request.candidates
        ]
    )


def drop_last_verdict(request) -> RelevanceResult:
    return RelevanceResult(
        verdicts=[
            RelevanceVerdict(
                candidate_id=candidate.candidate_id,
                reason="Produit pertinent.",
                is_relevant=True,
            )
            for candidate in request.candidates[:-1]
        ]
    )


def test_invented_candidate_ids_are_rejected(offers):
    service = make_service([invent_ids, invent_ids])

    report = service.filter_offers("patates", offers, get_name)

    assert report.outcome is SemanticOutcome.INVALID_OUTPUT
    assert report.offers == []
    assert "Unknown candidate IDs" in report.error


def test_the_bracketed_id_bug_is_caught_and_never_accepted(offers):
    # Reproduces runtime/evaluation/V2_claude_end_to_end_invalid_
    # responses.json: Claude echoed the display form `[0]` of a
    # candidate ID instead of the bare `0`. Those verdicts said
    # "relevant", so the dangerous failure mode would be accepting the
    # products behind IDs the model never actually named.
    service = make_service([bracketed_ids, bracketed_ids])

    report = service.filter_offers("patates", offers, get_name)

    assert report.outcome is SemanticOutcome.INVALID_OUTPUT
    assert report.offers == []
    assert report.verdicts == []
    assert "[0]" in report.error


def test_a_bracketed_id_reroll_recovers(offers):
    # The reason `InvalidResponseError` is retried at all: the bug is a
    # sampling accident, so a second identical request usually conforms.
    service = make_service([bracketed_ids, accept("Patates douces")])

    report = service.filter_offers("patates", offers, get_name)

    assert report.outcome is SemanticOutcome.SUCCESS
    assert report.attempts == 2
    assert [offer.name for offer in report.offers] == ["Patates douces"]


def test_a_missing_verdict_is_rejected(offers):
    service = make_service([drop_last_verdict, drop_last_verdict])

    report = service.filter_offers("patates", offers, get_name)

    assert report.outcome is SemanticOutcome.INVALID_OUTPUT
    assert "Missing candidate IDs" in report.error


def test_duplicate_verdicts_are_rejected(semantic_filter, offers):
    # Two verdicts for one candidate, which is how a conflicting
    # decision ("relevant" and "not relevant" for the same product)
    # reaches us. The contract rejects the answer rather than picking
    # one of the two.
    prepared = semantic_filter.prepare_request(
        "patates", offers, get_name
    )

    first = prepared.request.candidates[0].candidate_id

    result = RelevanceResult.model_construct(
        verdicts=[
            RelevanceVerdict(
                candidate_id=first,
                reason="Pertinent.",
                is_relevant=True,
            ),
            RelevanceVerdict(
                candidate_id=first,
                reason="Non pertinent.",
                is_relevant=False,
            ),
        ]
    )

    with pytest.raises(RelevanceValidationError, match="Duplicate"):
        semantic_filter.restore_offers(prepared, result)


def test_the_contract_itself_rejects_duplicate_verdict_ids():
    # Belt and braces: the schema refuses before the filter has to.
    with pytest.raises(ValueError):
        RelevanceResult(
            verdicts=[
                RelevanceVerdict(
                    candidate_id="0",
                    reason="Pertinent.",
                    is_relevant=True,
                ),
                RelevanceVerdict(
                    candidate_id="0",
                    reason="Non pertinent.",
                    is_relevant=False,
                ),
            ]
        )


def test_an_extra_unknown_id_alongside_valid_ones_is_rejected(
    semantic_filter,
    offers,
):
    prepared = semantic_filter.prepare_request(
        "patates", offers, get_name
    )

    result = RelevanceResult(
        verdicts=[
            RelevanceVerdict(
                candidate_id=candidate.candidate_id,
                reason="Pertinent.",
                is_relevant=True,
            )
            for candidate in prepared.request.candidates
        ]
        + [
            RelevanceVerdict(
                candidate_id="99",
                reason="Inventé.",
                is_relevant=True,
            )
        ]
    )

    with pytest.raises(RelevanceValidationError, match="Unknown"):
        semantic_filter.restore_offers(prepared, result)


# ============================================================
# 4. RETRY POLICY
# ============================================================

def test_a_provider_error_is_retried_within_budget(offers):
    service = make_service(
        [ProviderError("timeout"), accept_all],
        max_attempts=2,
    )

    report = service.filter_offers("patates", offers, get_name)

    assert report.outcome is SemanticOutcome.SUCCESS
    assert report.attempts == 2
    assert service.classifier.calls == 2


def test_an_invalid_response_is_retried_within_budget(offers):
    service = make_service(
        [InvalidResponseError("truncated"), accept_all],
        max_attempts=2,
    )

    report = service.filter_offers("patates", offers, get_name)

    assert report.outcome is SemanticOutcome.SUCCESS
    assert report.attempts == 2


def test_the_attempt_budget_is_respected(offers):
    service = make_service(
        [ProviderError("down")] * 3,
        max_attempts=3,
    )

    report = service.filter_offers("patates", offers, get_name)

    assert report.outcome is SemanticOutcome.API_FAILURE
    assert report.attempts == 3
    assert service.classifier.calls == 3
    assert "after 3 attempt(s)" in report.error


def test_a_single_attempt_means_no_retry(offers):
    service = make_service([ProviderError("down")], max_attempts=1)

    report = service.filter_offers("patates", offers, get_name)

    assert report.outcome is SemanticOutcome.API_FAILURE
    assert report.attempts == 1
    assert service.classifier.calls == 1


def test_a_credentials_error_is_never_retried(offers):
    service = make_service(
        [CredentialsError("no key")] + [accept_all] * 3,
        max_attempts=4,
    )

    report = service.filter_offers("patates", offers, get_name)

    assert report.outcome is SemanticOutcome.API_FAILURE
    assert report.attempts == 1
    assert service.classifier.calls == 1
    assert report.offers == []


def test_the_last_failure_class_decides_the_outcome(offers):
    # An API failure followed by an unusable answer is reported as
    # INVALID_OUTPUT: the provider did reach us in the end.
    service = make_service(
        [ProviderError("timeout"), InvalidResponseError("refusal")],
        max_attempts=2,
    )

    report = service.filter_offers("patates", offers, get_name)

    assert report.outcome is SemanticOutcome.INVALID_OUTPUT


def test_an_unexpected_exception_propagates(offers):
    # Never recoded as "nothing relevant": an unknown fault must crash.
    service = make_service([RuntimeError("segfault-ish")])

    with pytest.raises(RuntimeError, match="segfault-ish"):
        service.filter_offers("patates", offers, get_name)


def test_an_invalid_attempt_budget_is_rejected():
    with pytest.raises(ValueError, match="max_attempts"):
        SemanticFilterService(classifier=object(), max_attempts=0)


def test_a_negative_backoff_is_rejected():
    with pytest.raises(ValueError, match="backoff"):
        SemanticFilterService(classifier=object(), backoff_s=-1.0)


def test_backoff_is_disabled_by_default():
    assert SemanticFilterService(classifier=object()).backoff_s == 0.0


def test_an_empty_query_is_a_caller_error(offers):
    service = make_service([])

    with pytest.raises(ValueError, match="Empty semantic query"):
        service.filter_offers("   ", offers, get_name)


# ============================================================
# 5. CANDIDATES, OFFERS AND RESTORATION
# ============================================================

def test_candidates_are_deduplicated_by_normalized_name(
    semantic_filter,
    offers,
):
    prepared = semantic_filter.prepare_request(
        "patates", offers, get_name
    )

    # Four offers, three distinct names.
    assert len(prepared.request.candidates) == 3
    assert len(offers) == 4


def test_one_accepted_candidate_restores_every_store_offer(offers):
    service = make_service([accept("Pommes de terre jaunes")])

    report = service.filter_offers("patates", offers, get_name)

    assert {offer.store for offer in report.offers} == {
        "EcoMax",
        "Rabais_Plus",
    }
    assert {offer.price for offer in report.offers} == {"4.89", "4.49"}


def test_restoration_preserves_the_original_objects(offers):
    service = make_service([accept_all])

    report = service.filter_offers("patates", offers, get_name)

    assert all(restored in offers for restored in report.offers)
    assert len(report.offers) == len(offers)


def test_case_differences_collapse_into_one_candidate(semantic_filter):
    duplicates = [
        Offer("EcoMax", "Patates douces", "1.99"),
        Offer("Rabais_Plus", "patates douces", "1.79"),
    ]

    prepared = semantic_filter.prepare_request(
        "patates", duplicates, get_name
    )

    assert len(prepared.request.candidates) == 1
    assert len(prepared.offer_mapping[
        prepared.request.candidates[0].candidate_id
    ]) == 2


def test_an_empty_normalized_name_is_a_caller_error(semantic_filter):
    with pytest.raises(ValueError, match="Empty normalized name"):
        semantic_filter.prepare_request(
            "patates",
            [Offer("EcoMax", "   ", "1.00")],
            get_name,
        )


def test_the_candidate_count_is_reported(offers):
    service = make_service([accept_all])

    report = service.filter_offers("patates", offers, get_name)

    assert report.candidate_count == 3


def test_metadata_is_carried_through_on_success(offers):
    service = make_service([accept_all])

    report = service.filter_offers("patates", offers, get_name)

    assert isinstance(report.metadata, CallMetadata)
    assert report.metadata.provider == "scripted"


def test_metadata_is_carried_through_on_failure(offers):
    service = make_service([ProviderError("down")], max_attempts=1)

    report = service.filter_offers("patates", offers, get_name)

    assert isinstance(report.metadata, CallMetadata)


def test_a_classifier_without_metadata_is_tolerated(offers):
    class Bare:
        def classify(self, request):
            return accept_all(request)

    service = SemanticFilterService(classifier=Bare())

    report = service.filter_offers("patates", offers, get_name)

    assert report.outcome is SemanticOutcome.SUCCESS
    assert report.metadata is None


def test_the_report_is_loggable(offers):
    service = make_service([accept("Patates douces")])

    params = service.filter_offers(
        "patates", offers, get_name
    ).as_params()

    assert params["semantic_outcome"] == "success"
    assert params["semantic_candidate_count"] == 3
    assert params["semantic_relevant_count"] == 1
    assert params["semantic_offer_count"] == 1
    assert params["semantic_error"] is None


# ============================================================
# 6. CONFIGURATION-DRIVEN SELECTION
# ============================================================

@pytest.mark.parametrize(
    ("provider", "version"),
    [
        (PROVIDER_CLAUDE, "v1"),
        (PROVIDER_CLAUDE, "v2"),
        (PROVIDER_JEV, "v1"),
        (PROVIDER_JEV, "v2"),
    ],
)
def test_every_published_prompt_version_loads(provider, version):
    text = load_prompt_text(provider, version)

    assert text.strip()
    assert "{{query}}" in text
    assert "{{candidates}}" in text


def test_the_two_providers_use_different_prompt_files():
    assert prompt_path(PROVIDER_CLAUDE, "v2") != prompt_path(
        PROVIDER_JEV, "v2"
    )


def test_a_published_version_is_never_overwritten():
    # v1 and v2 are separate files, so an evaluation can still read the
    # original prompt after the corrected one ships.
    assert load_prompt_text(PROVIDER_CLAUDE, "v1") != load_prompt_text(
        PROVIDER_CLAUDE, "v2"
    )


def test_the_corrected_prompt_states_the_bare_id_rule():
    # The fix for the `[0]` production bug must be *in* the prompt, not
    # only in the validator.
    text = load_prompt_text(PROVIDER_CLAUDE, "v2")

    assert "candidate_id" in text
    assert "[0]" in text


def test_an_unknown_prompt_version_is_an_error():
    with pytest.raises(FileNotFoundError):
        load_prompt_text(PROVIDER_CLAUDE, "v99")


@pytest.mark.parametrize(
    "provider",
    ["CLAUDE", " claude ", "Jev"],
)
def test_provider_names_are_normalized(provider):
    assert normalize_provider(provider) in (
        PROVIDER_CLAUDE,
        PROVIDER_JEV,
    )


@pytest.mark.parametrize("provider", ["openai", "", "   ", "gpt"])
def test_an_unknown_provider_is_rejected(provider):
    with pytest.raises(ValueError, match="Unknown semantic provider"):
        normalize_provider(provider)


def test_an_unknown_provider_is_rejected_in_the_config():
    with pytest.raises(ValueError):
        SemanticModelConfig(provider="openai")


def test_the_default_config_is_claude_on_the_current_prompt():
    config = SemanticModelConfig()

    assert config.provider == PROVIDER_CLAUDE
    assert config.prompt_version == DEFAULT_PROMPT_VERSION


def test_the_config_is_loggable_and_secret_free():
    params = SemanticModelConfig(
        provider=PROVIDER_JEV,
        threshold=0.6,
    ).as_params()

    assert params["semantic_provider"] == PROVIDER_JEV
    assert params["semantic_threshold"] == 0.6
    assert not any("key" in name.lower() for name in params)


def test_injecting_a_classifier_builds_nothing_and_reads_no_prompt(
    offers,
):
    # With a classifier supplied, `build_semantic_service` must not
    # touch a prompt file, construct a client or read a credential.
    # `no_ambient_credentials` in conftest has already removed the keys,
    # so a real client construction would be visible as an error.
    classifier = ScriptedClassifier([accept_all])

    service = build_semantic_service(
        config=SemanticModelConfig(prompt_version="v99-does-not-exist"),
        classifier=classifier,
    )

    report = service.filter_offers("patates", offers, get_name)

    assert report.outcome is SemanticOutcome.SUCCESS
    assert service.classifier is classifier


def test_importing_the_module_constructs_no_client():
    # The provider adapters are imported lazily inside
    # `build_classifier`, so importing `semantic_filter` must not pull
    # in the Anthropic SDK or read a credential.
    import src.alpha.tools.semantic_filter as module

    assert "anthropic" not in dir(module)
    assert module.SUPPORTED_PROVIDERS == (PROVIDER_CLAUDE, PROVIDER_JEV)


def test_service_options_come_from_the_config(offers):
    service = build_semantic_service(
        config=SemanticModelConfig(max_attempts=5, backoff_s=0.0),
        classifier=ScriptedClassifier([accept_all]),
    )

    assert service.max_attempts == 5
    assert service.backoff_s == 0.0


def test_the_default_filter_deduplicates_on_the_exact_name(offers):
    # No `semantic_filter` passed: the identity normalizer is used, so
    # "Patates douces" and "patates douces" stay two candidates.
    service = SemanticFilterService(
        classifier=ScriptedClassifier([accept_all])
    )

    report = service.filter_offers(
        "patates",
        [
            Offer("EcoMax", "Patates douces", "1.99"),
            Offer("Rabais_Plus", "patates douces", "1.79"),
        ],
        get_name,
    )

    assert report.candidate_count == 2
