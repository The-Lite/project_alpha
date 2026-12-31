"""
Unit tests for the semantic relevance classifiers.

Every provider call is mocked: no test in this file reaches a
network or spends money. The Claude tests inject a fake SDK
client, the Jev tests inject a fake transport callable, and in
both cases no credential is read.

The tests assert the behaviour the project depends on:

- A valid answer produces exactly one verdict per candidate.
- A missing, unknown or duplicate candidate ID is an error, never
  a silently accepted or rejected candidate.
- An API failure raises instead of becoming a negative
  classification.
- The prompt is injected, never hardcoded in the adapters.

They reuse the real `SemanticFilter`, so candidate
deduplication, validation and offer restoration are exercised
together with the models.
"""

import json
import sys

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

for entry in (str(ROOT), str(ROOT / "src")):
    if entry not in sys.path:
        sys.path.insert(0, entry)

from src.alpha.models.common import (  # noqa: E402
    CredentialsError,
    InvalidResponseError,
    ProviderError,
)
from src.alpha.models.jev import (  # noqa: E402
    REASON_PLACEHOLDER_PREFIX,
    JevConfig,
    JevPromptTemplate,
    JevRelevanceClassifier,
)
from src.alpha.schemas.schema_relevance import (  # noqa: E402
    RelevanceResult,
    RelevanceVerdict,
)
from src.alpha.tools.search import ProductSearch  # noqa: E402
from src.alpha.tools.semantic_filter import (  # noqa: E402
    RelevanceValidationError,
    SemanticFilter,
)

PROMPTS = ROOT / "training" / "prompts"
DATASET = ROOT / "training" / "datasets" / "semantic_relevance.jsonl"


# ============================================================
# FIXTURES
# ============================================================

@pytest.fixture(scope="session")
def claude_prompt() -> str:
    return (PROMPTS / "semantic_relevance_v1.txt").read_text(
        encoding="utf-8"
    )


@pytest.fixture(scope="session")
def jev_prompt() -> str:
    return (PROMPTS / "semantic_relevance_jev_v1.txt").read_text(
        encoding="utf-8"
    )


@pytest.fixture
def semantic_filter() -> SemanticFilter:
    """The real filter, with the real normalization function."""

    return SemanticFilter(normalize=ProductSearch._normalize)


@pytest.fixture
def offers() -> list[tuple[str, str]]:
    """Offers for « lait », including one lexical collision."""

    return [
        ("EcoMax", "Lait 2 %"),
        ("Rabais_Plus", "LAIT 2 %"),
        ("FamiliPrix", "Laitue romaine"),
    ]


@pytest.fixture
def prepared(semantic_filter, offers):
    """A prepared request: 3 offers deduplicated to 2 candidates."""

    return semantic_filter.prepare_request(
        "lait",
        offers,
        get_name=lambda offer: offer[1],
    )


@pytest.fixture
def request_ids(prepared) -> list[str]:
    return [
        candidate.candidate_id
        for candidate in prepared.request.candidates
    ]


@pytest.fixture
def claude_module():
    """Skip the Claude tests when the SDK is not installed."""

    pytest.importorskip(
        "anthropic",
        reason="pip install anthropic to run the Claude adapter tests",
    )

    from src.alpha.models import claude

    return claude


# ============================================================
# TEST DOUBLES
# ============================================================

class FakeUsage:
    def __init__(self, input_tokens, output_tokens):
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens
        self.cache_read_input_tokens = None


class FakeResponse:
    """Stands in for an Anthropic parsed message."""

    def __init__(
        self,
        parsed_output,
        stop_reason="end_turn",
        input_tokens=120,
        output_tokens=45,
        model="anthropic/claude-opus-5.5",
    ):
        self.parsed_output = parsed_output
        self.stop_reason = stop_reason
        self.model = model
        self.usage = FakeUsage(input_tokens, output_tokens)


class FakeMessages:
    def __init__(self, result=None, error=None):
        self._result = result
        self._error = error
        self.calls: list[dict] = []

    def parse(self, **kwargs):
        self.calls.append(kwargs)

        if self._error is not None:
            raise self._error

        return self._result


class FakeClient:
    """An Anthropic client that never touches the network."""

    def __init__(self, result=None, error=None):
        self.messages = FakeMessages(result=result, error=error)


def make_sdk_error(error_class, message="mocked failure", **attributes):
    """
    Build an SDK exception without invoking its constructor.

    The Anthropic SDK's error constructors require real request
    and response objects. Bypassing `__init__` keeps these tests
    independent of the SDK's internal constructor signatures.
    """

    error = error_class.__new__(error_class)
    Exception.__init__(error, message)

    for name, value in attributes.items():
        object.__setattr__(error, name, value)

    return error


def jev_transport(probabilities: dict[str, float]):
    """
    A fake Jev decision endpoint.

    `probabilities` maps a candidate *name* to its `P(true)`, so a
    test states expected behaviour per product rather than per
    question index. Matching uses the quoted name the question
    template emits, so one product name cannot match another
    product that merely contains it as a prefix.
    """

    def transport(payload: dict) -> dict:

        answers = []

        for question in payload["questions"]:

            probability = 0.0

            for name, value in probabilities.items():
                if f"\u00ab {name} \u00bb" in question["instructions"]:
                    probability = value
                    break

            answers.append(
                {
                    "type": "predicate",
                    "name": question["name"],
                    "probability": probability,
                }
            )

        return {
            "model": "typesafe-ai/jev-1.16.0",
            "answers": answers,
            "usage": {"input_tokens": 282, "output_tokens": 20},
            "provider_metadata": {
                "gateway": {
                    "cost": "0.000011844",
                    "generationId": "gen_test",
                    "routing": {"finalProvider": "typesafe-ai"},
                }
            },
        }

    return transport


def static_transport(response: dict):
    """A fake Jev endpoint returning one fixed payload."""

    return lambda payload: response


def accept_all(request_ids: list[str]) -> RelevanceResult:
    return RelevanceResult(
        verdicts=[
            RelevanceVerdict(
                candidate_id=candidate_id,
                is_relevant=True,
                reason="Correspond au produit demandé.",
            )
            for candidate_id in request_ids
        ]
    )


# ============================================================
# 1. VALID RESPONSES
# ============================================================

def test_claude_valid_response(
    claude_module, claude_prompt, prepared, request_ids
):
    expected = RelevanceResult(
        verdicts=[
            RelevanceVerdict(
                candidate_id=request_ids[0],
                is_relevant=True,
                reason="Lait demandé, lait proposé.",
            ),
            RelevanceVerdict(
                candidate_id=request_ids[1],
                is_relevant=False,
                reason="Collision lexicale avec laitue.",
            ),
        ]
    )

    classifier = claude_module.ClaudeRelevanceClassifier(
        prompt_template=claude_prompt,
        client=FakeClient(result=FakeResponse(expected)),
    )

    result = classifier.classify(prepared.request)

    assert len(result.verdicts) == len(prepared.request.candidates)
    assert [v.candidate_id for v in result.verdicts] == request_ids
    assert result.verdicts[0].is_relevant is True
    assert result.verdicts[1].is_relevant is False


def test_jev_valid_response(jev_prompt, prepared, request_ids):
    classifier = JevRelevanceClassifier(
        prompt_template=jev_prompt,
        transport=jev_transport(
            {"Lait 2 %": 0.97, "Laitue romaine": 0.02}
        ),
    )

    result = classifier.classify(prepared.request)
    verdicts = {v.candidate_id: v for v in result.verdicts}

    assert set(verdicts) == set(request_ids)
    assert verdicts[request_ids[0]].is_relevant is True
    assert verdicts[request_ids[1]].is_relevant is False


def test_jev_reason_is_a_labelled_placeholder(jev_prompt, prepared):
    """Jev emits no text, so no explanation is attributed to it."""

    classifier = JevRelevanceClassifier(
        prompt_template=jev_prompt,
        transport=jev_transport({"Lait 2 %": 0.97}),
    )

    result = classifier.classify(prepared.request)

    for verdict in result.verdicts:
        assert verdict.reason.startswith(REASON_PLACEHOLDER_PREFIX)
        assert "P(pertinent)=" in verdict.reason


def test_both_classifiers_restore_the_same_offers(
    claude_module,
    claude_prompt,
    jev_prompt,
    semantic_filter,
    prepared,
    request_ids,
):
    """An accepted candidate restores every offer behind it."""

    expected = RelevanceResult(
        verdicts=[
            RelevanceVerdict(
                candidate_id=request_ids[0],
                is_relevant=True,
                reason="Lait.",
            ),
            RelevanceVerdict(
                candidate_id=request_ids[1],
                is_relevant=False,
                reason="Laitue.",
            ),
        ]
    )

    classifiers = [
        claude_module.ClaudeRelevanceClassifier(
            prompt_template=claude_prompt,
            client=FakeClient(result=FakeResponse(expected)),
        ),
        JevRelevanceClassifier(
            prompt_template=jev_prompt,
            transport=jev_transport(
                {"Lait 2 %": 0.97, "Laitue romaine": 0.02}
            ),
        ),
    ]

    for classifier in classifiers:

        result = classifier.classify(prepared.request)
        restored = semantic_filter.restore_offers(prepared, result)

        # Two stores sell the same deduplicated product.
        assert sorted(store for store, _ in restored) == [
            "EcoMax",
            "Rabais_Plus",
        ]


# ============================================================
# 2. MISSING VERDICT IDS
# ============================================================

def test_claude_missing_verdict_id(
    claude_module, claude_prompt, prepared, request_ids
):
    incomplete = RelevanceResult(
        verdicts=[
            RelevanceVerdict(
                candidate_id=request_ids[0],
                is_relevant=True,
                reason="Lait.",
            )
        ]
    )

    classifier = claude_module.ClaudeRelevanceClassifier(
        prompt_template=claude_prompt,
        client=FakeClient(result=FakeResponse(incomplete)),
    )

    with pytest.raises(InvalidResponseError, match="Missing candidate IDs"):
        classifier.classify(prepared.request)


def test_jev_missing_answer(jev_prompt, prepared):
    classifier = JevRelevanceClassifier(
        prompt_template=jev_prompt,
        transport=static_transport(
            {
                "answers": [
                    {"type": "predicate", "name": "c0", "probability": 0.9}
                ],
                "usage": {},
                "provider_metadata": {},
            }
        ),
    )

    with pytest.raises(InvalidResponseError, match="did not answer"):
        classifier.classify(prepared.request)


# ============================================================
# 3. UNKNOWN CANDIDATE IDS
# ============================================================

def test_claude_hallucinated_candidate_id(
    claude_module, claude_prompt, prepared, request_ids
):
    hallucinated = RelevanceResult(
        verdicts=[
            RelevanceVerdict(
                candidate_id=request_ids[0],
                is_relevant=True,
                reason="Lait.",
            ),
            RelevanceVerdict(
                candidate_id=request_ids[1],
                is_relevant=False,
                reason="Laitue.",
            ),
            RelevanceVerdict(
                candidate_id="invente-42",
                is_relevant=True,
                reason="Produit inexistant.",
            ),
        ]
    )

    classifier = claude_module.ClaudeRelevanceClassifier(
        prompt_template=claude_prompt,
        client=FakeClient(result=FakeResponse(hallucinated)),
    )

    with pytest.raises(InvalidResponseError, match="Unknown candidate IDs"):
        classifier.classify(prepared.request)


def test_filter_rejects_unknown_ids_directly(semantic_filter, prepared):
    """The shared validation path is reused, not reimplemented."""

    rogue = RelevanceResult(
        verdicts=[
            RelevanceVerdict(
                candidate_id="999",
                is_relevant=True,
                reason="Inconnu.",
            )
        ]
    )

    with pytest.raises(RelevanceValidationError):
        semantic_filter.validate_result(prepared.request, rogue)


# ============================================================
# 4. DUPLICATE CANDIDATE IDS
# ============================================================

def test_duplicate_ids_rejected_by_the_contract(request_ids):
    """`RelevanceResult` itself forbids duplicate verdicts."""

    with pytest.raises(ValueError, match="Verdict IDs must be unique"):
        RelevanceResult(
            verdicts=[
                RelevanceVerdict(
                    candidate_id=request_ids[0],
                    is_relevant=True,
                    reason="A.",
                ),
                RelevanceVerdict(
                    candidate_id=request_ids[0],
                    is_relevant=False,
                    reason="B.",
                ),
            ]
        )


def test_claude_duplicate_ids_in_raw_output(
    claude_module, claude_prompt, prepared, request_ids
):
    """A duplicate reaching the adapter as raw JSON is still rejected."""

    raw = {
        "verdicts": [
            {
                "candidate_id": request_ids[0],
                "is_relevant": True,
                "reason": "A.",
            },
            {
                "candidate_id": request_ids[0],
                "is_relevant": False,
                "reason": "B.",
            },
        ]
    }

    classifier = claude_module.ClaudeRelevanceClassifier(
        prompt_template=claude_prompt,
        client=FakeClient(result=FakeResponse(raw)),
    )

    with pytest.raises(InvalidResponseError):
        classifier.classify(prepared.request)


def test_jev_duplicate_answers(jev_prompt, prepared):
    classifier = JevRelevanceClassifier(
        prompt_template=jev_prompt,
        transport=static_transport(
            {
                "answers": [
                    {"type": "predicate", "name": "c0", "probability": 0.9},
                    {"type": "predicate", "name": "c0", "probability": 0.1},
                ],
                "usage": {},
                "provider_metadata": {},
            }
        ),
    )

    with pytest.raises(InvalidResponseError, match="duplicate"):
        classifier.classify(prepared.request)


# ============================================================
# 5. INVALID STRUCTURED OUTPUTS
# ============================================================

def test_claude_no_parsed_output(claude_module, claude_prompt, prepared):
    classifier = claude_module.ClaudeRelevanceClassifier(
        prompt_template=claude_prompt,
        client=FakeClient(result=FakeResponse(None)),
    )

    with pytest.raises(InvalidResponseError, match="no parsed structured"):
        classifier.classify(prepared.request)


def test_claude_truncated_response_is_not_parsed(
    claude_module, claude_prompt, prepared, request_ids
):
    """A `max_tokens` cut cannot be trusted to satisfy the schema."""

    partial = RelevanceResult(
        verdicts=[
            RelevanceVerdict(
                candidate_id=request_ids[0],
                is_relevant=True,
                reason="Lait.",
            )
        ]
    )

    classifier = claude_module.ClaudeRelevanceClassifier(
        prompt_template=claude_prompt,
        client=FakeClient(
            result=FakeResponse(partial, stop_reason="max_tokens")
        ),
    )

    with pytest.raises(InvalidResponseError, match="max_tokens"):
        classifier.classify(prepared.request)


def test_claude_refusal_is_not_parsed(
    claude_module, claude_prompt, prepared, request_ids
):
    classifier = claude_module.ClaudeRelevanceClassifier(
        prompt_template=claude_prompt,
        client=FakeClient(
            result=FakeResponse(
                accept_all(request_ids), stop_reason="refusal"
            )
        ),
    )

    with pytest.raises(InvalidResponseError, match="refusal"):
        classifier.classify(prepared.request)


def test_claude_schema_violation(claude_module, claude_prompt, prepared):
    classifier = claude_module.ClaudeRelevanceClassifier(
        prompt_template=claude_prompt,
        client=FakeClient(result=FakeResponse({"not_verdicts": []})),
    )

    with pytest.raises(InvalidResponseError):
        classifier.classify(prepared.request)


@pytest.mark.parametrize(
    "answers",
    [
        pytest.param("not-a-list", id="answers_not_a_list"),
        pytest.param(
            [
                {"type": "predicate", "name": "c0", "probability": "haut"},
                {"type": "predicate", "name": "c1", "probability": 0.1},
            ],
            id="probability_not_numeric",
        ),
        pytest.param(
            [
                {"type": "predicate", "name": "c0", "probability": 1.4},
                {"type": "predicate", "name": "c1", "probability": 0.1},
            ],
            id="probability_out_of_range",
        ),
        pytest.param(
            [
                {"type": "refusal", "name": "c0"},
                {"type": "predicate", "name": "c1", "probability": 0.1},
            ],
            id="question_refused",
        ),
        pytest.param(["oops", "oops"], id="answer_not_an_object"),
    ],
)
def test_jev_invalid_answers(jev_prompt, prepared, answers):
    """None of these become an ordinary negative classification."""

    classifier = JevRelevanceClassifier(
        prompt_template=jev_prompt,
        transport=static_transport(
            {"answers": answers, "usage": {}, "provider_metadata": {}}
        ),
    )

    with pytest.raises(InvalidResponseError):
        classifier.classify(prepared.request)


# ============================================================
# 6. ALL CANDIDATES REJECTED
# ============================================================

def test_claude_all_candidates_rejected(
    claude_module, claude_prompt, semantic_filter, prepared, request_ids
):
    """Rejecting everything is a valid answer, not a failure."""

    rejected = RelevanceResult(
        verdicts=[
            RelevanceVerdict(
                candidate_id=candidate_id,
                is_relevant=False,
                reason="Aucun rapport avec la requête.",
            )
            for candidate_id in request_ids
        ]
    )

    classifier = claude_module.ClaudeRelevanceClassifier(
        prompt_template=claude_prompt,
        client=FakeClient(result=FakeResponse(rejected)),
    )

    result = classifier.classify(prepared.request)

    assert all(not verdict.is_relevant for verdict in result.verdicts)
    assert semantic_filter.restore_offers(prepared, result) == []


def test_jev_all_candidates_rejected(jev_prompt, semantic_filter, prepared):
    classifier = JevRelevanceClassifier(
        prompt_template=jev_prompt,
        transport=jev_transport({}),
    )

    result = classifier.classify(prepared.request)

    assert all(not verdict.is_relevant for verdict in result.verdicts)
    assert semantic_filter.restore_offers(prepared, result) == []
    assert classifier.last_call.api_calls == 1


# ============================================================
# 7. API ERRORS
# ============================================================

@pytest.mark.parametrize(
    "error_name,attributes,expected",
    [
        ("AuthenticationError", {}, "credential"),
        ("BadRequestError", {}, "rejected the request"),
        ("RateLimitError", {}, "rate limited"),
        ("APIConnectionError", {}, "Could not reach"),
        ("APIStatusError", {"status_code": 503}, "HTTP 503"),
    ],
)
def test_claude_api_errors(
    claude_module, claude_prompt, prepared, error_name, attributes, expected
):
    import anthropic

    error = make_sdk_error(getattr(anthropic, error_name), **attributes)

    classifier = claude_module.ClaudeRelevanceClassifier(
        prompt_template=claude_prompt,
        client=FakeClient(error=error),
    )

    with pytest.raises(ProviderError, match=expected):
        classifier.classify(prepared.request)


def test_jev_provider_error_propagates(jev_prompt, prepared):
    def failing(payload):
        raise ProviderError("Jev returned HTTP 502.")

    classifier = JevRelevanceClassifier(
        prompt_template=jev_prompt,
        transport=failing,
    )

    with pytest.raises(ProviderError, match="502"):
        classifier.classify(prepared.request)


def test_jev_non_json_body(jev_prompt, prepared):
    def failing(payload):
        raise InvalidResponseError("Jev returned a non-JSON body: boom")

    classifier = JevRelevanceClassifier(
        prompt_template=jev_prompt,
        transport=failing,
    )

    with pytest.raises(InvalidResponseError):
        classifier.classify(prepared.request)


# ============================================================
# 8. TIMEOUT AND RETRY HANDLING
# ============================================================

def test_claude_timeout(claude_module, claude_prompt, prepared):
    import anthropic

    classifier = claude_module.ClaudeRelevanceClassifier(
        prompt_template=claude_prompt,
        client=FakeClient(error=make_sdk_error(anthropic.APITimeoutError)),
    )

    with pytest.raises(ProviderError, match="timed out"):
        classifier.classify(prepared.request)


def _force_http_path(classifier, handler):
    """
    Route a classifier through its retry loop with a stub attempt.

    The injected transport bypasses retries by design, so these
    tests restore the HTTP path and replace only the single-attempt
    method. No credential and no socket are involved.
    """

    classifier._transport = None
    classifier._api_key = "test-key-not-a-real-credential"
    classifier._post = handler


def test_jev_retries_transient_failures_then_gives_up(jev_prompt, prepared):
    """Transient failures are retried a bounded number of times."""

    classifier = JevRelevanceClassifier(
        prompt_template=jev_prompt,
        config=JevConfig(max_retries=2, backoff_s=0.0),
        transport=jev_transport({}),
    )

    attempts = {"count": 0}

    def always_timing_out(url, body):
        attempts["count"] += 1
        error = ProviderError("Jev request timed out after 120.0s.")
        error.retryable = True
        raise error

    _force_http_path(classifier, always_timing_out)

    with pytest.raises(ProviderError, match="after 3 attempts"):
        classifier.classify(prepared.request)

    assert attempts["count"] == 3


def test_jev_does_not_retry_a_bad_request(jev_prompt, prepared):
    """A 400 is a permanent fault and must not be retried."""

    classifier = JevRelevanceClassifier(
        prompt_template=jev_prompt,
        config=JevConfig(max_retries=3, backoff_s=0.0),
        transport=jev_transport({}),
    )

    attempts = {"count": 0}

    def bad_request(url, body):
        attempts["count"] += 1
        error = ProviderError("Jev returned HTTP 400.")
        error.retryable = False
        raise error

    _force_http_path(classifier, bad_request)

    with pytest.raises(ProviderError, match="HTTP 400"):
        classifier.classify(prepared.request)

    assert attempts["count"] == 1


def test_jev_retry_succeeds_on_a_later_attempt(
    jev_prompt, prepared, request_ids
):
    classifier = JevRelevanceClassifier(
        prompt_template=jev_prompt,
        config=JevConfig(max_retries=2, backoff_s=0.0),
        transport=jev_transport({}),
    )

    attempts = {"count": 0}
    succeed = jev_transport({"Lait 2 %": 0.97, "Laitue romaine": 0.02})

    def flaky(url, body):
        attempts["count"] += 1

        if attempts["count"] == 1:
            error = ProviderError("Jev returned HTTP 503.")
            error.retryable = True
            raise error

        return succeed(json.loads(body.decode("utf-8")))

    _force_http_path(classifier, flaky)

    result = classifier.classify(prepared.request)

    assert attempts["count"] == 2
    assert len(result.verdicts) == len(request_ids)


# ============================================================
# 9. PROVIDER CONFIGURATION
# ============================================================

def test_jev_configuration_is_injectable(jev_prompt, prepared, request_ids):
    config = JevConfig(
        model="typesafe-ai/jev-1.14.0",
        threshold=0.99,
        max_retries=0,
    )

    classifier = JevRelevanceClassifier(
        prompt_template=jev_prompt,
        config=config,
        transport=jev_transport({"Lait 2 %": 0.97}),
    )

    result = classifier.classify(prepared.request)
    verdicts = {v.candidate_id: v for v in result.verdicts}

    # 0.97 sits below the raised threshold.
    assert verdicts[request_ids[0]].is_relevant is False
    assert classifier.last_call.model_requested == "typesafe-ai/jev-1.14.0"
    assert config.as_params()["threshold"] == 0.99
    assert config.as_params()["max_retries"] == 0


def test_claude_configuration_is_injectable(claude_module, claude_prompt):
    config = claude_module.ClaudeConfig(
        model="anthropic/claude-haiku-5.5",
        max_tokens=512,
        max_retries=0,
    )

    classifier = claude_module.ClaudeRelevanceClassifier(
        prompt_template=claude_prompt,
        config=config,
        client=FakeClient(result=FakeResponse(None)),
    )

    params = config.as_params()

    assert classifier.config.model == "anthropic/claude-haiku-5.5"
    assert params["model"] == "anthropic/claude-haiku-5.5"
    assert params["max_tokens"] == 512
    assert "retry_policy" in params
    assert "api_key" not in params


def test_no_credential_is_ever_logged(jev_prompt, monkeypatch):
    """Loggable parameters must not carry the secret itself."""

    monkeypatch.setenv("AI_GATEWAY_API_KEY", "super-secret-value")

    classifier = JevRelevanceClassifier(prompt_template=jev_prompt)
    params = classifier.config.as_params()

    assert "super-secret-value" not in json.dumps(params)


def test_missing_credentials_raise_before_any_request(
    monkeypatch, jev_prompt
):
    """A missing key fails at construction, not mid-experiment."""

    monkeypatch.delenv("AI_GATEWAY_API_KEY", raising=False)

    with pytest.raises(CredentialsError, match="AI_GATEWAY_API_KEY"):
        JevRelevanceClassifier(prompt_template=jev_prompt)


def test_usage_latency_and_cost_are_captured(jev_prompt, prepared):
    classifier = JevRelevanceClassifier(
        prompt_template=jev_prompt,
        transport=jev_transport({"Lait 2 %": 0.97}),
    )

    classifier.classify(prepared.request)
    call = classifier.last_call

    assert call.input_tokens == 282
    assert call.output_tokens == 20
    assert call.latency_s >= 0.0
    assert call.model_reported == "typesafe-ai/jev-1.16.0"
    # The gateway bills the call, so this cost is actual.
    assert call.cost_is_estimated is False
    assert call.cost_usd == pytest.approx(0.000011844)


def test_claude_cost_is_marked_as_estimated(
    claude_module, claude_prompt, prepared, request_ids
):
    """Claude reports tokens, not money: cost is derived, not billed."""

    classifier = claude_module.ClaudeRelevanceClassifier(
        prompt_template=claude_prompt,
        config=claude_module.ClaudeConfig(
            price_per_mtok_input=4.0,
            price_per_mtok_output=20.0,
        ),
        client=FakeClient(result=FakeResponse(accept_all(request_ids))),
    )

    classifier.classify(prepared.request)
    call = classifier.last_call

    assert call.cost_is_estimated is True
    assert call.cost_usd == pytest.approx(
        (120 * 4.0 + 45 * 20.0) / 1_000_000
    )


def test_claude_cost_is_unavailable_without_published_rates(
    claude_module, claude_prompt, prepared, request_ids
):
    """An unknown cost stays unavailable; it is never reported as zero."""

    classifier = claude_module.ClaudeRelevanceClassifier(
        prompt_template=claude_prompt,
        client=FakeClient(result=FakeResponse(accept_all(request_ids))),
    )

    classifier.classify(prepared.request)

    assert classifier.last_call.cost_usd is None
    assert classifier.last_call.cost_is_estimated is None


# ============================================================
# 10. PROMPT INJECTION INTO THE CLASSIFIER
# ============================================================

def test_claude_uses_the_injected_prompt(
    claude_module, prepared, request_ids
):
    """The prompt is injected, never hardcoded inside claude.py."""

    template = (
        "GABARIT DE TEST\n"
        "Requête: {{query}}\n"
        "Candidats:\n{{candidates}}\n"
    )

    client = FakeClient(result=FakeResponse(accept_all(request_ids)))

    classifier = claude_module.ClaudeRelevanceClassifier(
        prompt_template=template,
        client=client,
        prompt_uri="prompts:/alpha-semantic-relevance/1",
    )

    classifier.classify(prepared.request)

    prompt = client.messages.calls[0]["messages"][0]["content"]

    assert "GABARIT DE TEST" in prompt
    assert "Requête: lait" in prompt
    assert "Lait 2 %" in prompt
    assert "Laitue romaine" in prompt
    assert "{{" not in prompt
    assert classifier.last_call.extra["prompt_uri"] == (
        "prompts:/alpha-semantic-relevance/1"
    )


def test_claude_sends_the_contract_as_output_format(
    claude_module, claude_prompt, prepared, request_ids
):
    """Native structured output uses the existing Pydantic contract."""

    client = FakeClient(result=FakeResponse(accept_all(request_ids)))

    classifier = claude_module.ClaudeRelevanceClassifier(
        prompt_template=claude_prompt,
        client=client,
    )

    classifier.classify(prepared.request)

    assert client.messages.calls[0]["output_format"] is RelevanceResult


def test_jev_uses_the_injected_prompt(jev_prompt, prepared):
    """Query, candidates and per-candidate questions are all rendered."""

    captured: dict = {}
    answer = jev_transport({"Lait 2 %": 0.97})

    def capturing(payload):
        captured.update(payload)
        return answer(payload)

    classifier = JevRelevanceClassifier(
        prompt_template=jev_prompt,
        transport=capturing,
    )

    classifier.classify(prepared.request)

    assert "lait" in captured["input"]
    assert "Laitue romaine" in captured["input"]
    assert "{{" not in captured["input"]
    assert len(captured["questions"]) == len(prepared.request.candidates)

    for question in captured["questions"]:
        assert question["type"] == "predicate"
        assert "{{" not in question["instructions"]


def test_jev_sends_one_batched_request_per_relevance_request(
    jev_prompt, prepared
):
    """Batching is the adapter's job, not the caller's."""

    calls = {"count": 0}
    answer = jev_transport({"Lait 2 %": 0.97})

    def counting(payload):
        calls["count"] += 1
        return answer(payload)

    classifier = JevRelevanceClassifier(
        prompt_template=jev_prompt,
        transport=counting,
    )

    classifier.classify(prepared.request)

    assert calls["count"] == 1


def test_empty_prompt_is_rejected(claude_module):
    with pytest.raises(ValueError, match="Empty prompt template"):
        claude_module.ClaudeRelevanceClassifier(
            prompt_template="   ",
            client=FakeClient(),
        )


def test_jev_prompt_must_have_both_sections():
    with pytest.raises(ValueError, match="STATE"):
        JevPromptTemplate.parse("un gabarit sans marqueurs")


def test_prompt_template_rejects_a_missing_placeholder(
    jev_prompt, prepared
):
    """A template missing a placeholder fails loudly."""

    broken = jev_prompt.replace("{{candidates}}", "")

    classifier = JevRelevanceClassifier(
        prompt_template=broken,
        transport=jev_transport({}),
    )

    with pytest.raises(ValueError, match="candidates"):
        classifier.classify(prepared.request)


# ============================================================
# 11. PROMPT CONTENT GUARDS
# ============================================================

def test_prompts_do_not_ask_for_price_comparison(claude_prompt, jev_prompt):
    """The classifier must never be asked to choose the cheapest store."""

    for prompt in (claude_prompt, jev_prompt):

        lowered = prompt.lower()

        assert "moins cher" not in lowered
        assert "meilleur prix" not in lowered
        assert "compare les prix" not in lowered


def test_prompts_do_not_leak_the_evaluation_set(claude_prompt, jev_prompt):
    """
    Development examples must stay separate from the labelled set.

    This guard fails if any evaluation candidate name is copied
    into a prompt template.
    """

    if not DATASET.is_file():
        pytest.skip("evaluation dataset not present")

    rows = [
        json.loads(line)
        for line in DATASET.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    normalize = ProductSearch._normalize

    for prompt in (claude_prompt, jev_prompt):

        normalized_prompt = normalize(prompt)

        for row in rows:
            candidate = normalize(row["candidate"])

            assert candidate not in normalized_prompt, (
                f"Evaluation candidate {row['candidate']!r} appears in a "
                f"prompt template."
            )
