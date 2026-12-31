"""
Jev semantic relevance classifier.

Same application-level contract as the Claude adapter:

    classify(request: RelevanceRequest) -> RelevanceResult

What Jev actually is
--------------------
Jev is TypeSafe's "System One" decision model, not a chat model.
It takes one shared *state* plus a set of *typed questions*, and
returns typed answers with probabilities. Verified against the
provider documentation before writing this adapter:

- No text generation and no parsing: answers are typed values.
- Question types are predicate (`P(true)`), choice, score and box.
- Several questions share one state and are evaluated
  independently and in parallel inside a single request.
- Usage is reported as input/output token counts.

Consequences for Project Alpha, all handled inside this adapter:

1. Jev is called over the AI Gateway decision endpoint
   `POST /v1/decisions`, not a chat endpoint. The rest of the
   project does not need to know this.
2. One `predicate` question is generated per semantic candidate,
   all in one request. The batched `RelevanceRequest` contract is
   preserved; so is the per-candidate independence the prompt
   requires.
3. Jev produces no natural-language explanation. The adapter
   fills `RelevanceVerdict.reason` with an explicitly labelled
   placeholder carrying the real probability. It is never
   presented as the model's own reasoning. See
   `REASON_PLACEHOLDER_PREFIX` below; this is a documented
   limitation of the provider, not of the prompt.

Transport
---------
`POST https://ai-gateway.vercel.sh/v1/decisions` with the same
`AI_GATEWAY_API_KEY` used for Claude. The request is a plain JSON
POST issued with the standard library, with explicit error
handling and an explicit bounded retry for transient failures
only. TypeSafe also publishes an official Python SDK
(`typesafe-sdk`, pointed at `.../typesafe` with its own
`state`/`questions` shape); the gateway route is used here so the
project keeps one credential and one billing surface.

No API call happens at import time, and no credential is ever
logged, traced or returned.
"""

import json
import time
import urllib.error
import urllib.request

from dataclasses import dataclass, field
from typing import Any

from src.alpha.models.common import (
    GATEWAY_API_KEY_ENV,
    GATEWAY_BASE_URL,
    CallMetadata,
    InvalidResponseError,
    ProviderError,
    read_api_key,
    render_candidates,
    render_template,
    set_span_attributes,
    trace_span,
)
from src.alpha.schemas.schema_relevance import (
    RelevanceRequest,
    RelevanceResult,
    RelevanceVerdict,
)
from src.alpha.tools.semantic_filter import (
    RelevanceValidationError,
    SemanticFilter,
)


# ============================================================
# CONFIGURATION
# ============================================================

PROVIDER = "jev"

DEFAULT_MODEL = "typesafe-ai/jev-1.16.0"
DEFAULT_DECISIONS_PATH = "/v1/decisions"
DEFAULT_TIMEOUT_S = 120.0
DEFAULT_MAX_RETRIES = 2
DEFAULT_BACKOFF_S = 1.0
DEFAULT_THRESHOLD = 0.5

# Transient only. A 400 or a 401 is never retried.
RETRYABLE_STATUS = frozenset({408, 409, 429, 500, 502, 503, 504})

STATE_MARKER = "<<<STATE>>>"
QUESTION_MARKER = "<<<QUESTION>>>"

# Marks every `reason` this adapter writes. Jev emits no text, so
# the field is filled by Project Alpha, not by the model.
REASON_PLACEHOLDER_PREFIX = (
    "[placeholder adaptateur \u2014 Jev ne g\u00e9n\u00e8re pas "
    "d'explication]"
)


@dataclass
class JevPromptTemplate:
    """The state preamble and the per-candidate question text."""

    state: str
    question: str

    @classmethod
    def parse(cls, text: str) -> "JevPromptTemplate":
        """
        Split a Jev prompt file into its two templates.

        Jev needs a shared state and one short question per
        candidate, so a single flat template cannot express it.
        The two blocks live in one versioned file, delimited by
        `<<<STATE>>>` and `<<<QUESTION>>>`.
        """

        if STATE_MARKER not in text or QUESTION_MARKER not in text:
            raise ValueError(
                f"Jev prompt must contain {STATE_MARKER} and "
                f"{QUESTION_MARKER}."
            )

        _, remainder = text.split(STATE_MARKER, 1)
        state, question = remainder.split(QUESTION_MARKER, 1)

        if not state.strip() or not question.strip():
            raise ValueError("Jev prompt has an empty section.")

        return cls(state=state.strip(), question=question.strip())


@dataclass
class JevConfig:
    """
    Injectable Jev configuration.

    Every field is logged as an MLflow parameter, so the exact
    execution strategy of a run is reproducible.
    """

    model: str = DEFAULT_MODEL
    base_url: str = GATEWAY_BASE_URL
    decisions_path: str = DEFAULT_DECISIONS_PATH
    api_key_env: str = GATEWAY_API_KEY_ENV

    timeout_s: float = DEFAULT_TIMEOUT_S
    max_retries: int = DEFAULT_MAX_RETRIES
    backoff_s: float = DEFAULT_BACKOFF_S

    # A predicate answer is P(true). Above the threshold the
    # candidate is relevant. Jev reports no separate confidence
    # for predicates, so this threshold is the only knob.
    threshold: float = DEFAULT_THRESHOLD

    provider_options: dict[str, Any] = field(default_factory=dict)

    def as_params(self) -> dict[str, Any]:
        """Loggable parameters, excluding anything secret."""

        return {
            "provider": PROVIDER,
            "model": self.model,
            "base_url": self.base_url,
            "endpoint": self.decisions_path,
            "timeout_s": self.timeout_s,
            "max_retries": self.max_retries,
            "retry_policy": (
                f"explicit_bounded_transient_only("
                f"max_retries={self.max_retries}, "
                f"backoff_s={self.backoff_s})"
            ),
            "threshold": self.threshold,
            "question_type": "predicate",
            "execution_strategy": "one_predicate_per_candidate_batched",
            "structured_output": "native_typed_answers",
            "provider_options": json.dumps(
                self.provider_options,
                sort_keys=True,
            ),
        }


# ============================================================
# CLASSIFIER
# ============================================================

class JevRelevanceClassifier:
    """
    Classify semantic candidates with Jev.

    One request carries the shared state and one predicate
    question per candidate, so the batched `RelevanceRequest`
    contract costs a single API call, as it does for Claude.
    """

    # ========================================================
    # 1. INITIALIZATION
    # ========================================================

    def __init__(
        self,
        prompt_template: str | JevPromptTemplate,
        config: JevConfig | None = None,
        transport: Any | None = None,
        prompt_uri: str | None = None,
    ) -> None:
        """
        Args:
            prompt_template:
                Jev prompt text with `<<<STATE>>>` and
                `<<<QUESTION>>>` sections, or an already parsed
                `JevPromptTemplate`. Never hardcoded in this
                module: it comes from `training/prompts/` or the
                MLflow Prompt Registry.

            config:
                Provider configuration.

            transport:
                Callable `(payload: dict) -> dict` replacing the
                HTTP call. Used by the unit tests. Supplied, no
                credential is read.

            prompt_uri:
                Exact registered prompt URI, recorded on traces and
                in call metadata for reproducibility.
        """

        if isinstance(prompt_template, JevPromptTemplate):
            self.prompt = prompt_template
        else:
            self.prompt = JevPromptTemplate.parse(prompt_template)

        self.config = config or JevConfig()
        self.prompt_uri = prompt_uri

        self._filter = SemanticFilter(normalize=str)
        self._transport = transport

        # The last call's measured cost and usage. Read it right
        # after `classify()`; it is overwritten by the next call.
        self.last_call: CallMetadata | None = None

        self._api_key: str | None = (
            None if transport is not None
            else read_api_key(self.config.api_key_env)
        )

    # ========================================================
    # 2. MAIN CLASSIFICATION FUNCTION
    # ========================================================

    def classify(
        self,
        request: RelevanceRequest,
    ) -> RelevanceResult:
        """
        Return one verdict per candidate.

        Processing steps:
            1. Build the shared state and one question per
               candidate.
            2. Post a single decision request.
            3. Measure latency, usage and billed cost.
            4. Convert probabilities into verdicts.
            5. Validate the answer against the request.

        Raises:
            ProviderError:
                API error, timeout or unreachable endpoint.

            InvalidResponseError:
                Missing, refused or unparseable answers, or
                verdicts that do not match the candidate IDs.
        """

        payload, question_ids = self._build_payload(request)

        with trace_span("jev.classify") as span:

            set_span_attributes(
                span,
                provider=PROVIDER,
                model_requested=self.config.model,
                prompt_uri=self.prompt_uri,
                query=request.query,
                candidate_count=len(request.candidates),
                question_count=len(payload["questions"]),
                threshold=self.config.threshold,
            )

            started_at = time.perf_counter()

            response = self._send(payload)

            latency_s = time.perf_counter() - started_at

            self.last_call = self._build_metadata(response, latency_s)

            result = self._to_result(response, question_ids)

            self._validate(request, result)

            set_span_attributes(
                span,
                **{
                    key: value
                    for key, value in self.last_call.to_dict().items()
                    if value is not None
                },
                relevant_count=sum(
                    1 for verdict in result.verdicts if verdict.is_relevant
                ),
            )

            return result

    # ========================================================
    # 3. REQUEST CONSTRUCTION
    # ========================================================

    def _build_payload(
        self,
        request: RelevanceRequest,
    ) -> tuple[dict[str, Any], dict[str, str]]:
        """
        Build the decision payload and the question-ID mapping.

        Question names are generated (`c0`, `c1`, ...) rather than
        reusing candidate IDs directly, so that any candidate ID
        shape stays valid as a question name. The mapping back to
        the original IDs is kept here, in Python.
        """

        state = render_template(
            self.prompt.state,
            query=request.query,
            candidates=render_candidates(request),
        )

        questions: list[dict[str, Any]] = []
        question_ids: dict[str, str] = {}

        for index, candidate in enumerate(request.candidates):

            question_name = f"c{index}"
            question_ids[question_name] = candidate.candidate_id

            questions.append(
                {
                    "type": "predicate",
                    "name": question_name,
                    "instructions": render_template(
                        self.prompt.question,
                        candidate_id=candidate.candidate_id,
                        candidate_name=candidate.name,
                    ),
                }
            )

        payload: dict[str, Any] = {
            "model": self.config.model,
            "input": state,
            "questions": questions,
        }

        if self.config.provider_options:
            payload["providerOptions"] = self.config.provider_options

        return payload, question_ids

    # ========================================================
    # 4. PROVIDER CALL
    # ========================================================

    def _send(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Post the decision request with bounded transient retry."""

        if self._transport is not None:
            return self._transport(payload)

        url = f"{self.config.base_url.rstrip('/')}{self.config.decisions_path}"
        body = json.dumps(payload).encode("utf-8")

        last_error: Exception | None = None

        for attempt in range(self.config.max_retries + 1):

            try:
                return self._post(url, body)

            except ProviderError as error:

                last_error = error

                if not getattr(error, "retryable", False):
                    raise

                if attempt == self.config.max_retries:
                    break

                time.sleep(self.config.backoff_s * (2 ** attempt))

        raise ProviderError(
            f"Jev request failed after "
            f"{self.config.max_retries + 1} attempts: {last_error}"
        ) from last_error

    def _post(self, url: str, body: bytes) -> dict[str, Any]:
        """One HTTP attempt, with explicit error classification."""

        http_request = urllib.request.Request(
            url,
            data=body,
            method="POST",
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
            },
        )

        try:
            with urllib.request.urlopen(
                http_request,
                timeout=self.config.timeout_s,
            ) as response:
                return json.load(response)

        except urllib.error.HTTPError as error:

            # The body can carry a useful provider message, but it
            # must never be assumed to be JSON.
            try:
                detail = error.read().decode("utf-8", "replace")[:500]
            except Exception:
                detail = ""

            provider_error = ProviderError(
                f"Jev returned HTTP {error.code}. {detail}".strip()
            )
            provider_error.retryable = error.code in RETRYABLE_STATUS

            raise provider_error from error

        except TimeoutError as error:
            provider_error = ProviderError(
                f"Jev request timed out after {self.config.timeout_s}s."
            )
            provider_error.retryable = True
            raise provider_error from error

        except urllib.error.URLError as error:
            provider_error = ProviderError(
                f"Could not reach the Jev endpoint: {error.reason}"
            )
            provider_error.retryable = True
            raise provider_error from error

        except OSError as error:
            provider_error = ProviderError(
                f"Network failure calling Jev: {error}"
            )
            provider_error.retryable = True
            raise provider_error from error

        except ValueError as error:
            # Reached the provider, but the body is not JSON. Not
            # a transport fault, so it is not retried.
            raise InvalidResponseError(
                f"Jev returned a non-JSON body: {error}"
            ) from error

    # ========================================================
    # 5. ANSWER CONVERSION
    # ========================================================

    def _to_result(
        self,
        response: dict[str, Any],
        question_ids: dict[str, str],
    ) -> RelevanceResult:
        """
        Turn typed probabilities into `RelevanceVerdict` objects.

        A refused or malformed answer raises instead of becoming a
        negative classification: an unanswered candidate is a
        reliability failure, not a rejected product.
        """

        answers = response.get("answers")

        if not isinstance(answers, list):
            raise InvalidResponseError(
                "Jev response has no 'answers' list."
            )

        by_name: dict[str, Any] = {}

        for answer in answers:

            if not isinstance(answer, dict):
                raise InvalidResponseError(
                    f"Malformed Jev answer: {answer!r}"
                )

            name = answer.get("name")

            if name in by_name:
                raise InvalidResponseError(
                    f"Jev returned duplicate answers for {name!r}."
                )

            by_name[name] = answer

        verdicts: list[RelevanceVerdict] = []

        for question_name, candidate_id in question_ids.items():

            answer = by_name.get(question_name)

            if answer is None:
                raise InvalidResponseError(
                    f"Jev did not answer question {question_name!r} "
                    f"(candidate {candidate_id!r})."
                )

            if answer.get("type") == "refusal":
                raise InvalidResponseError(
                    f"Jev refused question {question_name!r} "
                    f"(candidate {candidate_id!r})."
                )

            probability = answer.get("probability")

            if not isinstance(probability, (int, float)) or isinstance(
                probability, bool
            ):
                raise InvalidResponseError(
                    f"Jev answer for {question_name!r} has no numeric "
                    f"probability: {answer!r}"
                )

            probability = float(probability)

            if not 0.0 <= probability <= 1.0:
                raise InvalidResponseError(
                    f"Jev probability out of range for "
                    f"{question_name!r}: {probability}"
                )

            verdicts.append(
                RelevanceVerdict(
                    candidate_id=candidate_id,
                    is_relevant=probability >= self.config.threshold,
                    reason=(
                        f"{REASON_PLACEHOLDER_PREFIX} "
                        f"P(pertinent)={probability:.3f}, "
                        f"seuil={self.config.threshold}"
                    ),
                )
            )

        try:
            return RelevanceResult(verdicts=verdicts)

        except Exception as error:
            raise InvalidResponseError(
                f"Jev output does not satisfy RelevanceResult: {error}"
            ) from error

    def _validate(
        self,
        request: RelevanceRequest,
        result: RelevanceResult,
    ) -> None:
        """Reject missing, duplicate or hallucinated candidate IDs."""

        try:
            self._filter.validate_result(request, result)

        except RelevanceValidationError as error:
            raise InvalidResponseError(
                f"Jev verdicts do not match the request: {error}"
            ) from error

    # ========================================================
    # 6. USAGE, LATENCY AND COST
    # ========================================================

    def _build_metadata(
        self,
        response: dict[str, Any],
        latency_s: float,
    ) -> CallMetadata:
        """Record what the provider actually reported."""

        usage = response.get("usage") or {}

        gateway = (
            (response.get("provider_metadata") or {}).get("gateway") or {}
        )

        # The gateway reports what the call was actually billed, so
        # unlike Claude this is a real cost, not an estimate.
        cost_usd: float | None
        try:
            cost_usd = float(gateway["cost"])
        except (KeyError, TypeError, ValueError):
            cost_usd = None

        return CallMetadata(
            provider=PROVIDER,
            model_requested=self.config.model,
            model_reported=response.get("model"),
            latency_s=latency_s,
            api_calls=1,
            input_tokens=usage.get("input_tokens"),
            output_tokens=usage.get("output_tokens"),
            cost_usd=cost_usd,
            cost_is_estimated=None if cost_usd is None else False,
            extra={
                "prompt_uri": self.prompt_uri,
                "generation_id": gateway.get("generationId"),
                "final_provider": (
                    (gateway.get("routing") or {}).get("finalProvider")
                ),
            },
        )
