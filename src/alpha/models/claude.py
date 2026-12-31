"""
Claude semantic relevance classifier.

Wraps one Claude call behind the project's semantic contract:

    classify(request: RelevanceRequest) -> RelevanceResult

The classifier is deliberately narrow. It does not load
catalogues, retrieve products, deduplicate candidates, restore
offers, compare prices or optimize a basket. Those belong to
`ProductCatalog`, `ProductSearch`, `SemanticFilter` and the
optimizer. The model sees only the query and the unique semantic
candidates; the mapping back to real offers never leaves Python.

Transport
---------
Requests go through Vercel AI Gateway's Anthropic Messages
endpoint, using the official `anthropic` SDK with `base_url`
pointed at the gateway. One `AI_GATEWAY_API_KEY` therefore serves
both Claude and Jev. Set `base_url=None` and
`api_key_env="ANTHROPIC_API_KEY"` to call Anthropic directly
instead; nothing else changes.

Structured output
-----------------
`client.messages.parse(output_format=RelevanceResult)` is the
SDK's native structured-output path: it derives and transforms the
JSON schema from the existing Pydantic contract, sends it as
`output_config.format`, and validates the answer back into
`RelevanceResult`. The prompt therefore does not restate the
schema.

No API call happens at import time, and no credential is ever
logged, traced or returned.
"""

import time

from dataclasses import dataclass, field
from typing import Any

import anthropic

from src.alpha.models.common import (
    GATEWAY_API_KEY_ENV,
    GATEWAY_BASE_URL,
    CallMetadata,
    InvalidResponseError,
    ProviderError,
    estimate_cost_usd,
    read_api_key,
    render_candidates,
    render_template,
    set_span_attributes,
    trace_span,
)
from src.alpha.schemas.schema_relevance import (
    RelevanceRequest,
    RelevanceResult,
)
from src.alpha.tools.semantic_filter import (
    RelevanceValidationError,
    SemanticFilter,
)


# ============================================================
# CONFIGURATION
# ============================================================

PROVIDER = "claude"

DEFAULT_MODEL = "anthropic/claude-haiku-5.5"
DEFAULT_MAX_TOKENS = 8_000
DEFAULT_TIMEOUT_S = 120.0
DEFAULT_MAX_RETRIES = 2


@dataclass
class ClaudeConfig:
    """
    Injectable Claude configuration.

    Every field is logged as an MLflow parameter, so the exact
    execution strategy of a run is reproducible.
    """

    model: str = DEFAULT_MODEL
    base_url: str | None = GATEWAY_BASE_URL
    api_key_env: str = GATEWAY_API_KEY_ENV

    max_tokens: int = DEFAULT_MAX_TOKENS
    timeout_s: float = DEFAULT_TIMEOUT_S

    # Bounded retries. The Anthropic SDK retries only transient
    # failures (connection errors, 408, 429, 5xx); it never
    # retries a 400 or an authentication error.
    max_retries: int = DEFAULT_MAX_RETRIES

    # Published USD price per million tokens. Left as None, the
    # adapter reports cost as unavailable rather than guessing.
    # `common.gateway_model_pricing()` reads the real rates.
    price_per_mtok_input: float | None = None
    price_per_mtok_output: float | None = None

    extra_request_fields: dict[str, Any] = field(default_factory=dict)

    def as_params(self) -> dict[str, Any]:
        """Loggable parameters, excluding anything secret."""

        return {
            "provider": PROVIDER,
            "model": self.model,
            "base_url": self.base_url or "https://api.anthropic.com",
            "max_tokens": self.max_tokens,
            "timeout_s": self.timeout_s,
            "max_retries": self.max_retries,
            "retry_policy": (
                f"sdk_bounded_transient_only(max_retries={self.max_retries})"
            ),
            "execution_strategy": "one_request_per_batch",
            "structured_output": "native_output_config_format",
            **{
                f"extra_{key}": value
                for key, value in self.extra_request_fields.items()
            },
        }


# ============================================================
# CLASSIFIER
# ============================================================

class ClaudeRelevanceClassifier:
    """
    Classify semantic candidates with Claude.

    All candidates of one request are sent in a single call, which
    keeps the batched `RelevanceRequest` contract intact.
    """

    # ========================================================
    # 1. INITIALIZATION
    # ========================================================

    def __init__(
        self,
        prompt_template: str,
        config: ClaudeConfig | None = None,
        client: Any | None = None,
        prompt_uri: str | None = None,
    ) -> None:
        """
        Args:
            prompt_template:
                Semantic classification prompt, with `{{query}}`
                and `{{candidates}}` placeholders. Never hardcoded
                in this module: it comes from
                `training/prompts/` or the MLflow Prompt Registry.

            config:
                Provider configuration. Defaults to the gateway.

            client:
                An existing Anthropic client, or a test double.
                Supplied, no credential is read.

            prompt_uri:
                Exact registered prompt URI, recorded on traces and
                in call metadata for reproducibility.
        """

        if not prompt_template.strip():
            raise ValueError("Empty prompt template.")

        self.prompt_template = prompt_template
        self.config = config or ClaudeConfig()
        self.prompt_uri = prompt_uri

        self._filter = SemanticFilter(normalize=str)

        # The last call's measured cost and usage. Read it right
        # after `classify()`; it is overwritten by the next call.
        self.last_call: CallMetadata | None = None

        self._client = client or self._build_client()

    def _build_client(self) -> anthropic.Anthropic:
        """Construct the SDK client. No request is sent here."""

        return anthropic.Anthropic(
            api_key=read_api_key(self.config.api_key_env),
            base_url=self.config.base_url,
            timeout=self.config.timeout_s,
            max_retries=self.config.max_retries,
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
            1. Render the configured prompt.
            2. Call Claude with native structured output.
            3. Measure latency, usage and cost.
            4. Validate the answer against the request.

        Raises:
            ProviderError:
                API error, timeout or refused/truncated response.

            InvalidResponseError:
                Malformed structured output, or verdicts that do
                not match the request's candidate IDs.
        """

        prompt = render_template(
            self.prompt_template,
            query=request.query,
            candidates=render_candidates(request),
        )

        with trace_span("claude.classify") as span:

            set_span_attributes(
                span,
                provider=PROVIDER,
                model_requested=self.config.model,
                prompt_uri=self.prompt_uri,
                query=request.query,
                candidate_count=len(request.candidates),
            )

            started_at = time.perf_counter()

            response = self._send(prompt)

            latency_s = time.perf_counter() - started_at

            self.last_call = self._build_metadata(response, latency_s)

            result = self._parse(response)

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
    # 3. PROVIDER CALL
    # ========================================================

    def _send(self, prompt: str) -> Any:
        """
        Send one request, converting SDK errors into project errors.

        Retries are the SDK's bounded, transient-only retries. A
        bad request or an authentication failure is never retried.
        """

        try:
            return self._client.messages.parse(
                model=self.config.model,
                max_tokens=self.config.max_tokens,
                messages=[{"role": "user", "content": prompt}],
                output_format=RelevanceResult,
                **self.config.extra_request_fields,
            )

        except anthropic.APITimeoutError as error:
            raise ProviderError(
                f"Claude request timed out after "
                f"{self.config.timeout_s}s."
            ) from error

        except anthropic.AuthenticationError as error:
            raise ProviderError(
                f"Claude rejected the credential in "
                f"{self.config.api_key_env}."
            ) from error

        except anthropic.BadRequestError as error:
            raise ProviderError(
                f"Claude rejected the request: {error}"
            ) from error

        except anthropic.RateLimitError as error:
            raise ProviderError(
                "Claude is still rate limited after bounded retries."
            ) from error

        except anthropic.APIStatusError as error:
            raise ProviderError(
                f"Claude returned HTTP {error.status_code}."
            ) from error

        except anthropic.APIConnectionError as error:
            raise ProviderError(
                "Could not reach the Claude endpoint."
            ) from error

    # ========================================================
    # 4. RESPONSE PARSING
    # ========================================================

    @staticmethod
    def _parse(response: Any) -> RelevanceResult:
        """
        Extract the validated `RelevanceResult`.

        Structured output is only trustworthy when the model
        finished normally. A refusal or a `max_tokens` cut can end
        a response that does not satisfy the schema.
        """

        stop_reason = getattr(response, "stop_reason", None)

        if stop_reason not in (None, "end_turn"):
            raise InvalidResponseError(
                f"Claude stopped with stop_reason={stop_reason!r}; "
                f"the structured answer is not usable."
            )

        parsed = getattr(response, "parsed_output", None)

        if parsed is None:
            raise InvalidResponseError(
                "Claude returned no parsed structured output."
            )

        if isinstance(parsed, RelevanceResult):
            return parsed

        # A test double or a future SDK version may hand back a
        # plain mapping. Validate it through the same contract.
        try:
            return RelevanceResult.model_validate(parsed)

        except Exception as error:
            raise InvalidResponseError(
                f"Claude output does not satisfy RelevanceResult: {error}"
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
                f"Claude verdicts do not match the request: {error}"
            ) from error

    # ========================================================
    # 5. USAGE, LATENCY AND COST
    # ========================================================

    def _build_metadata(
        self,
        response: Any,
        latency_s: float,
    ) -> CallMetadata:
        """Record what the provider actually reported."""

        usage = getattr(response, "usage", None)

        input_tokens = getattr(usage, "input_tokens", None)
        output_tokens = getattr(usage, "output_tokens", None)

        cost_usd = estimate_cost_usd(
            input_tokens,
            output_tokens,
            self.config.price_per_mtok_input,
            self.config.price_per_mtok_output,
        )

        return CallMetadata(
            provider=PROVIDER,
            model_requested=self.config.model,
            model_reported=getattr(response, "model", None),
            latency_s=latency_s,
            api_calls=1,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            # Claude reports tokens, not money: any cost here is
            # derived from published rates, never billed amounts.
            cost_usd=cost_usd,
            cost_is_estimated=None if cost_usd is None else True,
            extra={
                "prompt_uri": self.prompt_uri,
                "stop_reason": getattr(response, "stop_reason", None),
                "cache_read_input_tokens": getattr(
                    usage, "cache_read_input_tokens", None
                ),
            },
        )
