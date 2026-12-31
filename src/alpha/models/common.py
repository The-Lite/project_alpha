"""
Provider-neutral pieces shared by the semantic classifiers.

This module holds only what both adapters genuinely need:
an error taxonomy, a per-call metadata record and a helper to
read published AI Gateway prices. It deliberately defines no
base class and no factory: `ClaudeRelevanceClassifier` and
`JevRelevanceClassifier` are independent implementations of the
same duck-typed interface.

    classify(request: RelevanceRequest) -> RelevanceResult
"""

import json
import os
import urllib.error
import urllib.request

from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any


# ============================================================
# CONFIGURATION
# ============================================================

GATEWAY_BASE_URL = "https://ai-gateway.vercel.sh"
GATEWAY_API_KEY_ENV = "AI_GATEWAY_API_KEY"
GATEWAY_MODELS_URL = f"{GATEWAY_BASE_URL}/v1/models"

TOKENS_PER_MILLION = 1_000_000


# ============================================================
# 1. ERROR TAXONOMY
# ============================================================

class ClassificationError(RuntimeError):
    """Base error raised by a semantic classifier."""


class CredentialsError(ClassificationError):
    """The provider credential is absent or unusable."""


class ProviderError(ClassificationError):
    """The provider failed to answer: HTTP error, timeout, outage."""


class InvalidResponseError(ClassificationError):
    """
    The provider answered, but the answer is unusable.

    Covers malformed structured output, schema violations and
    verdicts that do not match the original candidate IDs.
    """


# ============================================================
# 2. PER-CALL METADATA
# ============================================================

@dataclass
class CallMetadata:
    """
    What one `classify()` call actually cost and measured.

    Every field that a provider does not report stays `None`.
    Nothing here is estimated unless `cost_is_estimated` says so.
    """

    provider: str
    model_requested: str
    latency_s: float

    model_reported: str | None = None
    api_calls: int = 1
    input_tokens: int | None = None
    output_tokens: int | None = None

    cost_usd: float | None = None
    cost_is_estimated: bool | None = None

    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Flat representation for MLflow params, metrics and tables."""

        return {
            "provider": self.provider,
            "model_requested": self.model_requested,
            "model_reported": self.model_reported,
            "latency_s": self.latency_s,
            "api_calls": self.api_calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cost_usd": self.cost_usd,
            "cost_is_estimated": self.cost_is_estimated,
            **self.extra,
        }


# ============================================================
# 3. CREDENTIALS
# ============================================================

def read_api_key(env_var: str) -> str:
    """
    Read a credential from the environment.

    The value is never logged, printed or returned anywhere
    except to the provider client that needs it.
    """

    api_key = os.environ.get(env_var, "").strip()

    if not api_key:
        raise CredentialsError(
            f"Environment variable {env_var} is not set."
        )

    return api_key


def credentials_configured(env_var: str) -> bool:
    """Report whether a credential exists, without revealing it."""

    return bool(os.environ.get(env_var, "").strip())


# ============================================================
# 4. PUBLISHED PRICING
# ============================================================

def gateway_model_pricing(
    model_id: str,
    timeout_s: float = 20.0,
) -> tuple[float | None, float | None]:
    """
    Read a model's published AI Gateway price per million tokens.

    Returns `(input_price, output_price)` in USD per million
    tokens, or `(None, None)` when the endpoint cannot be reached
    or does not list the model. Prices are never invented: an
    unavailable price stays `None` so the caller can report cost
    as unavailable instead of guessing.

    The models endpoint is public and requires no credential.
    """

    try:
        with urllib.request.urlopen(
            GATEWAY_MODELS_URL,
            timeout=timeout_s,
        ) as response:
            payload = json.load(response)

    except (urllib.error.URLError, OSError, ValueError):
        return None, None

    for model in payload.get("data", []):

        if model.get("id") != model_id:
            continue

        pricing = model.get("pricing") or {}

        def _per_million(value: Any) -> float | None:
            try:
                return float(value) * TOKENS_PER_MILLION
            except (TypeError, ValueError):
                return None

        return (
            _per_million(pricing.get("input")),
            _per_million(pricing.get("output")),
        )

    return None, None


def estimate_cost_usd(
    input_tokens: int | None,
    output_tokens: int | None,
    input_price_per_mtok: float | None,
    output_price_per_mtok: float | None,
) -> float | None:
    """
    Estimate a call's cost from token counts and published rates.

    Returns `None` when either the token counts or the rates are
    unavailable, so an unknown cost is never reported as zero.
    """

    if input_price_per_mtok is None or output_price_per_mtok is None:
        return None

    if input_tokens is None and output_tokens is None:
        return None

    return (
        (input_tokens or 0) * input_price_per_mtok
        + (output_tokens or 0) * output_price_per_mtok
    ) / TOKENS_PER_MILLION


# ============================================================
# 5. PROMPT RENDERING
# ============================================================

def render_candidates(request: Any) -> str:
    """
    Render candidates as `[id] name` lines.

    Both classifiers use this function so that the two providers
    receive an identical candidate listing.
    """

    return "\n".join(
        f"[{candidate.candidate_id}] {candidate.name}"
        for candidate in request.candidates
    )


def render_template(template: str, **values: str) -> str:
    """
    Substitute `{{variable}}` placeholders in a prompt template.

    Double braces match the MLflow Prompt Registry convention, so
    the same text works as a registered prompt and as a local file.
    An unknown or unfilled placeholder is an error, never a
    silently empty prompt section.
    """

    rendered = template

    for name, value in values.items():

        placeholder = "{{" + name + "}}"

        if placeholder not in rendered:
            raise ValueError(
                f"Prompt template has no placeholder {placeholder}."
            )

        rendered = rendered.replace(placeholder, value)

    return rendered


# ============================================================
# 6. MLFLOW TRACING
# ============================================================

@contextmanager
def trace_span(name: str, span_type: str = "LLM"):
    """
    Open an MLflow span, degrading to a no-op when tracing fails.

    A tracing problem is visible in the span's absence but never
    corrupts a classification result.
    """

    span_context = None

    try:
        import mlflow

        span_context = mlflow.start_span(
            name=name,
            span_type=span_type,
        )

    except Exception:
        span_context = None

    if span_context is None:
        yield None
        return

    with span_context as span:
        yield span


def set_span_attributes(span: Any, **attributes: Any) -> None:
    """Attach attributes to a span, ignoring tracing failures."""

    if span is None:
        return

    try:
        for key, value in attributes.items():
            span.set_attribute(key, value)

    except Exception:
        return
