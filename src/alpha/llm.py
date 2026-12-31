"""
Intent extraction: turn a French message into a validated `BasketIntent`.

This is the agent's only direct LLM call. It uses the same model and gateway
as the semantic filter, and the intent prompt pinned in MLflow.
"""

import time

from typing import Any

import anthropic

from pydantic import ValidationError

from src.alpha.models.claude import ClaudeConfig
from src.alpha.models.common import (
    InvalidResponseError,
    ProviderError,
    read_api_key,
    render_template,
    set_span_attributes,
    trace_span,
)
from src.alpha.schemas.schema_intent import BasketIntent, ConversationBasket

INTENT_PROMPT_NAME = "alpha-grocery-intent"
INTENT_PROMPT_VERSION = 6

# An unusable answer is asked for again once. Network errors are already
# retried by the SDK.
MAX_ATTEMPTS = 2


def describe_basket(basket: ConversationBasket) -> str:
    """Write the basket as numbered lines, so the LLM can point at one."""

    lines = []

    for number, product in enumerate(basket.products, start=1):
        line = f"{number}. {product.name}"
        if product.brand:
            line += f" | marque : {product.brand}"
        if product.size:
            line += f" | format exact : {product.size}"
        if product.amount:
            line += f" | quantité souhaitée : {product.amount}"
        lines.append(line)

    if not lines:
        lines.append("(aucun produit)")

    if basket.budget_cents is None:
        lines.append("Budget : aucun")
    else:
        lines.append(f"Budget : {basket.budget_cents / 100:.2f} $")

    lines.append(f"Nombre maximal de magasins : {basket.max_stores}")

    matching = "oui" if basket.price_match_enabled else "non"
    lines.append(f"Égalisation des prix chez ÉcoMax : {matching}")

    return "\n".join(lines)


class IntentExtractor:
    """Ask Claude what the user wants to change."""

    def __init__(
        self,
        prompt_template: str,
        prompt_uri: str | None = None,
        config: ClaudeConfig | None = None,
        client: Any | None = None,
    ) -> None:
        self.prompt_template = prompt_template
        self.prompt_uri = prompt_uri
        self.config = config or ClaudeConfig()

        self._client = client or anthropic.Anthropic(
            api_key=read_api_key(self.config.api_key_env),
            base_url=self.config.base_url,
            timeout=self.config.timeout_s,
            max_retries=self.config.max_retries,
        )

    def extract(
        self,
        message: str,
        basket: ConversationBasket,
        pending_question: str | None = None,
        history: str = "",
    ) -> BasketIntent:
        """
        Raises:
            ProviderError: Claude could not be reached or refused the call.
            InvalidResponseError: the answer does not match the schema.
        """

        prompt = render_template(
            self.prompt_template,
            basket=describe_basket(basket),
            pending_question=pending_question or "(aucune)",
            history=history or "(aucun)",
            message=message,
        )

        with trace_span("claude.extract_intent") as span:

            started_at = time.perf_counter()
            intent = self._ask(prompt)

            set_span_attributes(
                span,
                model_requested=self.config.model,
                prompt_uri=self.prompt_uri,
                latency_s=time.perf_counter() - started_at,
                intent=intent.model_dump(mode="json"),
            )

        return intent

    def _ask(self, prompt: str) -> BasketIntent:

        for _ in range(MAX_ATTEMPTS):

            try:
                response = self._client.messages.parse(
                    model=self.config.model,
                    max_tokens=self.config.max_tokens,
                    messages=[{"role": "user", "content": prompt}],
                    output_format=BasketIntent,
                )

            except ValidationError:
                continue

            except anthropic.APIStatusError as error:
                raise ProviderError(
                    f"Claude returned HTTP {error.status_code}."
                ) from error

            except anthropic.APIError as error:
                raise ProviderError(
                    f"Could not reach Claude ({type(error).__name__})."
                ) from error

            # A refused or truncated answer cannot be trusted.
            if response.stop_reason != "end_turn":
                continue

            if isinstance(response.parsed_output, BasketIntent):
                return response.parsed_output

        raise InvalidResponseError("Claude did not return a usable intent.")
