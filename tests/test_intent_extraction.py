"""The intent call, with a fake Anthropic client."""

from types import SimpleNamespace

import anthropic
import httpx
import pytest

from src.alpha.llm import IntentExtractor
from src.alpha.models.common import InvalidResponseError, ProviderError
from src.alpha.schemas.schema_intent import BasketIntent, ConversationBasket
from src.alpha.schemas.schema_request import ProductRequest

TEMPLATE = "{{basket}}|{{pending_question}}|{{history}}|{{message}}"
INTENT = BasketIntent(kind="show_basket")


class FakeClient:
    def __init__(self, *answers):
        self.answers = list(answers)
        self.prompts = []
        self.messages = self

    def parse(self, messages, **_):
        self.prompts.append(messages[0]["content"])
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer


def answer(parsed=INTENT, stop_reason="end_turn"):
    return SimpleNamespace(parsed_output=parsed, stop_reason=stop_reason)


def test_the_prompt_contains_the_whole_basket():
    client = FakeClient(answer())
    basket = ConversationBasket(
        products=[ProductRequest(name="lait", brand="Ferme Dorée", size="2 L")],
        budget_cents=2050,
        max_stores=1,
    )

    result = IntentExtractor(TEMPLATE, client=client).extract(
        "allo", basket, "Quel pain ?"
    )

    assert result == INTENT
    [prompt] = client.prompts
    for expected in ("1. lait", "Ferme Dorée", "2 L", "20.50 $", "Quel pain ?"):
        assert expected in prompt
    assert prompt.endswith("|allo")


def test_an_unusable_answer_is_retried_once_then_reported():
    cut = answer(stop_reason="max_tokens")

    retried = IntentExtractor(TEMPLATE, client=FakeClient(cut, answer()))
    assert retried.extract("x", ConversationBasket()) == INTENT

    failing = IntentExtractor(TEMPLATE, client=FakeClient(cut, answer(None)))
    with pytest.raises(InvalidResponseError):
        failing.extract("x", ConversationBasket())


def test_a_network_failure_is_a_provider_error():
    error = anthropic.APIConnectionError(
        request=httpx.Request("POST", "https://example.test")
    )
    extractor = IntentExtractor(TEMPLATE, client=FakeClient(error))

    with pytest.raises(ProviderError):
        extractor.extract("x", ConversationBasket())
