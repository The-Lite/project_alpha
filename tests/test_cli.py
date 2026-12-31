"""The terminal, with a prepared agent and a recorded console."""

import io
import sys

import pytest

from rich.console import Console

from src.alpha.agents.state import AgentResponse, TurnStatus
from src.alpha.cli import MOODS, TerminalApp, mascot, show_basket
from src.alpha.memory import PreferenceStore
from src.alpha.schemas.schema_intent import ConversationBasket, Preferences
from src.alpha.schemas.schema_product import RawProduct
from src.alpha.schemas.schema_request import BasketRequest, ProductRequest
from src.alpha.schemas.schema_retrieval import MatchSource, RetrievedOffer
from src.alpha.schemas.schema_store import Store
from src.alpha.tools.optimizer import optimize_basket


class FakeAgent:
    def __init__(self, preferences):
        self.preferences = preferences
        self.sent = []

    def send(self, message, thread_id, on_step=None):
        self.sent.append((message, thread_id))
        on_step("optimize")
        if message == "interrompre":
            raise KeyboardInterrupt
        if message == "panne":
            raise RuntimeError("secret detail")
        return AgentResponse(
            thread_id=thread_id,
            status=TurnStatus.ANSWER,
            text="Réponse [bold]brute[/bold]",
            basket=ConversationBasket(),
        )

    def current(self, thread_id):
        return AgentResponse(
            thread_id=thread_id,
            status=TurnStatus.ANSWER,
            text="",
            basket=ConversationBasket(),
        )


@pytest.fixture
def agent(tmp_path):
    return FakeAgent(PreferenceStore(tmp_path / "p.json"))


def run(agent, monkeypatch, *lines):
    """Type these lines, then close the keyboard. Return the screen."""

    monkeypatch.setattr(sys, "stdin", io.StringIO("\n".join(lines) + "\n"))
    console = Console(file=io.StringIO(), width=100)
    TerminalApp(agent, console).run()

    return console.file.getvalue()


def test_a_real_optimizer_result_is_drawn_exactly():
    def offer(store, name, price):
        product = RawProduct(name=name, brand="Marque", price=price, unit="1 L")
        return RetrievedOffer.build(store, product, 1.0, [MatchSource.EXACT_TOKEN])

    basket = BasketRequest(
        products=[ProductRequest(name="lait"), ProductRequest(name="jus")],
        budget_cents=1000,
    )
    result = optimize_basket(
        basket,
        [
            [offer(Store.ECOMAX, "Lait", "4.05"), offer(Store.RABAIS_PLUS, "Lait", "5")],
            [offer(Store.MARCHE_RUISSEAU, "Jus", "2.90")],
        ],
    )

    console = Console(file=io.StringIO(), width=100)
    show_basket(console, result)
    screen = console.file.getvalue()

    for expected in (
        "4,05 $", "2,90 $", "6,95 $", "3,05 $", "ÉcoMax", "Marché Ruisseau",
        "Marque", "1 L", "optimal",
    ):
        assert expected in screen

    assert "5,00 $" not in screen


def test_an_estimated_price_is_marked_as_such():
    product = RawProduct(name="Bananes", price="0.59", unit="lb")
    offer = RetrievedOffer.build(
        Store.RABAIS_PLUS, product, 1.0, [MatchSource.EXACT_TOKEN]
    )
    request = ProductRequest(name="bananes", amount="2 kg")
    result = optimize_basket(BasketRequest(products=[request]), [[offer]])

    console = Console(file=io.StringIO(), width=110)
    show_basket(console, result, partial=True)
    screen = console.file.getvalue()

    for expected in (
        "au poids, 2 kg", "~ 2,60 $", "1,30 $/kg", "(estimé)",
        "Total partiel", "Panier partiel",
    ):
        assert expected in screen


def test_the_session_survives_bad_input(agent, monkeypatch):
    screen = run(
        agent, monkeypatch, "", "/inconnu", "panne", "interrompre", "bonjour"
    )

    assert [message for message, _ in agent.sent] == [
        "panne", "interrompre", "bonjour",
    ]
    assert "Commande inconnue" in screen
    assert "RuntimeError" in screen and "secret detail" not in screen
    assert "Demande interrompue" in screen
    # Text from outside is shown as it is, never read as Rich markup.
    assert "[bold]brute[/bold]" in screen
    assert "À bientôt" in screen


def test_reset_changes_the_thread_and_keeps_preferences(agent, monkeypatch):
    agent.preferences.remember(Preferences(max_stores=1))
    run(agent, monkeypatch, "un", "deux", "/reset", "trois", "/exit", "jamais")

    threads = [thread for _, thread in agent.sent]
    assert len(threads) == 3
    assert threads[0] == threads[1] != threads[2]
    assert agent.preferences.load().max_stores == 1


@pytest.mark.parametrize("answer, cleared", [("non", False), ("oui", True)])
def test_forget_needs_a_confirmation(agent, monkeypatch, answer, cleared):
    agent.preferences.remember(Preferences(max_stores=1))
    run(agent, monkeypatch, "/forget", answer)

    assert agent.preferences.load().is_empty is cleared


def test_the_mascot_is_plain_ascii_with_five_moods():
    assert len({mascot(mood).plain for mood in MOODS}) == 5
    assert all(mascot(mood).plain.isascii() for mood in MOODS)
