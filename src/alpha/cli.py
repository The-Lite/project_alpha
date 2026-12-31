"""
Alpha in the terminal.

This file only reads the keyboard and draws. Every decision is made by
`AlphaAgent`, which knows nothing about the terminal.

    .vev/Scripts/python.exe -m src.alpha.cli
"""

import logging
import os
import sys
import uuid

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from src.alpha.agents.responses import (
    STORE_NAMES,
    count,
    describe_preferences,
    describe_request,
    format_package,
    format_price,
    format_unit_price,
)
from src.alpha.agents.state import AgentResponse, TurnStatus
from src.alpha.schemas.schema_basket import BasketResult, OptimizationStatus
from src.alpha.tracing import record_feedback

# ============================================================
# IDENTITY
# ============================================================

ACCENT = "bright_cyan"
SECOND = "dark_cyan"
SOFT = "grey62"
GOOD = "green"
WARNING = "yellow"
BAD = "red"

# mood: (eyes, mouth, colour). Eyes and mouth are 4 characters wide.
MOODS = {
    "idle": ("o  o", "\\__/", ACCENT),
    "thinking": ("-  -", " .. ", SECOND),
    "success": ("^  ^", "\\__/", GOOD),
    "question": ("o  O", " __ ", WARNING),
    "error": ("x  x", " ~~ ", BAD),
}

STATUS_MOODS = {
    TurnStatus.BASKET_READY: "success",
    TurnStatus.NEEDS_CLARIFICATION: "question",
    TurnStatus.MISSING_PRODUCTS: "question",
    TurnStatus.NEEDS_WEIGHT: "question",
    TurnStatus.INFEASIBLE: "question",
    TurnStatus.ERROR: "error",
}

# Shown when the node with this name really starts.
STEP_LABELS = {
    "understand_request": "Analyse de votre demande...",
    "update_basket": "Analyse de votre demande...",
    "retrieve_products": "Recherche des produits...",
    "filter_products": "Filtrage sémantique...",
    "optimize": "Optimisation du panier...",
    "respond": "Préparation des résultats...",
}

SOLVER_LABELS = {
    OptimizationStatus.OPTIMAL: "optimal (prouvé par CP-SAT)",
    OptimizationStatus.FEASIBLE: "valide, optimalité non prouvée",
}

COMMANDS = {
    "/help": "afficher les commandes",
    "/panier": "afficher le panier actuel",
    "/bien": "dire que la dernière réponse est bonne",
    "/mauvais": "signaler la dernière réponse : /mauvais [commentaire]",
    "/memoire": "afficher les contraintes et les préférences enregistrées",
    "/reset": "commencer une nouvelle conversation",
    "/forget": "effacer les préférences enregistrées",
    "/debug": "activer ou désactiver les détails techniques",
    "/exit": "quitter",
}


def mascot(mood: str) -> Text:
    """Alpha's full portrait: a letter A with a face."""

    eyes, mouth, colour = MOODS[mood]

    return Text(
        "\n".join(
            [
                "      /\\",
                "     /  \\",
                f"    /{eyes}\\",
                f"   / {mouth} \\",
                "  /--------\\",
                " /__/    \\__\\",
            ]
        ),
        style=f"bold {colour}",
    )


def small_face(mood: str) -> Text:
    """One-line version, used next to each answer."""

    eyes, _, colour = MOODS[mood]
    face = f"/{eyes[0]}_{eyes[-1]}\\"

    return Text(face, style=f"bold {colour}")


# ============================================================
# DISPLAY
# ============================================================

def show_welcome(console: Console) -> None:

    title = Text()
    title.append("\nALPHA\n", style=f"bold {ACCENT}")
    title.append("Assistant d'épicerie intelligent\n", style=SECOND)
    title.append("Version MVP", style=SOFT)

    layout = Table.grid(padding=(0, 4))
    layout.add_row(mascot("idle"), title)

    console.print(Panel(layout, border_style=SECOND, expand=False))
    console.print(
        Text(
            "Dites-moi ce que vous voulez acheter, par exemple : "
            "« Je veux du lait et du pain pour 20 $. »\n"
            "Les magasins et les prix sont fictifs. /help pour les commandes.",
            style=SOFT,
        )
    )


def show_basket(
    console: Console,
    result: BasketResult,
    partial: bool = False,
) -> None:
    """Draw the optimizer's result. Every value comes from CP-SAT's output."""

    table = Table(
        title="Panier partiel, en attente de votre réponse" if partial else None,
        border_style=WARNING if partial else SECOND,
        header_style=f"bold {ACCENT}",
    )
    table.add_column("Produit")
    table.add_column("Marque")
    table.add_column("Format")
    table.add_column("Magasin")
    table.add_column("Prix", justify="right")
    table.add_column("Prix comparé", justify="right", style=SOFT)

    # Grouped by store, to be used as a shopping list.
    for store in result.selected_stores:
        for line in result.selected_offers:
            if line.store is store:
                product = line.offer.product
                priced = (line.matched_offer or line.offer).product
                table.add_row(
                    Text(product.name),
                    Text(product.brand or "-"),
                    Text(format_package(product, line.request)),
                    STORE_NAMES[store]
                    + (", prix égalé" if line.matched_offer else ""),
                    ("~ " if line.estimated else "")
                    + format_price(line.price_cents),
                    format_unit_price(priced),
                )
        table.add_section()

    console.print(table)

    summary = Table.grid(padding=(0, 2))
    label = "Total partiel" if partial else "Coût total"
    total = format_price(result.total_cents)

    if result.is_estimated:
        total = f"~ {total} (estimé)"

    summary.add_row(label, Text(total, GOOD))

    if result.remaining_budget_cents is not None:
        remaining = format_price(result.remaining_budget_cents)
        summary.add_row(
            "Budget restant",
            f"~ {remaining}" if result.is_estimated else remaining,
        )

    summary.add_row("Magasins", str(result.store_count))
    summary.add_row("Résultat", SOLVER_LABELS[result.status])

    console.print(summary)

    if result.is_estimated:
        console.print(
            Text(
                "~ Prix estimé selon le poids demandé. "
                "Le montant exact dépend du poids réel.",
                style=SOFT,
            )
        )


def show_debug(console: Console, response: AgentResponse, agent) -> None:
    """Show what the graph really did during the last turn."""

    steps = Table(title="Nœuds exécutés", border_style=SOFT, style=SOFT)
    steps.add_column("Nœud")
    steps.add_column("Durée", justify="right")

    for step in response.steps:
        steps.add_row(step.node, f"{step.seconds:.3f} s")

    console.print(steps)

    if response.products:
        products = Table(title="Recherche", border_style=SOFT, style=SOFT)
        for title in (
            "Produit", "Candidats", "Validés", "Au poids", "R2", "Filtrage"
        ):
            products.add_column(title)

        for item in response.products:
            products.add_row(
                Text(item.product),
                str(item.retrieved),
                str(item.validated),
                str(item.sold_by_weight),
                item.search_status,
                item.semantic_outcome,
            )

        console.print(products)

    result = response.basket_result
    classifier = agent.pipeline.semantic.classifier

    details = [
        f"Statut du tour : {response.status.value}",
        f"CP-SAT : {result.status.value if result else 'aucun panier'}",
        f"Modèle : {agent.extractor.config.model}",
        f"Prompt d'intention : {agent.extractor.prompt_uri}",
        f"Prompt sémantique : {classifier.prompt_uri}",
    ]

    if response.error:
        details.append(f"Erreur : {response.error}")

    console.print(Text("\n".join(details), style=SOFT))


def show_response(console: Console, response: AgentResponse) -> None:

    mood = STATUS_MOODS.get(response.status, "idle")

    answer = Table.grid(padding=(0, 2))
    answer.add_row(small_face(mood), Text(response.text))
    console.print(answer)

    if response.status is TurnStatus.BASKET_READY:
        show_basket(console, response.basket_result)

    elif response.partial_result is not None and response.status in (
        TurnStatus.MISSING_PRODUCTS,
        TurnStatus.NEEDS_WEIGHT,
    ):
        show_basket(console, response.partial_result, partial=True)

    for note in response.notes:
        console.print(Text(f"  * {note}", style=WARNING))


def show_memory(console: Console, response: AgentResponse, agent) -> None:

    basket = response.basket

    if basket.budget_cents is None:
        budget = "aucun"
    else:
        budget = format_price(basket.budget_cents)

    lines = [
        describe_request(basket),
        f"Budget : {budget}",
        f"Limite : {count(basket.max_stores, 'magasin')}",
        "Égalisation des prix chez ÉcoMax : "
        + ("activée" if basket.price_match_enabled else "désactivée"),
    ]

    console.print(
        Panel(
            Text("\n".join(lines)),
            title="Cette conversation",
            border_style=SECOND,
            expand=False,
        )
    )

    saved = describe_preferences(agent.preferences.load())

    console.print(
        Panel(
            Text("\n".join(saved) or "Aucune préférence enregistrée."),
            title="Préférences durables",
            border_style=SECOND,
            expand=False,
        )
    )


# ============================================================
# APPLICATION
# ============================================================

class TerminalApp:
    """The conversation loop and its commands."""

    def __init__(self, agent, console: Console) -> None:
        self.agent = agent
        self.console = console
        self.debug = False
        self.thread_id = self._new_thread_id()
        self._forget_last_reply()

    @staticmethod
    def _new_thread_id() -> str:
        return uuid.uuid4().hex

    def run(self) -> None:

        show_welcome(self.console)

        while True:
            try:
                text = self.console.input(f"\n[bold {ACCENT}]Vous >[/] ").strip()
            except (EOFError, KeyboardInterrupt):
                break

            if not text:
                self._say("Écrivez votre demande, ou /help pour les commandes.")
                continue

            if text.casefold() == "/exit":
                break

            try:
                if text.startswith("/"):
                    self.run_command(text)
                else:
                    self.send(text)

            except KeyboardInterrupt:
                self._say("Demande interrompue. Vous pouvez continuer.")

        self.console.print(Text("\nÀ bientôt!", style=ACCENT))

    # --------------------------------------------------------

    def _forget_last_reply(self) -> None:
        self.last_trace_id: str | None = None
        self.feedback_id: str | None = None

    def send(self, text: str) -> None:

        # Feedback must never go to an older reply.
        self._forget_last_reply()
        waiting = Text.assemble(small_face("thinking"), " ")

        try:
            with self.console.status(waiting, spinner_style=ACCENT) as status:

                def on_step(node: str) -> None:
                    label = STEP_LABELS.get(node, node)
                    status.update(Text.assemble(small_face("thinking"), " ", label))

                response = self.agent.send(text, self.thread_id, on_step)

        except Exception as error:
            # Unexpected: keep the session alive, and show the type only.
            logging.getLogger(__name__).debug("Turn failed", exc_info=True)
            self.console.print(
                Text.assemble(
                    small_face("error"),
                    (f"  Erreur technique ({type(error).__name__}).", BAD),
                )
            )
            return

        self.last_trace_id = response.trace_id
        show_response(self.console, response)

        if self.debug:
            show_debug(self.console, response, self.agent)

    # --------------------------------------------------------

    def run_command(self, text: str) -> None:

        # Only the command ignores case: a comment is kept as typed.
        command, _, comment = text.partition(" ")
        command, comment = command.casefold(), comment.strip()
        current = self.agent.current(self.thread_id)

        if command == "/help":
            table = Table.grid(padding=(0, 3))
            for name, description in COMMANDS.items():
                table.add_row(Text(name, style=ACCENT), description)
            self.console.print(table)

        elif command == "/panier":
            if current.basket_result is not None:
                show_basket(self.console, current.basket_result)
            else:
                self._say(describe_request(current.basket))
                if current.partial_result is not None:
                    show_basket(self.console, current.partial_result, partial=True)
                if current.pending_question:
                    self._say(f"En attente : {current.pending_question}")

        elif command in ("/memoire", "/mémoire"):
            show_memory(self.console, current, self.agent)

        elif command in ("/bien", "/mauvais"):
            self._give_feedback(command == "/bien", comment)

        elif command == "/reset":
            self.thread_id = self._new_thread_id()
            self._forget_last_reply()
            self._say(
                "Nouvelle conversation, panier vide. "
                "Vos préférences durables sont conservées."
            )

        elif command == "/forget":
            self._forget()

        elif command == "/debug":
            self.debug = not self.debug
            state = "activés" if self.debug else "désactivés"
            self._say(f"Détails techniques {state}.")

        else:
            self._say("Commande inconnue. /help affiche la liste.")

    def _give_feedback(self, value: bool, comment: str) -> None:

        if self.last_trace_id is None:
            self._say("Aucune réponse enregistrée à évaluer.")
            return

        saved = record_feedback(
            self.last_trace_id, value, comment, previous_id=self.feedback_id
        )

        if saved is None:
            self._say("Votre avis n'a pas pu être enregistré.")
        else:
            self.feedback_id = saved
            self._say("Merci, votre avis est enregistré.")

    def _forget(self) -> None:

        if self.agent.preferences.load().is_empty:
            self._say("Aucune préférence enregistrée.")
            return

        try:
            answer = self.console.input(
                "Effacer toutes les préférences enregistrées ? (oui/non) "
            )
        except (EOFError, KeyboardInterrupt):
            answer = "non"

        if answer.strip().casefold() in ("oui", "o"):
            self.agent.preferences.clear()
            self._say("Préférences effacées.")
        else:
            self._say("Rien n'a été effacé.")

    def _say(self, text: str) -> None:
        self.console.print(Text(text, style=SOFT))


def main() -> None:

    # Windows terminals do not always default to UTF-8.
    for stream in (sys.stdin, sys.stdout):
        stream.reconfigure(encoding="utf-8")

    # Library messages would break the display.
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    logging.disable(logging.WARNING)

    console = Console()

    try:
        with console.status("Démarrage d'Alpha...", spinner_style=ACCENT):
            # Imported here because MLflow and LangGraph are slow to load.
            from src.alpha.agents.grocery_agent import build_default_agent

            agent = build_default_agent()

    except KeyboardInterrupt:
        return

    except Exception as error:
        console.print(mascot("error"))
        console.print(Text(f"Alpha ne peut pas démarrer : {error}", style=BAD))
        console.print(
            Text(
                "Vérifiez AI_GATEWAY_API_KEY dans .env, puis lancez :\n"
                "python -m training.experiments.register_prompt",
                style=SOFT,
            )
        )
        sys.exit(1)

    TerminalApp(agent, console).run()


if __name__ == "__main__":
    main()
