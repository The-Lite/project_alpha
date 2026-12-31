"""
PanierPilot: the web application around the agent.

    .vev/Scripts/python.exe -m src.alpha.api

Runs on this computer only, for one person: a conversation identifier is not
an authentication. Conversations live in memory, as in the terminal.

The shopping list is deliberately absent from this file. It belongs to the
browser and changes only when the user presses a button, so neither the agent
nor its LLM has any way to add a product to it.
"""

import json
import logging
import os
import queue
import re
import socket
import sys
import threading
import time
import uuid

from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from src.alpha.agents.flyer_answers import (
    Language,
    Topic,
    answer,
    describe_turn,
    find_requests,
    find_topic,
    translate_note,
)
from src.alpha.agents.grocery_agent import AlphaAgent, build_default_agent
from src.alpha.agents.guardrails import MAX_MESSAGE_LENGTH
from src.alpha.agents.state import AgentResponse, AgentState, TurnStatus
from src.alpha.schemas.schema_flyer import OfferCard, PersonalFlyer
from src.alpha.schemas.schema_intent import IntentKind
from src.alpha.schemas.schema_retrieval import offer_id_for
from src.alpha.schemas.schema_store import Store
from src.alpha.tools.catalog import ProductCatalog
from src.alpha.tools.flyer import FlyerBuilder, offer_card
from src.alpha.tools.flyer_reference import FlyerIndex
from src.alpha.tools.pipeline import DEFAULT_CATALOG_DIR, PipelineResult
from src.alpha.tracing import record_feedback

logger = logging.getLogger(__name__)

WEB_DIR = Path(__file__).resolve().parent / "web"
HOST, PORT = "127.0.0.1", 8000

# How the agent reports « trois pains »: it buys one package per product.
PACKAGES = re.compile(
    r"Non pris en charge : quantit[ée]\s*:\s*(\d{1,2})\s+(.+?)\.?", re.IGNORECASE
)


# ============================================================
# MESSAGES
# ============================================================

class _Body(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class MessageBody(_Body):
    text: str = Field(min_length=1, max_length=MAX_MESSAGE_LENGTH)
    lang: Language = "en"


class QuestionBody(_Body):
    topic: Topic
    lang: Language = "en"
    request_index: int | None = Field(default=None, ge=0)
    offer_id: str | None = None


class FeedbackBody(_Body):
    trace_id: str
    value: bool
    comment: str | None = Field(default=None, max_length=1000)
    # The page sends it with every request.
    lang: Language = "en"


class Activity(BaseModel):
    """One step that really ran, with its measured duration."""

    step: str
    seconds: float
    counts: dict[str, int] = Field(default_factory=dict)


class Proposal(BaseModel):
    """A change to the shopping list that waits for the user's approval."""

    offer: OfferCard
    quantity: int


class ChatMessage(BaseModel):
    role: str
    text: str
    notes: list[str] = Field(default_factory=list)
    activity: list[Activity] = Field(default_factory=list)
    proposals: list[Proposal] = Field(default_factory=list)
    failed: bool = False
    # Set when the turn was recorded, so the user can give feedback on it.
    trace_id: str | None = None
    feedback: bool | None = None


@dataclass
class Conversation:
    flyer: PersonalFlyer = field(default_factory=PersonalFlyer)
    messages: list[ChatMessage] = field(default_factory=list)
    relaxed: dict[str, PipelineResult] = field(default_factory=dict)
    # Trace ID -> ID of the feedback already saved on it.
    feedback_ids: dict[str, str] = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock)


# ============================================================
# ONE TURN
# ============================================================

class StepRecorder:
    """Time each step and announce it. A step ends when the next one starts."""

    def __init__(self, send) -> None:
        self.send = send
        self.finished: list[Activity] = []
        self._current: tuple[str, float] | None = None

    def start(self, step: str) -> None:
        self.stop()
        self._current = (step, time.perf_counter())
        self.send({"type": "step", "step": step, "state": "running"})

    def stop(self) -> None:
        if self._current is None:
            return
        step, started_at = self._current
        self._current = None
        seconds = time.perf_counter() - started_at
        self.finished.append(Activity(step=step, seconds=seconds))
        self.send(
            {"type": "step", "step": step, "state": "done", "seconds": seconds}
        )


def add_counts(
    activity: list[Activity],
    response: AgentResponse,
    flyer: PersonalFlyer,
) -> None:
    """Say what each step produced, from its real output."""

    counts = {
        "retrieve_products": {
            "retrieved": sum(item.retrieved for item in response.products)
        },
        "filter_products": {
            "validated": sum(item.validated for item in response.products)
        },
        "compare_prices": {"compared": len(flyer.comparisons)},
        "find_alternatives": {"alternatives": len(flyer.alternatives)},
        "flyer_references": {
            "located": len(
                {
                    match.offer.offer_id
                    for match in flyer.matches
                    if match.offer.reference and match.offer.reference.box
                }
            ),
            "products": len({match.offer.offer_id for match in flyer.matches}),
        },
    }

    for item in activity:
        item.counts = counts.get(item.step, {})


def asks_about_flyer(state: AgentState) -> bool:
    """Whether the agent changed nothing, so a question may be answered."""

    intent = state.get("intent")

    if intent is None:
        return False

    return intent.kind is not IntentKind.UPDATE_BASKET or not (
        intent.changes_basket or intent.remember
    )


def read_packages(
    notes: list[str],
    flyer: PersonalFlyer,
) -> tuple[list[str], list[Proposal]]:
    """Turn « quantité : 3 pains » into a proposal the user can approve."""

    kept, proposals = [], []

    for note in notes:
        match = PACKAGES.fullmatch(note)
        named = find_requests(match[2], flyer) if match else None
        offers = [
            item.offer
            for item in flyer.matches
            if item.main and named and item.request_index in named
        ]
        if match and int(match[1]) > 0 and len(offers) == 1:
            proposals.append(Proposal(offer=offers[0], quantity=int(match[1])))
        else:
            kept.append(note)

    return kept, proposals


def run_turn(
    agent: AlphaAgent,
    builder: FlyerBuilder,
    conversation: Conversation,
    thread_id: str,
    body: MessageBody,
    send,
) -> ChatMessage:

    steps = StepRecorder(send)

    response = agent.send(body.text, thread_id, on_step=steps.start)
    state = agent.state(thread_id)

    # A question or a failure leaves the flyer as it is.
    searched = any(step.node == "retrieve_products" for step in response.steps)
    emptied = not response.basket.products
    failed = response.status is TurnStatus.ERROR

    if not failed and (searched or emptied):
        conversation.flyer = builder.build(state, conversation.relaxed, steps.start)

    steps.stop()

    flyer = conversation.flyer
    notes, proposals = read_packages(response.notes, flyer)
    topic = find_topic(body.text) if asks_about_flyer(state) and not failed else None

    if topic is not None and (flyer.matches or flyer.alternatives):
        text = answer(topic, flyer, body.lang, find_requests(body.text, flyer))
        notes = []
    else:
        text = describe_turn(
            response, flyer, state.get("infeasibility"), body.lang
        )

    add_counts(steps.finished, response, flyer)

    return ChatMessage(
        role="assistant",
        text=text,
        notes=[translate_note(note, body.lang) for note in notes],
        activity=steps.finished,
        proposals=proposals,
        failed=failed,
        trace_id=response.trace_id,
    )


def stream_turn(work) -> Iterator[str]:
    """
    Run `work(send)` in a thread and yield its events, one JSON per line.

    The thread starts now, not when the first line is read: the work must
    finish, and release its lock, even if the browser is already gone.
    """

    events: queue.Queue = queue.Queue()

    def run() -> None:
        try:
            work(events.put)
        except Exception as error:
            logger.exception("Turn failed")
            events.put({"type": "error", "error": type(error).__name__})
        finally:
            events.put(None)

    threading.Thread(target=run, daemon=True).start()

    def lines() -> Iterator[str]:
        while (event := events.get()) is not None:
            yield json.dumps(event, ensure_ascii=False) + "\n"

    return lines()


# ============================================================
# APPLICATION
# ============================================================

def create_app(
    agent: AlphaAgent | None = None,
    index: FlyerIndex | None = None,
) -> FastAPI:
    """Without an agent, the default one is built in the background."""

    index = index or FlyerIndex()
    catalog = ProductCatalog(DEFAULT_CATALOG_DIR)
    catalog.load()
    conversations: dict[str, Conversation] = {}
    agent_ready: Future[AlphaAgent] = Future()
    loader = ThreadPoolExecutor(max_workers=1)

    if agent is not None:
        agent_ready.set_result(agent)

    def load_agent() -> None:
        try:
            agent_ready.set_result(build_default_agent())
        except Exception as error:
            logger.exception("The agent cannot start")
            agent_ready.set_exception(error)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        # Loading takes several seconds: the welcome screen does not wait.
        if agent is None:
            loader.submit(load_agent)
        yield
        loader.shutdown(wait=False)

    app = FastAPI(title="PanierPilot", lifespan=lifespan)

    # Refuses other host names, so a web page cannot reach this server by
    # pointing its own domain at 127.0.0.1.
    app.add_middleware(
        TrustedHostMiddleware,
        allowed_hosts=["127.0.0.1", "localhost", "testserver"],
    )

    def current_agent() -> AlphaAgent:
        try:
            return agent_ready.result(timeout=90)
        except Exception as error:
            raise HTTPException(503, "agent_unavailable") from error

    def conversation_of(thread_id: str) -> Conversation:
        if thread_id not in conversations:
            raise HTTPException(404, "unknown_conversation")
        return conversations[thread_id]

    # ---- Status --------------------------------------------------

    @app.get("/api/status")
    def status() -> dict:
        if not agent_ready.done():
            return {"agent": "starting"}
        return {"agent": "error" if agent_ready.exception() else "ready"}

    # ---- Conversations -------------------------------------------

    @app.post("/api/conversations", status_code=201)
    def create_conversation() -> dict:
        thread_id = uuid.uuid4().hex
        conversations[thread_id] = Conversation()
        return {"id": thread_id}

    @app.get("/api/conversations/{thread_id}")
    def read_conversation(thread_id: str) -> dict:
        conversation = conversation_of(thread_id)
        return {
            "flyer": conversation.flyer.model_dump(mode="json"),
            "messages": [
                message.model_dump(mode="json") for message in conversation.messages
            ],
        }

    @app.post("/api/conversations/{thread_id}/messages")
    def send_message(thread_id: str, body: MessageBody) -> StreamingResponse:

        conversation = conversation_of(thread_id)
        agent = current_agent()

        # The checkpointer must not receive two turns of a thread at once.
        if not conversation.lock.acquire(blocking=False):
            raise HTTPException(409, "turn_in_progress")

        def work(send) -> None:
            try:
                builder = FlyerBuilder(agent.pipeline, index)
                reply = run_turn(
                    agent, builder, conversation, thread_id, body, send
                )
                conversation.messages += [
                    ChatMessage(role="user", text=body.text),
                    reply,
                ]
                send(
                    {
                        "type": "reply",
                        "message": reply.model_dump(mode="json"),
                        "flyer": conversation.flyer.model_dump(mode="json"),
                    }
                )
            finally:
                conversation.lock.release()

        return StreamingResponse(
            stream_turn(work), media_type="application/x-ndjson"
        )

    @app.post("/api/conversations/{thread_id}/questions")
    def ask(thread_id: str, body: QuestionBody) -> ChatMessage:
        """A question asked with a button: no LLM is needed to read it."""

        conversation = conversation_of(thread_id)
        requests = None if body.request_index is None else [body.request_index]
        text = answer(
            body.topic, conversation.flyer, body.lang, requests, body.offer_id
        )
        reply = ChatMessage(role="assistant", text=text)
        conversation.messages.append(reply)

        return reply

    @app.post("/api/conversations/{thread_id}/feedback")
    def give_feedback(thread_id: str, body: FeedbackBody) -> dict:
        """The user's opinion of one reply. A second one replaces the first."""

        conversation = conversation_of(thread_id)
        reply = next(
            (m for m in conversation.messages if m.trace_id == body.trace_id), None
        )
        if reply is None:
            raise HTTPException(404, "unknown_reply")

        saved = record_feedback(
            body.trace_id,
            body.value,
            body.comment,
            source="web",
            # The page can word the answer differently from the agent.
            reply_shown=reply.text,
            previous_id=conversation.feedback_ids.get(body.trace_id),
        )
        if saved is None:
            raise HTTPException(503, "feedback_unavailable")

        conversation.feedback_ids[body.trace_id] = saved
        reply.feedback = body.value

        return {"recorded": True}

    # ---- Catalogue and original flyers ---------------------------

    @app.get("/api/offers")
    def read_offers(ids: list[str] = Query(default=[], max_length=200)) -> dict:
        """Current offers, so a saved shopping list never shows an old price."""

        wanted = set(ids)
        found = {}

        for store, products in catalog.catalog.items():
            for product in products:
                offer_id = offer_id_for(store, product)
                if offer_id in wanted:
                    card = offer_card(index, store, product, offer_id)
                    card.reference = index.locate(store, product)
                    found[offer_id] = card.model_dump(mode="json")

        return found

    @app.get("/api/flyers/{store}/{page}.png")
    def flyer_page(store: Store, page: int) -> FileResponse:
        path = index.page_path(store, page)
        if path is None:
            raise HTTPException(404, "unknown_page")
        return FileResponse(path, headers={"Cache-Control": "max-age=3600"})

    @app.get("/api/art/{store}/{number}.png")
    def art(store: Store, number: int) -> Response:
        image = index.art(store, number)
        if image is None:
            raise HTTPException(404, "unknown_art")
        return Response(
            image,
            media_type="image/png",
            headers={"Cache-Control": "max-age=3600"},
        )

    # Last: it answers every other path.
    app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")

    return app


def main() -> None:

    import uvicorn

    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

    # Said here, because the system's own error does not say what to do.
    with socket.socket() as probe:
        if probe.connect_ex((HOST, PORT)) == 0:
            sys.exit(
                f"Le port {PORT} est déjà utilisé. PanierPilot est probablement "
                f"déjà en marche : ouvrez http://{HOST}:{PORT}\n"
                f"Sinon, fermez l'autre programme (Ctrl+C dans son terminal) "
                f"et relancez."
            )

    print(f"PanierPilot : http://{HOST}:{PORT}  (Ctrl+C pour arrêter)")
    uvicorn.run(create_app(), host=HOST, port=PORT, log_level="warning")


if __name__ == "__main__":
    main()
