"""
The agent's public interface: one message in, one structured response out.

    agent = build_default_agent()
    response = agent.send("Je veux du lait et du pain.", thread_id="demo")

The terminal uses it today and a web application can use it tomorrow.
Nothing here prints or formats for a screen.
"""

import logging
import time

from typing import Callable

from langchain_core.messages import HumanMessage

from src.alpha.agents.graph import build_graph
from src.alpha.agents.guardrails import MAX_MESSAGE_LENGTH, check_input
from src.alpha.agents.nodes import AgentNodes
from src.alpha.agents.state import (
    AgentResponse,
    AgentState,
    ProductTrace,
    StepTiming,
    TurnStatus,
)
from src.alpha.llm import (
    INTENT_PROMPT_NAME,
    INTENT_PROMPT_VERSION,
    IntentExtractor,
)
from src.alpha.memory import PreferenceStore
from src.alpha.models.common import trace_span
from src.alpha.schemas.schema_intent import ConversationBasket
from src.alpha.tools.pipeline import RetrievalPipeline, build_default_pipeline
from src.alpha.tools.pricing import is_sold_by_weight
from src.alpha.tools.semantic_filter import REPO_ROOT, load_registered_prompt
from src.alpha.tracing import record_input, record_output, trace_id_of

logger = logging.getLogger(__name__)

EXPERIMENT_NAME = "alpha-agent"


class AlphaAgent:
    """A conversational grocery assistant."""

    def __init__(
        self,
        extractor: IntentExtractor,
        pipeline: RetrievalPipeline,
        preferences: PreferenceStore,
    ) -> None:
        self.extractor = extractor
        self.pipeline = pipeline
        self.preferences = preferences
        self.graph = build_graph(AgentNodes(extractor, pipeline, preferences))

    def send(
        self,
        message: str,
        thread_id: str,
        on_step: Callable[[str], None] | None = None,
    ) -> AgentResponse:
        """
        Process one user message in the conversation `thread_id`.

        `on_step` receives the name of each node at the moment it starts.
        """

        refusal = check_input(message)

        if refusal is not None:
            return self._refuse(message, thread_id, refusal)

        # The checkpointer loads and saves the state under this identifier.
        config = {"configurable": {"thread_id": thread_id}}
        new_input = {"messages": [HumanMessage(message)]}

        started_at: dict[str, float] = {}
        steps: list[StepTiming] = []

        with trace_span("alpha.turn", span_type="AGENT") as span:

            record_input(span, message, thread_id, self.state(thread_id))

            # "tasks" gives one event when a node starts, one when it ends.
            for event in self.graph.stream(
                new_input, config, stream_mode="tasks"
            ):
                if "input" in event:
                    started_at[event["id"]] = time.perf_counter()
                    if on_step is not None:
                        on_step(event["name"])
                else:
                    seconds = time.perf_counter() - started_at[event["id"]]
                    steps.append(StepTiming(node=event["name"], seconds=seconds))

            response = self._build_response(thread_id, steps)
            response.trace_id = trace_id_of(span)
            record_output(span, response, self.state(thread_id))

        return response

    def _refuse(self, message: str, thread_id: str, text: str) -> AgentResponse:
        """Answer without the graph: no model call, and nothing changes."""

        with trace_span("alpha.turn", span_type="AGENT") as span:

            state = self.state(thread_id)
            record_input(span, message[:MAX_MESSAGE_LENGTH], thread_id, state)

            response = self._build_response(thread_id, steps=[])
            response.status = TurnStatus.ANSWER
            response.text = text
            response.notes = []
            response.error = None
            response.guardrails = ["message_too_long"]
            response.trace_id = trace_id_of(span)
            record_output(span, response, state)

        return response

    def current(self, thread_id: str) -> AgentResponse:
        """Read a conversation without sending a message."""

        return self._build_response(thread_id, steps=[])

    def state(self, thread_id: str) -> AgentState:
        """
        Everything the graph remembers, including the offers it did not
        select. The web flyer is built from it.
        """

        config = {"configurable": {"thread_id": thread_id}}

        return self.graph.get_state(config).values

    def _build_response(
        self,
        thread_id: str,
        steps: list[StepTiming],
    ) -> AgentResponse:

        state = self.state(thread_id)
        messages = state.get("messages", [])

        products = [
            ProductTrace(
                product=result.request.name,
                retrieved=len(result.retrieved_offers),
                validated=len(result.offers),
                sold_by_weight=sum(
                    is_sold_by_weight(offer.product) for offer in result.offers
                ),
                search_status=result.status.value,
                semantic_outcome=result.semantic_outcome.value,
            )
            for result in state.get("search_results", [])
        ]

        return AgentResponse(
            thread_id=thread_id,
            status=state.get("status", TurnStatus.ANSWER),
            text=messages[-1].content if messages else "",
            notes=state.get("notes", []),
            basket=state.get("basket") or ConversationBasket(),
            basket_result=state.get("basket_result"),
            partial_result=state.get("partial_result"),
            pending_question=state.get("pending_question"),
            error=state.get("error"),
            guardrails=state.get("guardrails", []),
            steps=steps,
            products=products,
        )


# ============================================================
# DEFAULT CONFIGURATION
# ============================================================

def build_default_agent() -> AlphaAgent:
    """
    Build the agent with Claude Haiku and the prompts pinned in MLflow.

    Raises:
        PromptRegistryError: a pinned prompt is not registered.
        CredentialsError: no gateway credential is configured.
    """

    # First, because it also loads `.env` and points MLflow at our store.
    pipeline = build_default_pipeline()
    prompt = load_registered_prompt(INTENT_PROMPT_NAME, INTENT_PROMPT_VERSION)

    _select_experiment()

    return AlphaAgent(
        extractor=IntentExtractor(prompt.text, prompt_uri=prompt.uri),
        pipeline=pipeline,
        preferences=PreferenceStore(),
    )


def _select_experiment() -> None:
    """Group the agent's traces. A failure must not stop the agent."""

    import mlflow

    try:
        if mlflow.get_experiment_by_name(EXPERIMENT_NAME) is None:
            folder = REPO_ROOT / "mlruns" / EXPERIMENT_NAME
            mlflow.create_experiment(
                EXPERIMENT_NAME, artifact_location=folder.as_uri()
            )
        mlflow.set_experiment(EXPERIMENT_NAME)

    except Exception:
        logger.warning("MLflow experiment unavailable", exc_info=True)
