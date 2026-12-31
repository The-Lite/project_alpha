"""
The graph: which node runs after which.

Routing reads the state and uses plain `if` statements. No LLM decides
where to go next.
"""

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from src.alpha.agents.nodes import AgentNodes
from src.alpha.agents.state import AgentState, InfeasibilityHelp, TurnStatus
from src.alpha.models.common import CallMetadata
from src.alpha.schemas import (
    BasketResult,
    MatchSource,
    OptimizationStatus,
    RetrieverName,
    SearchStatus,
    Store,
)
from src.alpha.schemas.schema_intent import (
    BasketIntent,
    ConversationBasket,
    IntentKind,
)
from src.alpha.schemas.schema_product import RawProduct
from src.alpha.schemas.schema_request import ProductRequest
from src.alpha.schemas.schema_retrieval import RetrievedOffer
from src.alpha.tools.pipeline import PipelineResult
from src.alpha.tools.semantic_filter import SemanticOutcome

# The checkpointer stores the state as bytes. These are our own types it is
# allowed to rebuild when it reads them back.
STATE_TYPES = [
    BasketIntent,
    BasketResult,
    CallMetadata,
    ConversationBasket,
    InfeasibilityHelp,
    IntentKind,
    MatchSource,
    OptimizationStatus,
    PipelineResult,
    ProductRequest,
    RawProduct,
    RetrievedOffer,
    RetrieverName,
    SearchStatus,
    SemanticOutcome,
    Store,
    TurnStatus,
]


# ============================================================
# ROUTING
# ============================================================

def after_understanding(state: AgentState) -> str:
    """Only a message that changes the basket needs the pipeline."""

    if state["status"] is not TurnStatus.IN_PROGRESS:
        return "respond"

    if state["intent"].kind is IntentKind.UPDATE_BASKET:
        return "update_basket"

    return "respond"


def after_step(next_node: str):
    """Continue to `next_node` unless the last node ended the turn."""

    def route(state: AgentState) -> str:
        if state["status"] is TurnStatus.IN_PROGRESS:
            return next_node
        return "respond"

    return route


# ============================================================
# GRAPH
# ============================================================

def build_graph(nodes: AgentNodes) -> CompiledStateGraph:

    graph = StateGraph(AgentState)

    graph.add_node("understand_request", nodes.understand_request)
    graph.add_node("update_basket", nodes.update_basket)
    graph.add_node("retrieve_products", nodes.retrieve_products)
    graph.add_node("filter_products", nodes.filter_products)
    graph.add_node("optimize", nodes.optimize)
    graph.add_node("respond", nodes.respond)

    graph.add_edge(START, "understand_request")

    graph.add_conditional_edges(
        "understand_request", after_understanding, ["update_basket", "respond"]
    )
    graph.add_conditional_edges(
        "update_basket",
        after_step("retrieve_products"),
        ["retrieve_products", "respond"],
    )
    graph.add_conditional_edges(
        "retrieve_products",
        after_step("filter_products"),
        ["filter_products", "respond"],
    )
    graph.add_conditional_edges(
        "filter_products", after_step("optimize"), ["optimize", "respond"]
    )

    graph.add_edge("optimize", "respond")
    graph.add_edge("respond", END)

    serializer = JsonPlusSerializer(
        allowed_msgpack_modules=[
            (type_.__module__, type_.__name__) for type_ in STATE_TYPES
        ]
    )

    return graph.compile(checkpointer=InMemorySaver(serde=serializer))
