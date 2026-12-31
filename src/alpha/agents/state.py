"""
The agent's state (what the graph remembers) and its public response.
"""

from enum import Enum
from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

from src.alpha.schemas.schema_basket import BasketResult
from src.alpha.schemas.schema_intent import BasketIntent, ConversationBasket
from src.alpha.schemas.schema_store import Store
from src.alpha.tools.pipeline import PipelineResult


class TurnStatus(str, Enum):
    """How one turn of conversation stands, or how it ended."""

    IN_PROGRESS = "in_progress"
    BASKET_READY = "basket_ready"
    NEEDS_CLARIFICATION = "needs_clarification"
    MISSING_PRODUCTS = "missing_products"
    NEEDS_WEIGHT = "needs_weight"
    INFEASIBLE = "infeasible"
    ANSWER = "answer"
    ERROR = "error"


class InfeasibilityHelp(BaseModel):
    """Facts computed by extra CP-SAT runs when no basket is possible."""

    # Cheapest basket with the same store limit but no budget.
    minimum_cost_cents: int | None = None

    # Smallest store limit that works with the same budget.
    stores_needed: int | None = None

    # Set when the store limit is the problem, whatever the budget: the
    # allowed stores that cover the most products, and what they lack.
    closest_stores: list[Store] = Field(default_factory=list)
    not_sold_there: list[str] = Field(default_factory=list)


class AgentState(TypedDict, total=False):
    """
    Shared by every node, and saved by the checkpointer after each step.

    A node returns only the fields it changes. A returned value replaces the
    old one, except for `messages`: its reducer, `add_messages`, appends.
    """

    # --- Kept from one turn to the next ---------------------
    messages: Annotated[list[AnyMessage], add_messages]

    # Source of truth: products, brands, sizes, budget, store limit.
    basket: ConversationBasket

    # What Alpha asked and is waiting for.
    pending_question: str | None

    # One entry per product: candidates, validated offers, failures.
    search_results: list[PipelineResult]

    # Last CP-SAT answer for the current basket. None once it changes.
    basket_result: BasketResult | None

    # CP-SAT answer for the products that have a price, while the others
    # wait for the user. Never presented as the complete basket.
    partial_result: BasketResult | None

    # --- Rewritten on every turn ----------------------------
    intent: BasketIntent | None
    infeasibility: InfeasibilityHelp | None
    notes: list[str]
    status: TurnStatus
    error: str | None

    # Names of the guardrails triggered in this turn.
    guardrails: list[str]


class StepTiming(BaseModel):
    """One node that really ran, and how long it took."""

    node: str
    seconds: float


class ProductTrace(BaseModel):
    """Counts for one product, for the debug display."""

    product: str
    retrieved: int
    validated: int
    sold_by_weight: int
    search_status: str
    semantic_outcome: str


class AgentResponse(BaseModel):
    """
    What `AlphaAgent.send()` returns. Contains no terminal formatting, so a
    web application can use it as it is.
    """

    thread_id: str
    status: TurnStatus
    text: str
    notes: list[str] = Field(default_factory=list)
    basket: ConversationBasket
    basket_result: BasketResult | None = None
    partial_result: BasketResult | None = None
    pending_question: str | None = None
    error: str | None = None

    guardrails: list[str] = Field(default_factory=list)

    # The MLflow trace of this turn. None when it was not recorded.
    trace_id: str | None = None

    steps: list[StepTiming] = Field(default_factory=list)
    products: list[ProductTrace] = Field(default_factory=list)
