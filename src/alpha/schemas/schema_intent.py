"""
What the LLM understood from one user message.

The LLM never rewrites the basket. It returns the *changes* the user asked
for, and Python applies them. A constraint the user did not mention is
therefore never lost: nothing touches it.
"""

from enum import Enum

from pydantic import BaseModel, ConfigDict, Field

from src.alpha.schemas.schema_request import BasketRequest, ProductRequest


class ConversationBasket(BasketRequest):
    """
    A `BasketRequest` that may still be empty.

    A user can give a budget before naming any product, or remove the last
    one. Every other field and rule is inherited.
    """

    products: list[ProductRequest] = Field(default_factory=list)


class IntentKind(str, Enum):
    """The four things a message can be."""

    # Create or modify the basket, or answer a question about it.
    UPDATE_BASKET = "update_basket"

    # See the current basket, its price or its stores.
    SHOW_BASKET = "show_basket"

    # Greeting or general question. No optimization needed.
    GENERAL_QUESTION = "general_question"

    # The message cannot be applied without asking something first.
    CLARIFY = "clarify"


class ProductChange(BaseModel):
    """A change to one product already in the basket."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    number: int = Field(description="Product number in the current basket.")
    name: str | None = Field(default=None, description="New product name.")
    brand: str | None = Field(default=None, description="New required brand.")
    size: str | None = Field(default=None, description="New exact size.")
    amount: str | None = Field(default=None, description="New wanted amount.")
    remove_brand: bool = False
    remove_size: bool = Field(
        default=False, description="Forget the exact size and the amount."
    )


class ProductPreference(BaseModel):
    """A lasting preference for one product."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    product: str = Field(min_length=1)
    brand: str | None = None
    size: str | None = None


class Preferences(BaseModel):
    """Lasting preferences, also the format of the local JSON file."""

    model_config = ConfigDict(extra="forbid")

    max_stores: int | None = None
    products: list[ProductPreference] = Field(default_factory=list)

    @property
    def is_empty(self) -> bool:
        return self.max_stores is None and not self.products


class BasketIntent(BaseModel):
    """The structured answer expected from the intent prompt."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    kind: IntentKind

    start_over: bool = Field(
        default=False,
        description="True only if the user explicitly wants a new basket.",
    )

    add: list[ProductRequest] = Field(default_factory=list)
    change: list[ProductChange] = Field(default_factory=list)
    remove: list[int] = Field(
        default_factory=list,
        description="Numbers of the products to remove.",
    )

    budget_dollars: float | None = None
    remove_budget: bool = False
    max_stores: int | None = None
    price_match: bool | None = Field(
        default=None,
        description="Turn ÉcoMax price matching on or off. Null: not mentioned.",
    )

    remember: Preferences | None = Field(
        default=None,
        description="Only what the user explicitly asked to remember.",
    )

    unsupported: list[str] = Field(
        default_factory=list,
        description="Requests that cannot be handled, in short French.",
    )

    reply: str | None = Field(
        default=None,
        description="French answer or clarification question.",
    )

    @property
    def changes_basket(self) -> bool:
        return bool(
            self.start_over
            or self.add
            or self.change
            or self.remove
            or self.budget_dollars is not None
            or self.remove_budget
            or self.max_stores is not None
            or self.price_match is not None
        )
