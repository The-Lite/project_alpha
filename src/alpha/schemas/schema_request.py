from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

from src.alpha.schemas.schema_store import Store

NonNegativeCents = Annotated[int, Field(ge=0)]


class ProductRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    name: str = Field(
        ...,
        min_length=1,
        description="Generic product name in French, excluding brand and package size",
    )
    brand: str | None = Field(
        default=None,
        description="Brand explicitly requested by the user, otherwise null",
    )
    size: str | None = Field(
        default=None,
        description="Exact package size, only when the user accepts no other size, otherwise null",
    )
    amount: str | None = Field(
        default=None,
        description="Approximate weight, volume or count wanted, such as '1 kg'. Flexible: used to estimate prices, never to reject a product",
    )


class BasketRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    products: list[ProductRequest] = Field(
        min_length=1,
        description="List of requested products.",
    )

    budget_cents: NonNegativeCents | None = Field(
        default=None,
        description="Maximum basket budget in Canadian cents.",
    )

    max_stores: int = Field(
        default=2,
        le=len(Store),
        ge=1,
        strict=True,
        description="Maximum number of stores the user is willing to visit.",
    )

    allowed_stores: list[Store] | None = Field(
        default=None,
        min_length=1,
        description="Eligible shopping destinations. Null means all stores.",
    )

    price_match_enabled: bool = Field(
        default=False,
        strict=True,
        description=(
            "Whether eligible competitor prices can be "
            "matched at EcoMax when optimizing the basket."
        ),
    )
