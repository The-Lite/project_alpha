from decimal import Decimal

from pydantic import BaseModel, ConfigDict, Field


class RawProduct(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    name: str = Field(..., min_length=1, description="The name of the product")
    brand: str | None = Field(default=None, description="The brand of the product")
    price: Decimal = Field(
        allow_inf_nan=False,
        decimal_places=2,
        gt=0,
        description="The price of the product",
    )
    unit: str | None = Field(
        default=None, description="The unit of measurement for the product"
    )
