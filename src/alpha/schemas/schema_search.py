from enum import Enum

from pydantic import BaseModel, ConfigDict, Field

from src.alpha.schemas.schema_product import RawProduct
from src.alpha.schemas.schema_request import ProductRequest
from src.alpha.schemas.schema_store import Store


class SearchStatus(str, Enum):
    FOUND = "found"
    PRODUCT_NOT_FOUND = "product_not_found"
    BRAND_NOT_FOUND = "brand_not_found"
    BRAND_CONFIRMATION_REQUIRED = "brand_confirmation_required"
    CONSTRAINT_MISMATCH = "constraint_mismatch"


class SearchResult(BaseModel):
    """Represents the result of a product search."""

    model_config = ConfigDict(extra="forbid")

    status: SearchStatus

    request: ProductRequest

    matches: dict[Store, list[RawProduct]] = Field(
        default_factory=dict,
        description="Eligible products grouped by store.",
    )

    suggested_brands: list[str] = Field(
        default_factory=list,
        description="Possible brand names requiring user confirmation.",
    )

    reason: str | None = Field(
        default=None,
        description="Explanation of why the search could not be completed.",
    )
