import json
from decimal import Decimal
from pathlib import Path

from pydantic import ValidationError

from src.alpha.schemas.schema_product import RawProduct
from src.alpha.schemas.schema_store import Store


class ProductCatalog:
    """Load and provide access to grocery catalogues."""

    def __init__(self, catalog_dir: Path) -> None:
        self.catalog_dir = Path(catalog_dir)
        self.catalog: dict[Store, list[RawProduct]] = {}

    def load(self) -> dict[Store, list[RawProduct]]:
        """Load and validate all store catalogues."""

        if not self.catalog_dir.is_dir():
            raise NotADirectoryError(
                f"Invalid catalogue directory: {self.catalog_dir}"
            )

        catalog: dict[Store, list[RawProduct]] = {}

        for store_dir in sorted(self.catalog_dir.iterdir()):

            if not store_dir.is_dir():
                continue

            products_file = store_dir / "products.json"

            if not products_file.is_file():
                continue

            store = Store(store_dir.name)

            data = json.loads(
                products_file.read_text(encoding="utf-8"),
                parse_float=Decimal,
            )

            if not isinstance(data, list):
                raise ValueError(
                    f"Expected a list in {products_file}"
                )

            products: list[RawProduct] = []

            for index, item in enumerate(data):
                try:
                    product = RawProduct.model_validate(item)
                    products.append(product)

                except ValidationError as error:
                    raise ValueError(
                        f"Invalid product in {products_file}, "
                        f"record index: {index}"
                    ) from error

            catalog[store] = products

        if not catalog:
            raise ValueError("No store catalogues were loaded.")

        self.catalog = catalog

        return self.catalog

    def get_products(self, store: Store) -> list[RawProduct]:
        """Return products available at a specific store."""
        return self.catalog.get(store, [])

    def count_products(self) -> int:
        """Return the total number of loaded products."""
        return sum(
            len(products)
            for products in self.catalog.values()
        )


if __name__ == "__main__":

    data_dir = (
        Path(__file__).resolve().parents[3]
        / "Project_Alpha_Products_V3"
    )

    catalog = ProductCatalog(data_dir)
    catalog.load()

    for store, products in catalog.catalog.items():
        print(f"{store.value}: {len(products)} products")

    print(f"Total products: {catalog.count_products()}")