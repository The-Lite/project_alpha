"""
Find a catalogue offer in the original store flyers.

The flyers and the catalogues are two different datasets: the flyers print 20
products per store, the catalogues hold 50, and prices often differ. An offer
is therefore looked up by brand, name and size, and the printed price is
reported next to the catalogue price instead of being assumed equal.
"""

import io
import json

from datetime import date
from decimal import Decimal
from functools import lru_cache
from pathlib import Path

import numpy as np

from src.alpha.schemas.schema_flyer import FlyerReference, ReferenceStatus
from src.alpha.schemas.schema_product import RawProduct
from src.alpha.schemas.schema_store import Store
from src.alpha.tools.pricing import parse_measure, price_to_cents
from src.alpha.tools.search import ProductSearch

DEFAULT_FLYER_DIR = Path(__file__).resolve().parents[3] / "Alpha_Synthetic_Flyers"

# Printed on every page and documented in the dataset's README. The dataset
# has no machine-readable period.
VALID_FROM = date(2026, 10, 22)
VALID_TO = date(2026, 10, 28)

UNBRANDED = "Sans marque"

# Where the drawing is inside a product card: left, top, right, bottom, as
# fractions of the card. Each store has its own layout, with wide and tall
# cards. Stores are in order of preference: largest and cleanest first.
ART_AREAS = {
    Store.ECOMAX: {"wide": (0.012, 0.18, 0.385, 0.97)},
    Store.FAMILIPRIX: {
        "wide": (0.02, 0.10, 0.46, 0.97),
        "tall": (0.03, 0.09, 0.97, 0.465),
    },
    Store.RABAIS_PLUS: {"tall": (0.04, 0.205, 0.96, 0.465)},
    Store.MARCHE_RUISSEAU: {
        "wide": (0.06, 0.08, 0.36, 0.95),
        "tall": (0.10, 0.06, 0.90, 0.435),
    },
    Store.PANIER_CENTRAL: {"wide": (0.022, 0.27, 0.125, 0.985)},
}


def size_key(unit: str | None) -> str:
    """The same text for sizes that mean the same: "12 × 355 mL", "12 x 355 mL"."""

    measure = parse_measure(unit)

    if measure is None:
        return ProductSearch._normalize(unit or "")

    if measure.kind == "weight" and not measure.has_number:
        return "by weight"

    return f"{measure.kind} {measure.quantity.normalize():f}"


def product_key(brand: str | None, name: str) -> tuple[str, str]:
    normalize = ProductSearch._normalize
    return normalize(brand or UNBRANDED), normalize(name)


def art_key(brand: str | None, name: str) -> tuple[str, str]:
    """Also ignores plurals: a drawing of one or two fillets is the same."""

    brand, name = product_key(brand, name)
    words = [ProductSearch._simplify_plural(word) for word in name.split()]

    return brand, " ".join(words)


class FlyerIndex:
    """The printed flyers: pages, product cards and drawings."""

    def __init__(
        self,
        folder: Path = DEFAULT_FLYER_DIR,
        today: date | None = None,
    ) -> None:
        self.folder = Path(folder)
        self.today = today

        self.cards: dict[Store, list[dict]] = {}
        self._by_product: dict[tuple, dict] = {}
        self._art: dict[tuple[str, str], str] = {}
        self._art_by_name: dict[str, str] = {}

        regions = self.folder / "proof_regions.json"

        # Without the flyers the application still works: no reference.
        # The page images are not in Git, so a fresh clone has only the regions.
        if not regions.is_file() or not any(
            self.folder.glob("*/flyer_page_*.png")
        ):
            return

        data = json.loads(
            regions.read_text(encoding="utf-8"), parse_float=Decimal
        )
        self.cards = {Store(name): cards for name, cards in data.items()}

        for store, cards in self.cards.items():
            for card in cards:
                key = (
                    store,
                    *product_key(card["brand"], card["name"]),
                    size_key(card["unit"]),
                )
                self._by_product[key] = card

        for store in ART_AREAS:
            for index, card in enumerate(self.cards.get(store, [])):
                url = f"/api/art/{store.value}/{index}.png"
                key = art_key(card["brand"], card["name"])
                self._art.setdefault(key, url)
                # An unbranded fresh product has no packaging to misrepresent,
                # so its drawing also suits a branded one of the same name.
                if card["brand"] == UNBRANDED:
                    self._art_by_name.setdefault(key[1], url)

    # --------------------------------------------------------

    def locate(self, store: Store, product: RawProduct) -> FlyerReference | None:
        """None when this store has no flyer at all."""

        cards = self.cards.get(store)

        if not cards:
            return None

        reference = FlyerReference(
            status=ReferenceStatus.NOT_PRINTED,
            pages=[
                f"/api/flyers/{store.value}/{page}.png"
                for page in range(1, max(card["page"] for card in cards) + 1)
            ],
            page=1,
            valid_from=VALID_FROM.isoformat(),
            valid_to=VALID_TO.isoformat(),
            expired=(self.today or date.today()) > VALID_TO,
        )

        card = self._by_product.get(
            (
                store,
                *product_key(product.brand, product.name),
                size_key(product.unit),
            )
        )

        # A price per kg is not a printed price per lb.
        same_unit = card is not None and (
            size_key(card["unit"]) != "by weight"
            or parse_measure(card["unit"]) == parse_measure(product.unit)
        )

        if not same_unit:
            return reference

        printed = price_to_cents(Decimal(card["price"]))
        width, height = self._page_size(store, card["page"])
        left, top, right, bottom = card["bbox_px"]

        return reference.model_copy(
            update={
                "status": ReferenceStatus.VERIFIED
                if printed == price_to_cents(product.price)
                else ReferenceStatus.PRICE_DIFFERS,
                "page": card["page"],
                "box": (
                    left / width,
                    top / height,
                    (right - left) / width,
                    (bottom - top) / height,
                ),
                "printed_price_cents": printed,
            }
        )

    def art_url(self, product: RawProduct) -> str | None:
        """A drawing of this product, from any store's flyer."""

        key = art_key(product.brand, product.name)

        return self._art.get(key) or self._art_by_name.get(key[1])

    # --------------------------------------------------------

    def page_path(self, store: Store, page: int) -> Path | None:

        path = self.folder / store.value / f"flyer_page_{page}.png"

        return path if path.is_file() else None

    @lru_cache(maxsize=None)
    def _page_size(self, store: Store, page: int) -> tuple[int, int]:

        from PIL import Image

        with Image.open(self.page_path(store, page)) as image:
            return image.size

    # Decoding a page is the slow part, and drawings are asked for in groups.
    # A decoded page takes 25 MB, so only a few are kept.
    @lru_cache(maxsize=4)
    def _page(self, store: Store, page: int):

        from PIL import Image

        with Image.open(self.page_path(store, page)) as image:
            return image.convert("RGB")

    @lru_cache(maxsize=256)
    def art(self, store: Store, index: int) -> bytes | None:
        """Cut one drawing out of its flyer page, on a transparent background."""

        from PIL import Image, ImageDraw

        cards = self.cards.get(store, [])

        if not 0 <= index < len(cards) or store not in ART_AREAS:
            return None

        card = cards[index]
        x0, y0, x1, y1 = card["bbox_px"]
        width, height = x1 - x0, y1 - y0

        areas = ART_AREAS[store]
        shape = "wide" if width > height * 1.45 else "tall"
        left, top, right, bottom = areas.get(shape) or next(iter(areas.values()))

        image = self._page(store, card["page"]).crop(
            (
                round(x0 + left * width),
                round(y0 + top * height),
                round(x0 + right * width),
                round(y0 + bottom * height),
            )
        )

        # Remove the card colour, starting from the edges so that white parts
        # of the drawing stay.
        marker = (255, 0, 254)
        last_x, last_y = image.width - 1, image.height - 1
        middle = (image.width // 2, image.height // 2)
        starts = [
            (0, 0), (last_x, 0), (0, last_y), (last_x, last_y),
            (middle[0], 0), (0, middle[1]), (last_x, middle[1]),
        ]
        paper = image.getpixel((last_x, 0))

        for start in starts:
            pixel = image.getpixel(start)
            if max(abs(a - b) for a, b in zip(pixel, paper)) <= 6:
                ImageDraw.floodfill(image, start, marker, thresh=14)

        pixels = np.array(image.convert("RGBA"))
        pixels[(pixels[:, :, :3] == marker).all(axis=2)] = 0
        image = Image.fromarray(pixels)
        image = image.crop(image.getbbox())
        image.thumbnail((440, 440))

        output = io.BytesIO()
        image.save(output, "PNG")

        return output.getvalue()
