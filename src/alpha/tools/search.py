import json
import re
import unicodedata

from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path

from src.alpha.schemas.schema_product import RawProduct
from src.alpha.schemas.schema_request import ProductRequest
from src.alpha.schemas.schema_search import SearchResult, SearchStatus
from src.alpha.schemas.schema_store import Store
from src.alpha.tools.catalog import ProductCatalog


# ============================================================
# CONFIGURATION
# ============================================================

BRAND_MATCH_CUTOFF = 0.8
MAX_BRAND_SUGGESTIONS = 3
NORMALIZATION_CACHE_SIZE = 4096


class ProductSearch:
    """Find catalogue products matching a user's requirements."""

    # ========================================================
    # 1. INITIALIZATION
    # ========================================================

    def __init__(self, catalog: ProductCatalog) -> None:

        self._catalog = catalog

        self._brands = self._load_brands(
            catalog.catalog_dir / "brand.json"
        )

    # ========================================================
    # 2. MAIN SEARCH FUNCTION
    # ========================================================

    def search(
        self,
        request: ProductRequest,
        allowed_stores: list[Store] | None = None,
    ) -> SearchResult:
        """
        Search for products matching the user's requirements.

        Processing steps:
            1. Find products matching the requested name.
            2. Apply store restrictions.
            3. Resolve the requested brand.
            4. Apply brand and size constraints.
            5. Return a structured search result.
        """

        # ----------------------------------------------------
        # Step 1: Find products by name across all stores.
        # ----------------------------------------------------

        name_matches: dict[Store, list[RawProduct]] = {}

        for store, products in self._catalog.catalog.items():

            matches = [
                product
                for product in products
                if self._matches_name(
                    request.name,
                    product.name,
                )
            ]

            if matches:
                name_matches[store] = matches

        if not name_matches:
            return SearchResult(
                status=SearchStatus.PRODUCT_NOT_FOUND,
                request=request,
                reason="No products match the requested name.",
            )

        # ----------------------------------------------------
        # Step 2: Apply store restrictions.
        # ----------------------------------------------------

        store_matches = {
            store: products
            for store, products in name_matches.items()
            if allowed_stores is None or store in allowed_stores
        }

        if not store_matches:
            return SearchResult(
                status=SearchStatus.CONSTRAINT_MISMATCH,
                request=request,
                reason=(
                    "The product exists, but not in the "
                    "allowed stores."
                ),
            )

        # ----------------------------------------------------
        # Step 3: Resolve the requested brand.
        # ----------------------------------------------------

        resolved_brands: set[str] | None = None

        if request.brand is not None:

            exact_brands, suggested_brands = (
                self._resolve_brand(request.brand)
            )

            if exact_brands:
                resolved_brands = exact_brands

            elif suggested_brands:
                return SearchResult(
                    status=(
                        SearchStatus.BRAND_CONFIRMATION_REQUIRED
                    ),
                    request=request,
                    suggested_brands=suggested_brands,
                    reason=(
                        "The requested brand could not be "
                        "identified exactly."
                    ),
                )

            else:
                return SearchResult(
                    status=SearchStatus.BRAND_NOT_FOUND,
                    request=request,
                    reason="Unknown requested brand.",
                )

        # ----------------------------------------------------
        # Step 4: Apply brand constraints.
        # ----------------------------------------------------

        brand_matches: dict[Store, list[RawProduct]] = {}

        for store, products in store_matches.items():

            matches = [
                product
                for product in products
                if self._matches_brand(
                    resolved_brands,
                    product.brand,
                )
            ]

            if matches:
                brand_matches[store] = matches

        if not brand_matches:
            return SearchResult(
                status=SearchStatus.CONSTRAINT_MISMATCH,
                request=request,
                reason=(
                    "The product exists, but not with "
                    "the requested brand in the allowed stores."
                ),
            )

        # ----------------------------------------------------
        # Step 5: Apply package-size constraints.
        # ----------------------------------------------------

        results: dict[Store, list[RawProduct]] = {}

        for store, products in brand_matches.items():

            matches = [
                product
                for product in products
                if self._matches_size(
                    request.size,
                    product.unit,
                )
            ]

            if matches:
                results[store] = matches

        if not results:
            return SearchResult(
                status=SearchStatus.CONSTRAINT_MISMATCH,
                request=request,
                reason=(
                    "The product exists, but the requested "
                    "package size is unavailable under the "
                    "current brand and store restrictions."
                ),
            )

        # ----------------------------------------------------
        # Step 6: Return eligible candidates.
        # ----------------------------------------------------

        return SearchResult(
            status=SearchStatus.FOUND,
            request=request,
            matches=results,
        )

    # ========================================================
    # 3. BRAND VOCABULARY LOADING
    # ========================================================

    @staticmethod
    def _load_brands(brands_file: Path) -> list[str]:
        """
        Load and validate the known brand vocabulary.

        Expected JSON format:
            ["Budget+", "Élevage du Nord", ...]
        """

        if not brands_file.is_file():
            raise FileNotFoundError(
                f"Brand file not found: {brands_file}"
            )

        data = json.loads(
            brands_file.read_text(encoding="utf-8")
        )

        # Validate the structure of the JSON file.

        if not isinstance(data, list):
            raise ValueError(
                "brand.json must contain a list of strings."
            )

        # Validate each individual brand.

        brands: set[str] = set()

        for index, brand in enumerate(data):

            if not isinstance(brand, str) or not brand.strip():
                raise ValueError(
                    f"Invalid brand at index {index} "
                    f"in {brands_file}"
                )

            brands.add(brand.strip())

        # Remove duplicate values and ensure deterministic order.

        return sorted(brands)

    # ========================================================
    # 4. TEXT NORMALIZATION
    # ========================================================

    @staticmethod
    @lru_cache(maxsize=NORMALIZATION_CACHE_SIZE)
    def _normalize(text: str) -> str:
        """
        Normalize text for case-insensitive comparisons.

        Operations:
            - Unicode decomposition.
            - Accent removal.
            - Case folding.
            - French ligature replacement.
            - Whitespace normalization.

        Examples:
            "Élevage du Nord" -> "elevage du nord"
            "Œufs"            -> "oeufs"
            "  PÂTES  "       -> "pates"
        """

        text = unicodedata.normalize("NFKD", text)

        text = "".join(
            character
            for character in text
            if not unicodedata.combining(character)
        )

        text = text.casefold()

        text = (
            text
            .replace("œ", "oe")
            .replace("æ", "ae")
        )

        return " ".join(text.split())

    # ========================================================
    # 5. PRODUCT NAME MATCHING
    # ========================================================

    def _tokenize(self, text: str) -> set[str]:
        """
        Convert a product name into normalized word tokens.

        Example:
            "Poitrines de poulet"
            -> {"poitrine", "de", "poulet"}
        """

        normalized = self._normalize(text)

        # Extract words and separate punctuation.

        words = re.findall(r"[a-z0-9]+", normalized)

        # Basic handling of French plural forms.
        # This is intentionally a simple MVP heuristic.

        return {
            self._simplify_plural(word)
            for word in words
        }

    @staticmethod
    def _simplify_plural(word: str) -> str:
        """
        Handle simple plural forms ending with 's'.

        Examples:
            "poitrines" -> "poitrine"
            "pommes"    -> "pomme"
            "oeufs"     -> "oeuf"
        """

        if len(word) > 3 and word.endswith("s"):
            return word[:-1]

        return word

    def _matches_name(
        self,
        requested_name: str,
        product_name: str,
    ) -> bool:
        """
        Check whether every requested token exists
        in the catalogue product name.

        Examples:
            "poitrine poulet" / "Poitrines de poulet"
                -> True

            "lait" / "Laitue romaine"
                -> False
        """

        requested_tokens = self._tokenize(requested_name)
        product_tokens = self._tokenize(product_name)

        # Prevent an empty query from matching everything.

        if not requested_tokens:
            return False

        return requested_tokens.issubset(product_tokens)

    # ========================================================
    # 6. BRAND RESOLUTION AND MATCHING
    # ========================================================

    def _resolve_brand(
        self,
        requested_brand: str,
    ) -> tuple[set[str], list[str]]:
        """
        Resolve a requested brand against the vocabulary.

        Returns:
            exact_brands:
                Confirmed normalized brand matches.

            suggested_brands:
                Approximate matches requiring confirmation.
        """

        requested_brand = self._normalize(requested_brand)

        # Prevent empty strings from reaching fuzzy matching.

        if not requested_brand:
            return set(), []

        # ----------------------------------------------------
        # First priority: normalized exact matching.
        # ----------------------------------------------------

        exact_brands = {
            self._normalize(brand)
            for brand in self._brands
            if self._normalize(brand) == requested_brand
        }

        if exact_brands:
            return exact_brands, []

        # ----------------------------------------------------
        # Second priority: fuzzy brand matching.
        # ----------------------------------------------------

        scores = [
            (
                brand,
                self._brand_score(requested_brand, brand),
            )
            for brand in self._brands
        ]

        # Keep only sufficiently similar brands.

        candidates = [
            (brand, score)
            for brand, score in scores
            if score >= BRAND_MATCH_CUTOFF
        ]

        # Highest similarity first.
        # Brand name breaks ties deterministically.

        candidates.sort(
            key=lambda candidate: (
                -candidate[1],
                candidate[0],
            )
        )

        suggested_brands = [
            brand
            for brand, _ in candidates[
                :MAX_BRAND_SUGGESTIONS
            ]
        ]

        return set(), suggested_brands

    def _brand_score(
        self,
        requested_brand: str,
        catalogue_brand: str,
    ) -> float:
        """
        Calculate similarity between two brand names.

        Combines:
            1. Full-string similarity.
            2. Requested-word similarity.

        Returns a similarity score between 0 and 1.
        """

        requested_brand = self._normalize(requested_brand)
        catalogue_brand = self._normalize(catalogue_brand)

        requested_words = requested_brand.split()
        catalogue_words = catalogue_brand.split()

        # Protect against division by zero and empty sequences.

        if not requested_words or not catalogue_words:
            return 0.0

        # Full-string similarity.

        full_score = SequenceMatcher(
            None,
            requested_brand,
            catalogue_brand,
        ).ratio()

        # Word-level similarity.

        word_scores = [
            max(
                SequenceMatcher(
                    None,
                    requested_word,
                    catalogue_word,
                ).ratio()
                for catalogue_word in catalogue_words
            )
            for requested_word in requested_words
        ]

        word_score = sum(word_scores) / len(word_scores)

        # Allow both spelling errors and partial brand names.
        # Approximate matches are suggestions, not confirmed
        # brands.

        return max(full_score, word_score)

    def _matches_brand(
        self,
        resolved_brands: set[str] | None,
        product_brand: str | None,
    ) -> bool:
        """
        Check whether a product respects the brand restriction.

        No requested brand means every brand is eligible.
        """

        if resolved_brands is None:
            return True

        if product_brand is None:
            return False

        return (
            self._normalize(product_brand)
            in resolved_brands
        )

    # ========================================================
    # 7. PACKAGE-SIZE MATCHING
    # ========================================================

    def _normalize_size(self, size: str) -> str:
        """
        Normalize package sizes for basic comparison.

        Examples:
            "500 g"  -> "500g"
            "1,5 kg" -> "1.5kg"
            "2 L"    -> "2l"
        """

        return (
            self._normalize(size)
            .replace(",", ".")
            .replace(" ", "")
        )

    def _matches_size(
        self,
        requested_size: str | None,
        product_unit: str | None,
    ) -> bool:
        """
        Check whether the requested package size is available.

        No requested size means every size is eligible.
        """

        if requested_size is None:
            return True

        if product_unit is None:
            return False

        return (
            self._normalize_size(requested_size)
            == self._normalize_size(product_unit)
        )



if __name__ == "__main__":
    # ============================================================
    # INITIALIZE THE CATALOGUE
    # ============================================================

    data_dir = (
        Path(__file__).resolve().parents[3]
        / "Project_Alpha_Products_V3"
    )

    catalog = ProductCatalog(data_dir)
    catalog.load()

    search_engine = ProductSearch(catalog)


    # ============================================================
    # INTERACTIVE SEARCH TESTING
    # ============================================================

    while True:

        print("\n" + "=" * 60)
        print("PROJECT ALPHA — PRODUCT SEARCH")
        print("=" * 60)

        name = input("Product name (or exit): ").strip()

        if name.casefold() == "exit":
            break

        if not name:
            continue

        brand = input("Brand (optional): ").strip() or None
        size = input("Size (optional): ").strip() or None

        request = ProductRequest(
            name=name,
            brand=brand,
            size=size,
        )

        result = search_engine.search(request)

        print("\nStatus:", result.status.value)

        if result.reason:
            print("Reason:", result.reason)

        if result.suggested_brands:
            print("Suggested brands:")

            for brand in result.suggested_brands:
                print(f"  - {brand}")

        for store, products in result.matches.items():

            print(f"\nStore: {store.value}")
            print("-" * 50)

            for product in products:

                print(
                    f"{product.name} | "
                    f"{product.brand or 'N/A'} | "
                    f"{product.unit or 'N/A'} | "
                    f"${product.price:.2f}"
                )

        total = sum(
            len(products)
            for products in result.matches.values()
        )

        print(f"\nTotal eligible products: {total}")