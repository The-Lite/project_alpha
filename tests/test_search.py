"""
Unit tests for the frozen R1 deterministic baseline
(`src/alpha/tools/search.py`).

No test here touches a network, a model or a credential: the only
inputs are the committed JSON catalogue and small purpose-built
catalogues written under `tmp_path`.

`ProductSearch` is the FROZEN baseline every retriever is measured
against, so these tests describe what it *actually does*, not what
an ideal retriever would do. Where the behaviour is a known
limitation (no vocabulary expansion, a length-based plural guard,
no -x/-aux plurals), the test pins the real behaviour and says so
in a comment. A test in this file starting to fail means R1 changed
and the published comparison baseline moved with it.
"""

import json
import sys

from pathlib import Path

import pytest

from pydantic import ValidationError

ROOT = Path(__file__).resolve().parents[1]

for entry in (str(ROOT), str(ROOT / "src")):
    if entry not in sys.path:
        sys.path.insert(0, entry)

from src.alpha.schemas.schema_request import ProductRequest  # noqa: E402
from src.alpha.schemas.schema_search import (  # noqa: E402
    SearchResult,
    SearchStatus,
)
from src.alpha.schemas.schema_store import Store  # noqa: E402
from src.alpha.tools.catalog import ProductCatalog  # noqa: E402
from src.alpha.tools.search import (  # noqa: E402
    MAX_BRAND_SUGGESTIONS,
    ProductSearch,
)

CATALOG_DIR = ROOT / "Project_Alpha_Products_V3"


# ============================================================
# FIXTURES AND HELPERS
# ============================================================

@pytest.fixture(scope="session")
def catalog() -> ProductCatalog:
    """The real committed catalogue: 5 stores, 250 offers."""

    loaded = ProductCatalog(CATALOG_DIR)
    loaded.load()

    return loaded


@pytest.fixture(scope="session")
def search(catalog) -> ProductSearch:
    """The frozen baseline over the real catalogue."""

    return ProductSearch(catalog)


def build_catalog(
    directory: Path,
    products: dict[Store, list[dict]],
    brands: list[str],
) -> ProductSearch:
    """
    Write a miniature catalogue tree and return a search engine.

    Layout mirrors the real one:
        <directory>/brand.json
        <directory>/<Store value>/products.json
    """

    directory.mkdir(parents=True, exist_ok=True)

    (directory / "brand.json").write_text(
        json.dumps(brands, ensure_ascii=False),
        encoding="utf-8",
    )

    for store, items in products.items():

        store_dir = directory / store.value
        store_dir.mkdir(exist_ok=True)

        (store_dir / "products.json").write_text(
            json.dumps(items, ensure_ascii=False),
            encoding="utf-8",
        )

    catalog = ProductCatalog(directory)
    catalog.load()

    return ProductSearch(catalog)


def product_names(result: SearchResult) -> set[str]:
    """Every matched product name, across stores."""

    return {
        product.name
        for products in result.matches.values()
        for product in products
    }


def match_count(result: SearchResult) -> int:
    """Total number of matched offers."""

    return sum(
        len(products)
        for products in result.matches.values()
    )


# ============================================================
# 1. TEXT NORMALIZATION
# ============================================================

def test_normalization_strips_accents(search):
    assert search._normalize("Élevage du Nord") == "elevage du nord"


def test_normalization_expands_french_ligatures(search):
    assert search._normalize("Œufs") == "oeufs"
    assert search._normalize("Æther") == "aether"


def test_normalization_folds_case(search):
    assert search._normalize("PÂTES") == "pates"
    assert search._normalize("Côtelettes") == "cotelettes"


def test_normalization_collapses_whitespace(search):
    assert search._normalize("  Lait    2 %  ") == "lait 2 %"


def test_normalization_is_idempotent(search):
    once = search._normalize("Crème Glacée  À  La  Vanille")

    assert search._normalize(once) == once


# ============================================================
# 2. FRENCH PLURAL HANDLING (AND ITS LIMITS)
# ============================================================

def test_plural_s_is_stripped_from_long_words(search):
    assert search._simplify_plural("poitrines") == "poitrine"
    assert search._simplify_plural("pommes") == "pomme"
    assert search._simplify_plural("oeufs") == "oeuf"


def test_short_word_guard_protects_three_letter_words(search):
    # The guard is `len(word) > 3`, so singulars that legitimately
    # end in "s" survive only while they are short enough.
    assert search._simplify_plural("jus") == "jus"
    assert search._simplify_plural("os") == "os"


def test_short_word_guard_is_length_based_not_lexical(search):
    # BASELINE LIMITATION (pinned, not endorsed): the guard counts
    # characters, so the four-letter singulars "pois" and "maïs"
    # are mangled into "poi" and "mai". It is harmless only
    # because the query and the product name are mangled
    # identically; it is still the wrong rule.
    assert search._simplify_plural("pois") == "poi"
    assert search._simplify_plural("mais") == "mai"

    assert search._matches_name("pois", "Petits pois surgelés")


def test_x_plurals_are_not_handled(search):
    # BASELINE LIMITATION (pinned, not endorsed): R1 only knows the
    # "-s" plural. "-x"/"-aux" forms never reduce to their
    # singular, so a singular query misses a plural product name.
    assert search._simplify_plural("gateaux") == "gateaux"
    assert search._simplify_plural("journaux") == "journaux"

    assert not search._matches_name("gateau", "Gâteaux au chocolat")


def test_plural_query_matches_singular_product(search):
    result = search.search(ProductRequest(name="oeufs"))

    assert result.status is SearchStatus.FOUND
    assert "Œufs gros" in product_names(result)


# ============================================================
# 3. NAME MATCHING
# ============================================================

def test_matching_ignores_word_order_and_filler_words(search):
    assert search._matches_name("poitrine poulet", "Poitrines de poulet")
    assert search._matches_name("poulet poitrine", "Poitrines de poulet")


def test_matching_requires_every_requested_token(search):
    # "lait" is not a token of "Laitue romaine": matching is on
    # whole tokens, never on substrings.
    assert not search._matches_name("lait", "Laitue romaine")


def test_matching_is_a_subset_test_not_an_equality_test(search):
    assert search._matches_name("yogourt", "Yogourt grec vanille")
    assert not search._matches_name(
        "yogourt grec vanille",
        "Yogourt grec",
    )


def test_unmatchable_query_reports_product_not_found(search):
    result = search.search(ProductRequest(name="zzz-inexistant"))

    assert result.status is SearchStatus.PRODUCT_NOT_FOUND
    assert result.matches == {}
    assert result.reason is not None


# ============================================================
# 4. QUEBEC VOCABULARY — THE BASELINE'S RECALL GAP
# ============================================================

# These queries are real Quebec French and the matching products
# exist in the catalogue. R1 misses them because it performs no
# vocabulary expansion at all. The tests exist to PIN that gap as
# the measured R1 baseline, not to bless it. Do not "fix" them by
# editing search.py: the fix belongs in R2/R3.

@pytest.mark.parametrize(
    ("query", "unreachable_product"),
    [
        ("gruau", "Flocons d'avoine à cuisson rapide"),
        ("liqueur", "Boisson gazeuse cola"),
        ("pâtes", "Spaghetti"),
        ("chips", "Croustilles nature"),
        ("pastèque", "Melon d'eau sans pépins"),
        ("beurre de cacahuète", "Beurre d'arachide crémeux"),
    ],
)
def test_quebec_synonyms_are_missed_by_the_baseline(
    search,
    catalog,
    query,
    unreachable_product,
):
    present = any(
        product.name == unreachable_product
        for products in catalog.catalog.values()
        for product in products
    )

    assert present, "The target product must exist for the miss to count."

    result = search.search(ProductRequest(name=query))

    assert unreachable_product not in product_names(result)


def test_hypernym_queries_are_missed_by_the_baseline(search):
    # BASELINE LIMITATION: a category term does not expand to its
    # members. "poisson" never reaches a tilapia fillet.
    result = search.search(ProductRequest(name="poisson"))

    assert "Filets de tilapia" not in product_names(result)


# ============================================================
# 5. BRAND CONSTRAINTS
# ============================================================

def test_brand_exact_match_is_accent_and_case_insensitive(search):
    result = search.search(
        ProductRequest(name="poulet entier", brand="elevage DU nord")
    )

    assert result.status is SearchStatus.FOUND

    for products in result.matches.values():
        for product in products:
            assert product.brand == "Élevage du Nord"


def test_partial_brand_requires_confirmation(search):
    result = search.search(
        ProductRequest(name="croustilles", brand="Choix")
    )

    assert result.status is SearchStatus.BRAND_CONFIRMATION_REQUIRED
    assert result.suggested_brands == ["Choix Futé"]
    assert result.matches == {}


def test_misspelled_brand_requires_confirmation(search):
    result = search.search(
        ProductRequest(name="poulet entier", brand="Chef Maiso")
    )

    assert result.status is SearchStatus.BRAND_CONFIRMATION_REQUIRED
    assert "Chef Maison" in result.suggested_brands


def test_brand_suggestions_are_ranked_and_capped(tmp_path):
    # Five brands are near-identical to the request, so the cap and
    # the ordering rule (score descending, then brand name) are
    # both observable.
    engine = build_catalog(
        tmp_path / "brands",
        {
            Store.ECOMAX: [
                {
                    "name": "Pain blanc tranché",
                    "brand": "Boulange Nord",
                    "price": 3.29,
                    "unit": "675 g",
                }
            ]
        },
        [
            "Boulange Nord",
            "Boulange Nordet",
            "Boulange Nordik",
            "Boulange Nordique",
            "Boulange Nordet Plus",
            "Zebre Lointain",
        ],
    )

    _, suggested = engine._resolve_brand("Boulange Nordi")

    assert len(suggested) == MAX_BRAND_SUGGESTIONS
    assert "Zebre Lointain" not in suggested

    scores = [
        engine._brand_score("boulange nordi", brand)
        for brand in suggested
    ]

    assert scores == sorted(scores, reverse=True)


def test_brand_suggestions_are_deterministic(search):
    first = search._resolve_brand("Nord")
    second = search._resolve_brand("Nord")

    assert first == second
    assert len(first[1]) <= MAX_BRAND_SUGGESTIONS


def test_unknown_brand_reports_brand_not_found(search):
    result = search.search(
        ProductRequest(name="poulet entier", brand="Zorglub")
    )

    assert result.status is SearchStatus.BRAND_NOT_FOUND
    assert result.suggested_brands == []
    assert result.matches == {}


def test_product_without_a_brand_is_excluded_when_a_brand_is_asked(
    tmp_path,
):
    # The real catalogue always fills `brand` (unbranded items use
    # the literal brand "Sans marque"), so the None case needs a
    # purpose-built catalogue.
    engine = build_catalog(
        tmp_path / "nobrand",
        {
            Store.ECOMAX: [
                {
                    "name": "Tofu ferme",
                    "brand": None,
                    "price": 3.49,
                    "unit": "454 g",
                },
                {
                    "name": "Tofu ferme",
                    "brand": "Soleil Pur",
                    "price": 4.49,
                    "unit": "454 g",
                },
            ]
        },
        ["Soleil Pur"],
    )

    unconstrained = engine.search(ProductRequest(name="tofu"))

    assert match_count(unconstrained) == 2

    constrained = engine.search(
        ProductRequest(name="tofu", brand="Soleil Pur")
    )

    assert constrained.status is SearchStatus.FOUND
    assert match_count(constrained) == 1
    assert constrained.matches[Store.ECOMAX][0].brand == "Soleil Pur"


def test_brand_present_but_not_on_this_product_is_a_mismatch(search):
    result = search.search(
        ProductRequest(name="croustilles", brand="Nordik")
    )

    assert result.status is SearchStatus.CONSTRAINT_MISMATCH


# ============================================================
# 6. PACKAGE-SIZE CONSTRAINTS
# ============================================================

@pytest.mark.parametrize(
    "requested",
    ["500 g", "500g", "500 G", " 500  g "],
)
def test_equivalent_gram_sizes_all_match(search, requested):
    result = search.search(
        ProductRequest(name="saucisses italiennes", size=requested)
    )

    assert result.status is SearchStatus.FOUND

    for products in result.matches.values():
        for product in products:
            assert product.unit == "500 g"


@pytest.mark.parametrize(
    "requested",
    ["1,5 kg", "1.5kg", "1.5 KG"],
)
def test_decimal_comma_and_point_sizes_are_equivalent(
    search,
    requested,
):
    result = search.search(
        ProductRequest(name="croquettes poulet", size=requested)
    )

    assert result.status is SearchStatus.FOUND
    assert result.matches[Store.FAMILIPRIX][0].unit == "1,5 kg"


def test_wrong_size_is_a_constraint_mismatch(search):
    result = search.search(
        ProductRequest(name="croustilles nature", size="999 g")
    )

    assert result.status is SearchStatus.CONSTRAINT_MISMATCH
    assert result.matches == {}


def test_no_requested_size_accepts_every_size(search):
    result = search.search(ProductRequest(name="lait 2 %"))

    assert result.status is SearchStatus.FOUND

    units = {
        product.unit
        for products in result.matches.values()
        for product in products
    }

    assert len(units) > 1


def test_product_without_a_unit_is_excluded_when_a_size_is_asked(
    tmp_path,
):
    engine = build_catalog(
        tmp_path / "nounit",
        {
            Store.ECOMAX: [
                {
                    "name": "Tofu ferme",
                    "brand": "Soleil Pur",
                    "price": 3.49,
                    "unit": None,
                }
            ]
        },
        ["Soleil Pur"],
    )

    assert engine.search(
        ProductRequest(name="tofu")
    ).status is SearchStatus.FOUND

    assert engine.search(
        ProductRequest(name="tofu", size="454 g")
    ).status is SearchStatus.CONSTRAINT_MISMATCH


# ============================================================
# 7. STORE RESTRICTION
# ============================================================

def test_allowed_stores_filters_the_result(search):
    allowed = [Store.ECOMAX, Store.RABAIS_PLUS]

    result = search.search(
        ProductRequest(name="yogourt grec nature"),
        allowed_stores=allowed,
    )

    assert result.status is SearchStatus.FOUND
    assert set(result.matches) == set(allowed)


def test_absent_from_the_allowed_store_is_a_constraint_mismatch(
    search,
):
    # The distinction matters to the conversational layer: the
    # product exists, so the right answer is "not here", never
    # "no such product".
    result = search.search(
        ProductRequest(name="Filets de tilapia"),
        allowed_stores=[Store.RABAIS_PLUS],
    )

    assert result.status is SearchStatus.CONSTRAINT_MISMATCH
    assert result.status is not SearchStatus.PRODUCT_NOT_FOUND
    assert "allowed stores" in (result.reason or "")


def test_empty_allowed_stores_list_matches_nothing(search):
    result = search.search(
        ProductRequest(name="yogourt grec nature"),
        allowed_stores=[],
    )

    assert result.status is SearchStatus.CONSTRAINT_MISMATCH


# ============================================================
# 8. STATUS PRECEDENCE (THE ORDER R1 ACTUALLY IMPLEMENTS)
# ============================================================

def test_name_resolution_precedes_store_restriction(search):
    result = search.search(
        ProductRequest(name="zzz-inexistant"),
        allowed_stores=[Store.ECOMAX],
    )

    assert result.status is SearchStatus.PRODUCT_NOT_FOUND


def test_name_resolution_precedes_brand_resolution(search):
    result = search.search(
        ProductRequest(name="zzz-inexistant", brand="Zorglub")
    )

    assert result.status is SearchStatus.PRODUCT_NOT_FOUND


def test_store_restriction_precedes_brand_resolution(search):
    # The brand is unknown AND the store excludes the product; the
    # store check runs first, so the user is told about the store.
    result = search.search(
        ProductRequest(name="Filets de tilapia", brand="Zorglub"),
        allowed_stores=[Store.RABAIS_PLUS],
    )

    assert result.status is SearchStatus.CONSTRAINT_MISMATCH


def test_store_restriction_precedes_brand_confirmation(search):
    result = search.search(
        ProductRequest(name="Filets de tilapia", brand="Choix"),
        allowed_stores=[Store.RABAIS_PLUS],
    )

    assert result.status is SearchStatus.CONSTRAINT_MISMATCH
    assert result.suggested_brands == []


def test_brand_resolution_precedes_size_filtering(search):
    result = search.search(
        ProductRequest(
            name="croustilles nature",
            brand="Zorglub",
            size="999 g",
        )
    )

    assert result.status is SearchStatus.BRAND_NOT_FOUND


def test_brand_confirmation_precedes_size_filtering(search):
    result = search.search(
        ProductRequest(
            name="croustilles nature",
            brand="Choix",
            size="999 g",
        )
    )

    assert result.status is SearchStatus.BRAND_CONFIRMATION_REQUIRED
    assert result.suggested_brands == ["Choix Futé"]


# ============================================================
# 9. DEGENERATE QUERIES
# ============================================================

@pytest.mark.parametrize("name", ["", " ", "   \t  "])
def test_blank_query_is_rejected_by_the_contract(name):
    # `ProductRequest` strips whitespace and enforces min_length=1,
    # so a blank query never reaches the search engine at all.
    with pytest.raises(ValidationError):
        ProductRequest(name=name)


@pytest.mark.parametrize("name", ["!!!", "...", "-- , --", "???"])
def test_punctuation_only_query_matches_nothing(search, name):
    # Punctuation yields zero tokens, and the empty-token guard
    # stops an empty subset from matching every product.
    assert search._tokenize(name) == set()

    result = search.search(ProductRequest(name=name))

    assert result.status is SearchStatus.PRODUCT_NOT_FOUND
    assert result.matches == {}


def test_empty_token_set_never_matches_everything(search):
    assert not search._matches_name("", "Croustilles nature")
    assert not search._matches_name("   ", "Croustilles nature")


def test_an_unknown_brand_alone_cannot_widen_the_search(search):
    # A brand is a filter, never a query term.
    result = search.search(
        ProductRequest(name="zzz-inexistant", brand="Choix Futé")
    )

    assert result.matches == {}


# ============================================================
# 10. MULTI-STORE OFFERS — THE OPTIMIZER'S INVARIANT
# ============================================================

def test_identical_product_in_several_stores_is_never_collapsed(
    search,
):
    # This is the invariant the downstream CP-SAT optimizer depends
    # on: the same product name sold in five stores must come back
    # as five separate offers under five `Store` keys, each with
    # its own price. Collapsing them would make the cheapest basket
    # unrepresentable.
    result = search.search(ProductRequest(name="yogourt grec nature"))

    assert result.status is SearchStatus.FOUND
    assert len(result.matches) == 5

    prices = {}

    for store, products in result.matches.items():

        exact = [
            product
            for product in products
            if product.name == "Yogourt grec nature"
        ]

        assert len(exact) == 1, f"{store.value} lost its own offer."

        prices[store] = exact[0].price

    assert len(set(prices.values())) > 1, (
        "Per-store prices must survive retrieval."
    )


def test_duplicate_product_names_inside_one_store_are_both_kept(
    search,
):
    # Two package sizes of the same name in one store are two
    # distinct offers, not a duplicate to be de-duplicated.
    result = search.search(ProductRequest(name="oeufs gros"))

    ecomax = result.matches[Store.ECOMAX]
    units = sorted(product.unit for product in ecomax)

    assert units == ["12 unités", "18 unités"]


def test_same_name_different_price_in_two_stores(tmp_path):
    engine = build_catalog(
        tmp_path / "twostores",
        {
            Store.ECOMAX: [
                {
                    "name": "Tofu ferme",
                    "brand": "Soleil Pur",
                    "price": 3.49,
                    "unit": "454 g",
                }
            ],
            Store.RABAIS_PLUS: [
                {
                    "name": "Tofu ferme",
                    "brand": "Soleil Pur",
                    "price": 2.99,
                    "unit": "454 g",
                }
            ],
        },
        ["Soleil Pur"],
    )

    result = engine.search(ProductRequest(name="tofu ferme"))

    assert result.status is SearchStatus.FOUND
    assert match_count(result) == 2
    assert result.matches[Store.ECOMAX][0].price != (
        result.matches[Store.RABAIS_PLUS][0].price
    )


# ============================================================
# 11. DETERMINISM
# ============================================================

def test_two_identical_searches_return_identical_results(search):
    request = ProductRequest(name="poulet", brand="Élevage du Nord")

    first = search.search(request)
    second = search.search(request)

    assert first == second
    assert first.model_dump_json() == second.model_dump_json()


def test_a_fresh_engine_returns_the_same_result(catalog):
    request = ProductRequest(name="yogourt grec nature")

    first = ProductSearch(catalog).search(request)
    second = ProductSearch(catalog).search(request)

    assert first.model_dump_json() == second.model_dump_json()


def test_result_order_within_a_store_follows_the_catalogue(search):
    result = search.search(ProductRequest(name="poulet"))

    catalogue_order = [
        product.name
        for product in search._catalog.catalog[Store.ECOMAX]
        if product.name in {
            matched.name for matched in result.matches[Store.ECOMAX]
        }
    ]

    assert [
        product.name for product in result.matches[Store.ECOMAX]
    ] == catalogue_order


# ============================================================
# 12. BRAND VOCABULARY LOADING
# ============================================================

def test_missing_brand_file_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        ProductSearch._load_brands(tmp_path / "absent.json")


def test_brand_file_must_contain_a_list(tmp_path):
    path = tmp_path / "brand.json"
    path.write_text('{"brands": []}', encoding="utf-8")

    with pytest.raises(ValueError):
        ProductSearch._load_brands(path)


@pytest.mark.parametrize("entry", ["", "   ", 42, None])
def test_invalid_brand_entry_is_an_error(tmp_path, entry):
    path = tmp_path / "brand.json"
    path.write_text(
        json.dumps(["Soleil Pur", entry]),
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        ProductSearch._load_brands(path)


def test_brands_are_deduplicated_trimmed_and_sorted(tmp_path):
    path = tmp_path / "brand.json"
    path.write_text(
        json.dumps(
            ["Nordik", " Soleil Pur ", "Nordik", "Budget+"],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    assert ProductSearch._load_brands(path) == [
        "Budget+",
        "Nordik",
        "Soleil Pur",
    ]


def test_real_catalogue_exposes_twenty_brands(search):
    assert len(search._brands) == 20
    assert "Élevage du Nord" in search._brands
