"""
Unit tests for the locked retrieval contract
(`src/alpha/schemas/schema_retrieval.py`).

The contract makes three promises that the rest of the milestone
leans on, and each one is tested here:

1. `offer_id` is a stable content hash — same catalogue, same id,
   in this process and in any other, today and next week. A
   retrieval artifact logged in MLflow must still join.
2. One offer is one (store, product) pair. Two stores selling the
   identical product are two offers with two ids, never one.
3. `RetrievalResult` cannot represent an incoherent answer: no
   duplicate ids, no empty FOUND, no offers on a failure status.

Nothing here touches a network, a model, MLflow or `runtime/`.
"""

import subprocess
import sys

from decimal import Decimal
from pathlib import Path

import pytest

from pydantic import ValidationError

ROOT = Path(__file__).resolve().parents[1]

for entry in (str(ROOT), str(ROOT / "src")):
    if entry not in sys.path:
        sys.path.insert(0, entry)

from src.alpha.schemas.schema_product import RawProduct  # noqa: E402
from src.alpha.schemas.schema_request import ProductRequest  # noqa: E402
from src.alpha.schemas.schema_retrieval import (  # noqa: E402
    MatchSource,
    canonical_price,
    RetrievalResult,
    RetrievedOffer,
    RetrieverName,
    offer_id_for,
)
from src.alpha.schemas.schema_search import (  # noqa: E402
    SearchResult,
    SearchStatus,
)
from src.alpha.schemas.schema_store import Store  # noqa: E402


# ============================================================
# FIXTURES AND HELPERS
# ============================================================

def make_product(
    name: str = "Yogourt grec nature",
    brand: str | None = "Nordik",
    unit: str | None = "750 g",
    price: str = "5.09",
) -> RawProduct:
    return RawProduct(
        name=name,
        brand=brand,
        unit=unit,
        price=Decimal(price),
    )


@pytest.fixture
def product() -> RawProduct:
    return make_product()


@pytest.fixture
def request_yogourt() -> ProductRequest:
    return ProductRequest(name="yogourt grec nature")


def make_offer(
    store: Store = Store.ECOMAX,
    score: float = 1.0,
    sources: list[MatchSource] | None = None,
    **product_kwargs,
) -> RetrievedOffer:
    return RetrievedOffer.build(
        store=store,
        product=make_product(**product_kwargs),
        score=score,
        sources=sources or [MatchSource.EXACT_TOKEN],
    )


def make_result(
    offers: list[RetrievedOffer],
    status: SearchStatus = SearchStatus.FOUND,
    **kwargs,
) -> RetrievalResult:
    return RetrievalResult(
        retriever=RetrieverName.R1_DETERMINISTIC,
        status=status,
        request=ProductRequest(name="yogourt grec nature"),
        offers=offers,
        **kwargs,
    )


# ============================================================
# 1. OFFER IDENTITY — STABILITY
# ============================================================

def test_offer_id_is_stable_across_calls(product):
    first = offer_id_for(Store.ECOMAX, product)
    second = offer_id_for(Store.ECOMAX, product)

    assert first == second


def test_offer_id_is_stable_across_equal_product_instances(product):
    twin = make_product()

    assert twin is not product
    assert offer_id_for(Store.ECOMAX, twin) == offer_id_for(
        Store.ECOMAX, product
    )


def test_offer_id_has_a_readable_store_prefix(product):
    identifier = offer_id_for(Store.MARCHE_RUISSEAU, product)
    prefix, _, digest = identifier.partition("#")

    assert prefix == Store.MARCHE_RUISSEAU.value
    assert len(digest) == 12
    assert all(character in "0123456789abcdef" for character in digest)


def test_offer_id_is_stable_across_processes(product):
    # Hash randomization (PYTHONHASHSEED) must not reach the
    # identifier: an artifact logged by last week's run has to join
    # today's. A subprocess is the only honest way to prove it.
    expected = offer_id_for(Store.ECOMAX, product)

    script = (
        "import sys\n"
        f"sys.path[:0] = [{str(ROOT)!r}, {str(ROOT / 'src')!r}]\n"
        "from decimal import Decimal\n"
        "from src.alpha.schemas.schema_product import RawProduct\n"
        "from src.alpha.schemas.schema_retrieval import offer_id_for\n"
        "from src.alpha.schemas.schema_store import Store\n"
        "product = RawProduct(\n"
        "    name='Yogourt grec nature',\n"
        "    brand='Nordik',\n"
        "    unit='750 g',\n"
        "    price=Decimal('5.09'),\n"
        ")\n"
        "print(offer_id_for(Store.ECOMAX, product))\n"
    )

    completed = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env={"PYTHONHASHSEED": "1", "SYSTEMROOT": "C:\\Windows"},
        cwd=str(ROOT),
    )

    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == expected


# ============================================================
# 2. OFFER IDENTITY — DISCRIMINATION
# ============================================================

def test_two_stores_selling_the_identical_product_get_two_ids(
    product,
):
    # The optimizer compares prices across stores; merging the two
    # offers into one id would erase the cheaper basket.
    ecomax = offer_id_for(Store.ECOMAX, product)
    rabais = offer_id_for(Store.RABAIS_PLUS, product)

    assert ecomax != rabais


@pytest.mark.parametrize(
    "changed",
    [
        {"name": "Yogourt grec vanille"},
        {"brand": "Soleil Pur"},
        {"brand": None},
        {"unit": "500 g"},
        {"unit": None},
        {"price": "5.19"},
    ],
    ids=["name", "brand", "brand_none", "unit", "unit_none", "price"],
)
def test_offer_id_changes_with_every_distinguishing_field(
    product,
    changed,
):
    assert offer_id_for(Store.ECOMAX, make_product(**changed)) != (
        offer_id_for(Store.ECOMAX, product)
    )


@pytest.mark.parametrize(
    ("left", "right"),
    [
        ("3.4", "3.40"),
        ("3.4", "3.400"),
        ("3.40", "3.400"),
        ("100", "100.00"),
        ("100", "100.0"),
        ("2", "2.00"),
        ("0.50", "0.5"),
    ],
)
def test_offer_id_ignores_the_written_price_scale(left, right):
    # Regression guard for the fragility reported in phase 1 and fixed
    # by `canonical_price()`: equal prices must hash identically
    # whatever decimal scale the catalogue file happened to use, or a
    # rewritten catalogue silently stops joining last week's artifacts.
    short = make_product(price=left)
    padded = make_product(price=right)

    assert short.price == padded.price
    assert offer_id_for(Store.ECOMAX, short) == offer_id_for(
        Store.ECOMAX, padded
    )


@pytest.mark.parametrize("price", ["100", "100.00", "1000", "2", "20.0"])
def test_an_integral_price_never_renders_in_exponent_notation(price):
    # `Decimal("100").normalize()` is `1E+2`. If that ever reached the
    # payload, every integral price would get a second identifier and
    # the ids would be unreadable in an artifact. The hash itself is
    # opaque, so the rendering is asserted directly.
    assert "E" not in canonical_price(Decimal(price)).upper()
    assert canonical_price(Decimal(price)) == str(int(Decimal(price)))


def test_a_price_difference_still_changes_the_identifier():
    # Scale-insensitivity must not become value-insensitivity.
    assert offer_id_for(Store.ECOMAX, make_product(price="3.40")) != (
        offer_id_for(Store.ECOMAX, make_product(price="3.41"))
    )


# ============================================================
# 3. RetrievedOffer.build
# ============================================================

def test_build_derives_the_identifier(product):
    offer = RetrievedOffer.build(
        store=Store.ECOMAX,
        product=product,
        score=1.0,
        sources=[MatchSource.EXACT_TOKEN],
    )

    assert offer.offer_id == offer_id_for(Store.ECOMAX, product)


def test_build_sorts_and_deduplicates_sources(product):
    offer = RetrievedOffer.build(
        store=Store.ECOMAX,
        product=product,
        score=0.5,
        sources=[
            MatchSource.SYNONYM,
            MatchSource.EMBEDDING,
            MatchSource.SYNONYM,
            MatchSource.EXACT_TOKEN,
        ],
    )

    assert offer.sources == [
        MatchSource.EMBEDDING,
        MatchSource.EXACT_TOKEN,
        MatchSource.SYNONYM,
    ]


def test_sources_cannot_be_empty(product):
    with pytest.raises(ValidationError):
        RetrievedOffer.build(
            store=Store.ECOMAX,
            product=product,
            score=1.0,
            sources=[],
        )


def test_a_negative_offer_score_is_rejected(product):
    with pytest.raises(ValidationError):
        RetrievedOffer.build(
            store=Store.ECOMAX,
            product=product,
            score=-0.01,
            sources=[MatchSource.EXACT_TOKEN],
        )


def test_an_unknown_offer_field_is_rejected(product):
    with pytest.raises(ValidationError):
        RetrievedOffer(
            offer_id=offer_id_for(Store.ECOMAX, product),
            store=Store.ECOMAX,
            product=product,
            score=1.0,
            sources=[MatchSource.EXACT_TOKEN],
            rank=1,
        )


# ============================================================
# 4. RetrievalResult INVARIANTS
# ============================================================

def test_duplicate_offer_ids_are_rejected():
    duplicate = make_offer()

    with pytest.raises(ValidationError, match="Duplicate offer IDs"):
        make_result([duplicate, duplicate.model_copy(deep=True)])


def test_found_without_offers_is_rejected():
    with pytest.raises(
        ValidationError,
        match="must carry at least one offer",
    ):
        make_result([], status=SearchStatus.FOUND)


@pytest.mark.parametrize(
    "status",
    [
        SearchStatus.PRODUCT_NOT_FOUND,
        SearchStatus.BRAND_NOT_FOUND,
        SearchStatus.BRAND_CONFIRMATION_REQUIRED,
        SearchStatus.CONSTRAINT_MISMATCH,
    ],
)
def test_a_failure_status_may_not_carry_offers(status):
    with pytest.raises(
        ValidationError,
        match="Only a FOUND result may carry offers",
    ):
        make_result([make_offer()], status=status)


@pytest.mark.parametrize(
    "status",
    [
        SearchStatus.PRODUCT_NOT_FOUND,
        SearchStatus.BRAND_NOT_FOUND,
        SearchStatus.BRAND_CONFIRMATION_REQUIRED,
        SearchStatus.CONSTRAINT_MISMATCH,
    ],
)
def test_a_failure_status_with_no_offers_is_valid(status):
    result = make_result([], status=status, reason="Nothing matched.")

    assert result.offers == []
    assert result.offer_ids == []


def test_a_negative_latency_is_rejected():
    with pytest.raises(ValidationError):
        make_result([make_offer()], latency_s=-0.1)


def test_defaults_are_conservative():
    result = make_result([make_offer()])

    assert result.truncated is False
    assert result.latency_s is None
    assert result.reason is None
    assert result.suggested_brands == []


# ============================================================
# 5. RANKING
# ============================================================

def test_offer_ids_preserve_the_given_order():
    offers = [
        make_offer(store=Store.RABAIS_PLUS, score=0.9, price="5.19"),
        make_offer(store=Store.ECOMAX, score=1.0),
        make_offer(
            store=Store.PANIER_CENTRAL,
            score=0.4,
            price="5.59",
        ),
    ]

    result = make_result(offers)

    assert result.offer_ids == [offer.offer_id for offer in offers]


def test_the_contract_does_not_reorder_offers_itself():
    # Ranking is the retriever's responsibility. The schema stores
    # the order it is given, so a retriever bug stays visible
    # instead of being silently corrected here.
    ascending = [
        make_offer(store=Store.ECOMAX, score=0.1),
        make_offer(store=Store.RABAIS_PLUS, score=0.9, price="5.19"),
    ]

    result = make_result(ascending)

    assert [offer.score for offer in result.offers] == [0.1, 0.9]


# ============================================================
# 6. VIEWS — matches_by_store
# ============================================================

def test_matches_by_store_groups_offers_per_store():
    offers = [
        make_offer(store=Store.ECOMAX),
        make_offer(store=Store.ECOMAX, unit="500 g", price="4.29"),
        make_offer(store=Store.RABAIS_PLUS, price="5.19"),
    ]

    grouped = make_result(offers).matches_by_store()

    assert set(grouped) == {Store.ECOMAX, Store.RABAIS_PLUS}
    assert len(grouped[Store.ECOMAX]) == 2
    assert len(grouped[Store.RABAIS_PLUS]) == 1


def test_matches_by_store_keeps_each_store_its_own_price():
    offers = [
        make_offer(store=Store.ECOMAX, price="5.09"),
        make_offer(store=Store.RABAIS_PLUS, price="5.19"),
    ]

    grouped = make_result(offers).matches_by_store()

    assert grouped[Store.ECOMAX][0].price == Decimal("5.09")
    assert grouped[Store.RABAIS_PLUS][0].price == Decimal("5.19")


def test_matches_by_store_preserves_within_store_order():
    first = make_offer(store=Store.ECOMAX, score=1.0)
    second = make_offer(store=Store.ECOMAX, score=0.5, price="4.29")

    grouped = make_result([first, second]).matches_by_store()

    assert [product.price for product in grouped[Store.ECOMAX]] == [
        first.product.price,
        second.product.price,
    ]


def test_matches_by_store_is_empty_without_offers():
    assert make_result(
        [], status=SearchStatus.PRODUCT_NOT_FOUND
    ).matches_by_store() == {}


# ============================================================
# 7. VIEWS — as_search_result
# ============================================================

def test_as_search_result_round_trips_a_found_result():
    offers = [
        make_offer(store=Store.ECOMAX),
        make_offer(store=Store.RABAIS_PLUS, price="5.19"),
    ]

    result = make_result(offers)
    projected = result.as_search_result()

    assert isinstance(projected, SearchResult)
    assert projected.status is result.status
    assert projected.request == result.request
    assert projected.matches == result.matches_by_store()
    assert projected.reason is None
    assert projected.suggested_brands == []


def test_as_search_result_carries_brand_confirmation_details():
    result = make_result(
        [],
        status=SearchStatus.BRAND_CONFIRMATION_REQUIRED,
        suggested_brands=["Chef Maison", "Maison Pop"],
        reason="The requested brand could not be identified exactly.",
    )

    projected = result.as_search_result()

    assert projected.status is SearchStatus.BRAND_CONFIRMATION_REQUIRED
    assert projected.suggested_brands == ["Chef Maison", "Maison Pop"]
    assert projected.reason == result.reason
    assert projected.matches == {}


def test_as_search_result_copies_the_suggested_brands_list():
    result = make_result(
        [],
        status=SearchStatus.BRAND_CONFIRMATION_REQUIRED,
        suggested_brands=["Chef Maison"],
    )

    projected = result.as_search_result()
    projected.suggested_brands.append("Maison Pop")

    assert result.suggested_brands == ["Chef Maison"]


def test_as_search_result_validates_as_a_search_result():
    projected = make_result([make_offer()]).as_search_result()

    assert SearchResult.model_validate(
        projected.model_dump()
    ) == projected


def test_as_search_result_keeps_two_stores_separate():
    offers = [
        make_offer(store=Store.ECOMAX, price="5.09"),
        make_offer(store=Store.RABAIS_PLUS, price="5.19"),
    ]

    projected = make_result(offers).as_search_result()

    assert len(projected.matches) == 2
    assert sum(
        len(products) for products in projected.matches.values()
    ) == 2


# ============================================================
# 8. ENUM SURFACE
# ============================================================

def test_retriever_names_are_the_three_compared_variants():
    assert [name.value for name in RetrieverName] == [
        "R1_deterministic",
        "R2_lexical",
        "R3_hybrid",
    ]


def test_match_sources_cover_every_retrieval_mechanism():
    assert {source.value for source in MatchSource} == {
        "exact_token",
        "synonym",
        "hypernym",
        "fuzzy",
        "embedding",
    }


def test_a_result_serializes_to_json_and_back():
    result = make_result([make_offer()], latency_s=0.0123)

    restored = RetrievalResult.model_validate_json(
        result.model_dump_json()
    )

    assert restored == result
