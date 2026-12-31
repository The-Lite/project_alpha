"""
Unit tests for the three retrieval variants
(`src/alpha/tools/retrieval/**`).

No test in this file makes a network call. R1 and R2 are pure functions
of the committed JSON catalogue; R3 is exercised with an injected fake
embedding client and a `tmp_path` cache, and its blocked path is proved
by making the credential genuinely unreachable rather than by hoping one
is absent.

What these tests are for
------------------------
* The Quebec vocabulary gap R2 closes stays closed (the synonym cases).
* **Hypernym directionality**: the invariant most likely to regress
  silently. `pâtes` may widen to `spaghetti`; `spaghetti` must never
  widen to `pâtes` or to its siblings. A bug here inflates recall on
  every category query while quietly destroying precision on every
  member query, and no aggregate metric would make it obvious.
* R2 and R3 enforce brand, size and store constraints *exactly* as the
  frozen baseline does. A retriever may widen what counts as a
  candidate; it may never weaken what the user explicitly asked for.
* R1 remains set-identical to `ProductSearch.search()`.
* No offer is ever deduplicated across stores.

Known precision leaks are pinned with a comment, not asserted as
desirable: R2 trades precision for recall on purpose and the semantic
filter is what cleans up after it.
"""

import json
import sys

from itertools import product as cartesian
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]

for entry in (str(ROOT), str(ROOT / "src")):
    if entry not in sys.path:
        sys.path.insert(0, entry)

from src.alpha.schemas.schema_request import ProductRequest  # noqa: E402
from src.alpha.schemas.schema_retrieval import (  # noqa: E402
    MatchSource,
    RetrievalResult,
    RetrieverName,
    offer_id_for,
)
from src.alpha.schemas.schema_search import SearchStatus  # noqa: E402
from src.alpha.schemas.schema_store import Store  # noqa: E402
from src.alpha.tools.catalog import ProductCatalog  # noqa: E402
from src.alpha.tools.retrieval import (  # noqa: E402
    EmbeddingIndex,
    EmbeddingUnavailableError,
    Lexicon,
    RetrievalConfig,
    build_retriever,
)
from src.alpha.tools.retrieval import embeddings as embeddings_module  # noqa: E402
from src.alpha.tools.retrieval.r3_hybrid import HybridRetriever  # noqa: E402
from src.alpha.tools.retrieval.text import (  # noqa: E402
    best_fuzzy_match,
    content_tokens,
    normalize,
    simplify_plural,
    tokenize,
)
from src.alpha.tools.search import ProductSearch  # noqa: E402

CATALOG_DIR = ROOT / "Project_Alpha_Products_V3"


# ============================================================
# FIXTURES AND TEST DOUBLES
# ============================================================

@pytest.fixture(scope="session")
def catalog() -> ProductCatalog:
    loaded = ProductCatalog(CATALOG_DIR)
    loaded.load()

    return loaded


@pytest.fixture(scope="session")
def baseline(catalog) -> ProductSearch:
    return ProductSearch(catalog)


@pytest.fixture(scope="session")
def r1(catalog):
    return build_retriever(RetrieverName.R1_DETERMINISTIC, catalog)


@pytest.fixture(scope="session")
def r2(catalog):
    return build_retriever(RetrieverName.R2_LEXICAL, catalog)


@pytest.fixture(scope="session")
def lexicon() -> Lexicon:
    return Lexicon.load()


class FakeEmbeddingClient:
    """
    A deterministic stand-in for `GatewayEmbeddingClient`.

    Vectors are a cheap character histogram, which makes similarity a
    pure function of the text: no network, no credential, no randomness,
    and the same catalogue always produces the same index. Every call is
    recorded so a test can prove the cache suppressed it.
    """

    DIMENSIONS = 16

    def __init__(self, model: str = "fake/deterministic-16") -> None:
        self.model = model
        self.calls: list[list[str]] = []

    def embed(self, texts: list[str]) -> np.ndarray:

        self.calls.append(list(texts))

        if not texts:
            return np.zeros((0, 0), dtype=np.float32)

        rows = []

        for text in texts:
            vector = np.zeros(self.DIMENSIONS, dtype=np.float32)

            for character in normalize(text):
                vector[ord(character) % self.DIMENSIONS] += 1.0

            rows.append(vector)

        return np.asarray(rows, dtype=np.float32)

    @property
    def embedded_texts(self) -> list[str]:
        return [text for call in self.calls for text in call]


@pytest.fixture
def fake_client() -> FakeEmbeddingClient:
    return FakeEmbeddingClient()


def build_r3(
    catalog: ProductCatalog,
    client: FakeEmbeddingClient,
    cache_dir: Path,
    **config_kwargs,
) -> HybridRetriever:
    """
    Construct R3 with an injected client and an isolated cache.

    `cache_dir` is always explicit: the production default is
    `runtime/cache/`, and a test must never write there.
    """

    config = RetrievalConfig(
        cache_dir=cache_dir,
        embedding_model=client.model,
        **config_kwargs,
    )

    return HybridRetriever(catalog=catalog, config=config, client=client)


def names_of(result: RetrievalResult) -> set[str]:
    return {offer.product.name for offer in result.offers}


def write_catalog(
    directory: Path,
    products: dict[Store, list[dict]],
    brands: list[str],
) -> ProductCatalog:
    """Write a miniature catalogue tree and load it."""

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

    return catalog


# ============================================================
# 1. QUEBEC VOCABULARY — THE GAP R2 CLOSES
# ============================================================

@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("gruau", "Flocons d'avoine à cuisson rapide"),
        ("gruau", "Flocons d'avoine à l'ancienne"),
        ("liqueur", "Boisson gazeuse cola"),
        ("liqueur", "Boisson gazeuse citron-lime"),
        ("patates", "Pommes de terre jaunes"),
        ("patates", "Pommes de terre grelots"),
        ("pastèque", "Melon d'eau sans pépins"),
        ("chips", "Croustilles nature"),
        ("beurre de cacahuète", "Beurre d'arachide crémeux"),
        ("yoghourt", "Yogourt grec nature"),
        ("blanc de poulet", "Poitrine de poulet désossée sans peau"),
        ("viande hachée", "Bœuf haché mi-maigre"),
        ("pâtes", "Spaghetti"),
        ("poisson", "Filets de tilapia"),
        ("légumes surgelés", "Petits pois surgelés"),
    ],
)
def test_quebec_vocabulary_now_resolves(r2, query, expected):
    result = r2.retrieve(ProductRequest(name=query))

    assert result.status is SearchStatus.FOUND
    assert expected in names_of(result)


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("gruau", "Flocons d'avoine à cuisson rapide"),
        ("liqueur", "Boisson gazeuse cola"),
        ("pâtes", "Spaghetti"),
    ],
)
def test_the_baseline_still_misses_what_r2_finds(
    baseline,
    r1,
    query,
    expected,
):
    # The comparison is only meaningful if R1 has not moved. If this
    # fails, the frozen baseline was edited and every published R1
    # number is stale.
    assert expected not in names_of(r1.retrieve(ProductRequest(name=query)))
    assert expected not in {
        item.name
        for items in baseline.search(
            ProductRequest(name=query)
        ).matches.values()
        for item in items
    }


def test_disabling_the_lexicon_restores_the_gap(catalog):
    # `use_lexicon=False` is the ablation arm of the experiment: it must
    # actually ablate.
    ablated = build_retriever(
        RetrieverName.R2_LEXICAL,
        catalog,
        RetrievalConfig(use_lexicon=False),
    )

    result = ablated.retrieve(ProductRequest(name="gruau"))

    assert "Flocons d'avoine à cuisson rapide" not in names_of(result)


# ============================================================
# 2. HYPERNYM DIRECTIONALITY
# ============================================================

def test_a_category_widens_to_its_members(r2):
    result = r2.retrieve(ProductRequest(name="pâtes"))

    assert {"Spaghetti", "Penne rigate", "Macaroni coupé"} <= names_of(
        result
    )


def test_a_member_never_widens_to_its_category(r2):
    # THE invariant. `spaghetti` is a member of `pâtes`; widening it
    # back would make every pasta shape a candidate for a shopper who
    # named one precisely.
    result = r2.retrieve(ProductRequest(name="spaghetti"))

    assert names_of(result) == {"Spaghetti"}


def test_a_member_never_reaches_its_siblings(r2):
    result = r2.retrieve(ProductRequest(name="penne"))

    assert "Spaghetti" not in names_of(result)
    assert "Macaroni coupé" not in names_of(result)


def test_a_species_query_stays_on_its_species(r2):
    # `saumon` is a member of the `poisson` category.
    result = r2.retrieve(ProductRequest(name="saumon"))

    assert names_of(result) == {
        "Filets de saumon de l'Atlantique",
        "Pavés de saumon de l'Atlantique",
    }


def test_the_fish_category_reaches_several_species(r2):
    result = r2.retrieve(ProductRequest(name="poisson"))
    retrieved = names_of(result)

    assert "Filets de tilapia" in retrieved
    assert "Filets de goberge surgelés" in retrieved
    assert "Filets de truite arc-en-ciel" in retrieved


def test_shellfish_are_not_fish(lexicon):
    # A deliberate taxonomy decision: `poisson` must not cover
    # `crevettes`, which live under `fruits de mer`.
    fish = next(
        entry
        for entry in lexicon.hypernyms
        if entry.category == content_tokens("poisson")
    )

    assert content_tokens("crevettes") not in fish.members


def test_the_lexicon_models_directionality_in_its_data(lexicon):
    categories = {entry.category for entry in lexicon.hypernyms}
    members = {
        member
        for entry in lexicon.hypernyms
        for member in entry.members
    }

    assert content_tokens("pates") in categories
    assert content_tokens("spaghetti") in members
    assert content_tokens("spaghetti") not in categories


def test_synonyms_are_bidirectional(r2):
    # Unlike hypernyms: either surface form reaches the other's product.
    assert "Melon d'eau sans pépins" in names_of(
        r2.retrieve(ProductRequest(name="pastèque"))
    )
    assert "Melon d'eau sans pépins" in names_of(
        r2.retrieve(ProductRequest(name="melon d'eau"))
    )


def test_expansion_order_is_exact_then_synonym_then_hypernym(r2):
    variants = r2.expand_query("pâtes")

    relations = [variant.relation for variant in variants]

    assert relations[0] == "exact"
    assert relations == sorted(
        relations,
        key=["exact", "synonym", "hypernym"].index,
    )


def test_a_faithful_match_outranks_a_widened_one(r2):
    # `pâtes` reaches its members by hypernym (0.8); an exact match
    # would score 1.0. Nothing widened may outscore something exact.
    result = r2.retrieve(ProductRequest(name="pâtes"))

    assert all(offer.score <= 0.8 + 1e-9 for offer in result.offers)
    assert all(
        MatchSource.HYPERNYM in offer.sources for offer in result.offers
    )


# ============================================================
# 3. FRENCH MORPHOLOGY
# ============================================================

@pytest.mark.parametrize(
    ("word", "stem"),
    [
        ("poitrines", "poitrine"),
        ("pommes", "pomme"),
        ("oeufs", "oeuf"),
        ("gateaux", "gateau"),
        ("gruaux", "gruau"),
        ("choux", "chou"),
        ("bijoux", "bijou"),
        ("bocaux", "bocal"),
        ("canaux", "canal"),
    ],
)
def test_extended_plural_forms_reduce_to_their_stem(word, stem):
    assert simplify_plural(word) == stem


@pytest.mark.parametrize(
    "word",
    ["jus", "pois", "noix", "riz", "mais", "ananas", "os", "prix"],
)
def test_plural_invariants_keep_their_stem(word):
    # The frozen baseline mangles "pois" into "poi" and "mais" into
    # "mai". R2's invariant list is the fix, and this is the list that
    # must not shrink.
    assert simplify_plural(word) == word


def test_stop_words_are_dropped_from_content_tokens():
    assert content_tokens("blanc de poulet") == frozenset(
        {"blanc", "poulet"}
    )
    assert content_tokens("jus d'orange sans pulpe") == frozenset(
        {"jus", "orange", "pulpe"}
    )


def test_tokenize_preserves_order_and_keeps_stop_words_by_default():
    assert tokenize("Petits pois surgelés") == [
        "petit",
        "pois",
        "surgele",
    ]
    assert tokenize("blanc de poulet") == ["blanc", "de", "poulet"]


def test_r2_matches_a_plural_x_product(catalog, tmp_path):
    engine = build_retriever(
        RetrieverName.R2_LEXICAL,
        write_catalog(
            tmp_path / "plurals",
            {
                Store.ECOMAX: [
                    {
                        "name": "Gâteaux au chocolat",
                        "brand": "Chef Maison",
                        "price": 5.99,
                        "unit": "6 unités",
                    }
                ]
            },
            ["Chef Maison"],
        ),
    )

    # The frozen baseline cannot do this: "gateau" never reduces
    # "gateaux". Tested against R1's limitation in test_search.py.
    result = engine.retrieve(ProductRequest(name="gâteau"))

    assert result.status is SearchStatus.FOUND


# ============================================================
# 4. NORMALIZATION AND UNICODE
# ============================================================

def test_normalization_matches_the_frozen_pipeline(baseline):
    for text in (
        "Élevage du Nord",
        "Œufs gros",
        "  PÂTES  ",
        "Bœuf haché mi-maigre",
    ):
        assert normalize(text) == baseline._normalize(text)


def test_the_typographic_apostrophe_is_handled():
    # Catalogues and users both write "melon d'eau" with U+2019. The
    # tokenizer splits on it because it is not in [a-z0-9].
    curly = "melon d\u2019eau"
    straight = "melon d'eau"

    assert content_tokens(curly) == content_tokens(straight)
    assert content_tokens(curly) == frozenset({"melon", "eau"})


def test_a_curly_apostrophe_query_still_retrieves(r2):
    result = r2.retrieve(ProductRequest(name="melon d\u2019eau"))

    assert "Melon d'eau sans pépins" in names_of(result)


@pytest.mark.parametrize(
    "query",
    ["boeuf haché", "bœuf haché", "BŒUF HACHÉ", "boeuf hache"],
)
def test_ligatures_and_accents_reach_the_same_product(r2, query):
    result = r2.retrieve(ProductRequest(name=query))

    assert "Bœuf haché mi-maigre" in names_of(result)


@pytest.mark.parametrize(
    "query",
    ["poitrine poulet", "poulet poitrine", "poitrine de poulet"],
)
def test_word_order_does_not_matter(r2, query):
    result = r2.retrieve(ProductRequest(name=query))

    assert "Poitrines de poulet avec os" in names_of(result)


# ============================================================
# 5. BOUNDED FUZZY MATCHING
# ============================================================

def test_fuzzy_never_fires_on_short_tokens():
    # At three characters or fewer a 0.8 ratio is noise.
    assert best_fuzzy_match("the", frozenset({"thé", "tee", "the"}), 0.5) == (
        None,
        0.0,
    )
    assert best_fuzzy_match("jus", frozenset({"jus"}), 0.5) == (None, 0.0)


def test_fuzzy_respects_the_cutoff():
    candidates = frozenset({"poulet"})

    matched, score = best_fuzzy_match("poullet", candidates, 0.82)

    assert matched == "poulet"
    assert score >= 0.82

    assert best_fuzzy_match("tomate", candidates, 0.82) == (None, 0.0)


def test_fuzzy_match_is_deterministic():
    candidates = frozenset({"poulet", "poulette", "poulain"})

    assert best_fuzzy_match("poullet", candidates, 0.82) == (
        best_fuzzy_match("poullet", candidates, 0.82)
    )


@pytest.mark.parametrize(
    ("typo", "expected"),
    [
        ("crosutilles", "Croustilles nature"),
        ("brocolli", "Brocoli"),
        ("yoghourtt", "Yogourt grec nature"),
    ],
)
def test_a_single_token_typo_is_recovered(r2, typo, expected):
    result = r2.retrieve(ProductRequest(name=typo))

    assert result.status is SearchStatus.FOUND
    assert expected in names_of(result)


def test_a_fuzzy_candidate_is_labelled_as_fuzzy(r2):
    result = r2.retrieve(ProductRequest(name="crosutilles"))

    assert all(
        MatchSource.FUZZY in offer.sources for offer in result.offers
    )


def test_fuzzy_scores_below_a_clean_match(r2):
    typo = r2.retrieve(ProductRequest(name="crosutilles"))
    clean = r2.retrieve(ProductRequest(name="croustilles"))

    assert max(offer.score for offer in typo.offers) < max(
        offer.score for offer in clean.offers
    )


@pytest.mark.parametrize(
    "typo",
    ["crosutilles", "brocolli", "yoghourtt"],
)
def test_disabling_fuzzy_removes_typo_tolerance(catalog, typo):
    exact_only = build_retriever(
        RetrieverName.R2_LEXICAL,
        catalog,
        RetrievalConfig(enable_fuzzy=False),
    )

    result = exact_only.retrieve(ProductRequest(name=typo))

    assert result.status is SearchStatus.PRODUCT_NOT_FOUND


def test_only_one_token_may_be_approximated(catalog):
    # Two typos in one query is a different query, not a typo. The
    # budget is a config knob so the experiment can log it.
    assert RetrievalConfig().max_fuzzy_tokens == 1

    two_typos = build_retriever(
        RetrieverName.R2_LEXICAL,
        catalog,
        RetrievalConfig(max_fuzzy_tokens=1, min_token_coverage=1.0),
    )

    result = two_typos.retrieve(
        ProductRequest(name="crosutilles natrue")
    )

    assert "Croustilles nature" not in names_of(result)


# ---- The accepted precision leaks, pinned -------------------
#
# R2's mandate is recall; the semantic filter is what rejects a
# candidate that does not mean what the user asked for. The three cases
# below are the price of that trade-off and they are ASSERTED AS CURRENT
# BEHAVIOUR, not endorsed. If a future cutoff or coverage change makes
# one of them disappear, this test fails and the change is visible as a
# deliberate decision instead of an accident.

def test_fuzzy_confuses_poisson_and_boisson(r2):
    # "poisson"/"boisson" is a one-letter French minimal pair, well
    # above `fuzzy_token_cutoff = 0.82`. Accepted leak.
    retrieved = names_of(r2.retrieve(ProductRequest(name="poisson")))

    assert "Boisson gazeuse cola" in retrieved
    assert "Boisson gazeuse citron-lime" in retrieved


def test_liqueur_drags_in_a_fish_product(r2):
    # Chained: `liqueur` -> synonym `boisson gazeuse` -> fuzzy
    # `boisson` ~ `poisson`. Accepted leak; the semantic filter rejects
    # breaded fish fingers for a soft-drink request.
    retrieved = names_of(r2.retrieve(ProductRequest(name="liqueur")))

    assert "Bâtonnets de poisson panés" in retrieved


def test_partial_coverage_lets_eau_de_source_answer_pasteque(r2):
    # `pastèque` -> synonym `melon d'eau` -> tokens {melon, eau}. "Eau
    # de source" shares one of two tokens, which clears
    # `min_token_coverage = 0.5`. Accepted leak, not a fuzzy one.
    retrieved = names_of(r2.retrieve(ProductRequest(name="pastèque")))

    assert "Eau de source" in retrieved
    assert "Melon d'eau sans pépins" in retrieved


def test_a_leaked_candidate_ranks_below_the_real_answer(r2):
    # The leak is tolerable partly because ranking keeps it out of the
    # way: the real product outscores the collision.
    result = r2.retrieve(ProductRequest(name="pastèque"))

    scores = {
        offer.product.name: offer.score for offer in result.offers
    }

    assert scores["Melon d'eau sans pépins"] > scores["Eau de source"]


# ============================================================
# 6. CONSTRAINTS ARE ENFORCED AS THE BASELINE ENFORCES THEM
# ============================================================

@pytest.fixture(params=[RetrieverName.R2_LEXICAL])
def constrained(request, catalog):
    return build_retriever(request.param, catalog)


@pytest.fixture
def two_store_catalog(tmp_path) -> ProductCatalog:
    """
    Two stores, two products with no token in common.

    Needed wherever a test must isolate the store rule from R2's
    partial-coverage widening.
    """

    return write_catalog(
        tmp_path / "two-stores",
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
                    "name": "Carottes",
                    "brand": "Potager Laurentin",
                    "price": 2.39,
                    "unit": "2 lb",
                }
            ],
        },
        ["Soleil Pur", "Potager Laurentin"],
    )


@pytest.fixture
def two_store_retriever(two_store_catalog):
    return build_retriever(RetrieverName.R2_LEXICAL, two_store_catalog)


def test_unknown_brand_reports_brand_not_found(constrained):
    result = constrained.retrieve(
        ProductRequest(name="gruau", brand="Zorglub")
    )

    assert result.status is SearchStatus.BRAND_NOT_FOUND
    assert result.offers == []


def test_partial_brand_requires_confirmation(constrained):
    result = constrained.retrieve(
        ProductRequest(name="chips", brand="Choix")
    )

    assert result.status is SearchStatus.BRAND_CONFIRMATION_REQUIRED
    assert result.suggested_brands == ["Choix Futé"]
    assert result.offers == []


def test_brand_constraint_filters_widened_candidates(constrained):
    result = constrained.retrieve(
        ProductRequest(name="patates", brand="Potager Laurentin")
    )

    assert result.status is SearchStatus.FOUND
    assert all(
        offer.product.brand == "Potager Laurentin"
        for offer in result.offers
    )


def test_an_impossible_brand_and_name_pair_is_a_mismatch(constrained):
    result = constrained.retrieve(
        ProductRequest(name="chips", brand="Nordik")
    )

    assert result.status is SearchStatus.CONSTRAINT_MISMATCH


def test_size_constraint_is_enforced_after_widening(constrained):
    result = constrained.retrieve(
        ProductRequest(name="gruau", size="1 kg")
    )

    assert result.status is SearchStatus.FOUND
    assert all(offer.product.unit == "1 kg" for offer in result.offers)


def test_an_unavailable_size_is_a_mismatch(constrained):
    result = constrained.retrieve(
        ProductRequest(name="chips", size="999 g")
    )

    assert result.status is SearchStatus.CONSTRAINT_MISMATCH


def test_allowed_stores_restricts_widened_candidates(constrained):
    allowed = [Store.ECOMAX, Store.RABAIS_PLUS]

    result = constrained.retrieve(
        ProductRequest(name="patates"),
        allowed_stores=allowed,
    )

    assert result.status is SearchStatus.FOUND
    assert {offer.store for offer in result.offers} <= set(allowed)


def test_absent_from_the_allowed_store_is_a_mismatch(
    two_store_retriever,
):
    # A purpose-built catalogue is required here: on the real
    # catalogue R2's partial coverage finds a *sibling* in the other
    # store ("Filets de tilapia" restricted to Rabais_Plus still
    # reaches "Filets de saumon"), which is R2 widening recall by
    # design, not a constraint failure. The two products below share no
    # token, so only the store rule can decide.
    result = two_store_retriever.retrieve(
        ProductRequest(name="tofu ferme"),
        allowed_stores=[Store.RABAIS_PLUS],
    )

    assert result.status is SearchStatus.CONSTRAINT_MISMATCH
    assert result.status is not SearchStatus.PRODUCT_NOT_FOUND
    assert "allowed stores" in (result.reason or "")


def test_store_restriction_precedes_brand_resolution(
    two_store_retriever,
):
    result = two_store_retriever.retrieve(
        ProductRequest(name="tofu ferme", brand="Zorglub"),
        allowed_stores=[Store.RABAIS_PLUS],
    )

    assert result.status is SearchStatus.CONSTRAINT_MISMATCH


def test_store_restriction_precedes_brand_confirmation(
    two_store_retriever,
):
    result = two_store_retriever.retrieve(
        ProductRequest(name="tofu ferme", brand="Soleil"),
        allowed_stores=[Store.RABAIS_PLUS],
    )

    assert result.status is SearchStatus.CONSTRAINT_MISMATCH
    assert result.suggested_brands == []


def test_brand_resolution_precedes_size_filtering(constrained):
    result = constrained.retrieve(
        ProductRequest(name="chips", brand="Zorglub", size="999 g")
    )

    assert result.status is SearchStatus.BRAND_NOT_FOUND


def test_an_unmatchable_name_is_product_not_found(constrained):
    result = constrained.retrieve(
        ProductRequest(name="zzz-inexistant")
    )

    assert result.status is SearchStatus.PRODUCT_NOT_FOUND
    assert result.offers == []
    assert result.reason is not None


def test_name_resolution_precedes_every_other_check(constrained):
    result = constrained.retrieve(
        ProductRequest(name="zzz-inexistant", brand="Zorglub"),
        allowed_stores=[Store.ECOMAX],
    )

    assert result.status is SearchStatus.PRODUCT_NOT_FOUND


def test_r3_enforces_the_same_constraints(catalog, fake_client, tmp_path):
    # The embedding channel is silenced (nothing can reach a similarity
    # above 1.0) so that what is observed here is the constraint
    # pipeline and not the stub's neighbours.
    r3 = build_r3(
        catalog,
        fake_client,
        tmp_path,
        embedding_min_similarity=1.01,
    )

    assert r3.retrieve(
        ProductRequest(name="chips", brand="Zorglub")
    ).status is SearchStatus.BRAND_NOT_FOUND

    assert r3.retrieve(
        ProductRequest(name="chips", brand="Choix")
    ).status is SearchStatus.BRAND_CONFIRMATION_REQUIRED

    assert r3.retrieve(
        ProductRequest(name="chips", size="999 g")
    ).status is SearchStatus.CONSTRAINT_MISMATCH

    assert r3.retrieve(
        ProductRequest(name="zzz-inexistant")
    ).status is SearchStatus.PRODUCT_NOT_FOUND


def test_r3_respects_a_store_restriction(
    two_store_catalog,
    fake_client,
    tmp_path,
):
    r3 = build_r3(
        two_store_catalog,
        fake_client,
        tmp_path / "cache",
        embedding_min_similarity=1.01,
    )

    result = r3.retrieve(
        ProductRequest(name="tofu ferme"),
        allowed_stores=[Store.RABAIS_PLUS],
    )

    assert result.status is SearchStatus.CONSTRAINT_MISMATCH


def test_an_active_embedding_channel_can_mask_product_not_found(
    catalog,
    fake_client,
    tmp_path,
):
    # OBSERVATION, pinned not endorsed: the embedding channel returns
    # nearest neighbours for *any* text, so a nonsense query comes back
    # FOUND with embedding-only candidates whenever the similarity floor
    # admits them. R3 therefore reports PRODUCT_NOT_FOUND far less often
    # than R1 and R2 do, and `embedding_min_similarity` is the only
    # thing standing between a typo and a full candidate list. Reported
    # to the lead engineer as a precision consideration for R3.
    r3 = build_r3(
        catalog,
        fake_client,
        tmp_path,
        embedding_min_similarity=0.0,
        embedding_top_k=5,
    )

    result = r3.retrieve(ProductRequest(name="zzz-inexistant"))

    assert result.status is SearchStatus.FOUND
    assert all(
        offer.sources == [MatchSource.EMBEDDING]
        for offer in result.offers
    )

    silenced = build_r3(
        catalog,
        FakeEmbeddingClient(model=fake_client.model),
        tmp_path,
        embedding_min_similarity=1.01,
    )

    assert silenced.retrieve(
        ProductRequest(name="zzz-inexistant")
    ).status is SearchStatus.PRODUCT_NOT_FOUND


# ============================================================
# 7. R1 EQUIVALENCE WITH THE FROZEN BASELINE
# ============================================================

EQUIVALENCE_QUERIES = [
    "poulet",
    "yogourt grec nature",
    "lait 2 %",
    "croustilles nature",
    "oeufs gros",
    "zzz-inexistant",
]

EQUIVALENCE_BRANDS = [None, "Choix Futé", "Choix", "Zorglub"]

EQUIVALENCE_SIZES = [None, "500 g", "999 g"]

EQUIVALENCE_STORES = [
    None,
    [],
    [Store.ECOMAX],
    [Store.ECOMAX, Store.RABAIS_PLUS],
]


@pytest.mark.parametrize(
    ("query", "brand", "size", "stores"),
    list(
        cartesian(
            EQUIVALENCE_QUERIES,
            EQUIVALENCE_BRANDS,
            EQUIVALENCE_SIZES,
            EQUIVALENCE_STORES,
        )
    ),
)
def test_r1_is_set_identical_to_the_frozen_search(
    r1,
    baseline,
    query,
    brand,
    size,
    stores,
):
    # 288 combinations. R1 is the reproducibility anchor: if its
    # candidate set ever diverges from `ProductSearch.search()`, every
    # historical R1 number becomes unreadable.
    request = ProductRequest(name=query, brand=brand, size=size)

    retrieved = r1.retrieve(request, stores)
    searched = baseline.search(request, stores)

    assert retrieved.status is searched.status
    assert list(retrieved.suggested_brands) == list(
        searched.suggested_brands
    )
    assert retrieved.reason == searched.reason

    assert {offer.offer_id for offer in retrieved.offers} == {
        offer_id_for(store, item)
        for store, items in searched.matches.items()
        for item in items
    }


def test_r1_reports_only_exact_token_matches(r1):
    result = r1.retrieve(ProductRequest(name="poulet"))

    assert all(
        offer.sources == [MatchSource.EXACT_TOKEN]
        for offer in result.offers
    )
    assert all(offer.score == 1.0 for offer in result.offers)


def test_r1_ranking_is_deterministic_even_though_order_differs(
    r1,
    baseline,
):
    # R1 normalises order (score, store, name, offer_id); the frozen
    # baseline returned catalogue order. The sets match (above); here we
    # only require that R1's own order never moves between calls.
    request = ProductRequest(name="poulet")

    first = r1.retrieve(request).offer_ids
    second = r1.retrieve(request).offer_ids

    assert first == second
    assert len(first) == sum(
        len(items)
        for items in baseline.search(request).matches.values()
    )


def test_r1_ignores_the_candidate_budget(catalog):
    # Deliberate: a baseline whose recall depends on configuration is
    # not a baseline.
    limited = build_retriever(
        RetrieverName.R1_DETERMINISTIC,
        catalog,
        RetrievalConfig(max_candidates=2),
    )

    result = limited.retrieve(ProductRequest(name="poulet"))

    assert len(result.offers) > 2
    assert result.truncated is False


# ============================================================
# 8. OFFERS ARE NEVER MERGED ACROSS STORES
# ============================================================

def test_one_name_in_five_stores_yields_five_offers(r2):
    # The CP-SAT optimizer chooses *where* to buy, so it needs one
    # candidate per (store, product) with that store's own price.
    # Collapsing them would make the cheapest basket unrepresentable.
    result = r2.retrieve(ProductRequest(name="yogourt grec nature"))

    offers = [
        offer
        for offer in result.offers
        if offer.product.name == "Yogourt grec nature"
    ]

    assert len(offers) == 5
    assert len({offer.store for offer in offers}) == 5
    assert len({offer.offer_id for offer in offers}) == 5
    assert len({offer.product.price for offer in offers}) > 1


def test_the_same_name_twice_in_one_store_stays_two_offers(r2):
    # EcoMax sells "Œufs gros" in a 12- and an 18-unit package.
    result = r2.retrieve(ProductRequest(name="oeufs gros"))

    ecomax = [
        offer
        for offer in result.offers
        if offer.store is Store.ECOMAX
        and offer.product.name == "Œufs gros"
    ]

    assert sorted(offer.product.unit for offer in ecomax) == [
        "12 unités",
        "18 unités",
    ]
    assert len({offer.offer_id for offer in ecomax}) == 2


def test_two_milk_formats_in_one_store_stay_two_offers(r2):
    result = r2.retrieve(ProductRequest(name="lait 2 %"))

    ecomax = [
        offer
        for offer in result.offers
        if offer.store is Store.ECOMAX
        and offer.product.name == "Lait 2 %"
    ]

    assert len(ecomax) == 2
    assert len({offer.product.unit for offer in ecomax}) == 2


def test_a_widened_candidate_is_also_kept_per_store(r2):
    # `pâtes` reaches Spaghetti, which FamiliPrix and Rabais_Plus both
    # sell. Widening must not collapse them either.
    result = r2.retrieve(ProductRequest(name="pâtes"))

    spaghetti = [
        offer
        for offer in result.offers
        if offer.product.name == "Spaghetti"
    ]

    # Five stores carry a "Spaghetti", two of them in two formats, so
    # the count exceeds the number of stores. Every one of them is its
    # own offer with its own price.
    assert len({offer.store for offer in spaghetti}) == 5
    assert len(spaghetti) >= 5
    assert len({offer.offer_id for offer in spaghetti}) == len(spaghetti)


def test_every_offer_id_in_a_result_is_unique(r2):
    for query in ("poulet", "pâtes", "poisson", "patates", "legumes"):
        result = r2.retrieve(ProductRequest(name=query))
        identifiers = result.offer_ids

        assert len(identifiers) == len(set(identifiers)), query


# ============================================================
# 9. RANKING, SCORES, TRUNCATION, IDENTITY
# ============================================================

@pytest.mark.parametrize(
    "query",
    ["poulet", "pâtes", "liqueur", "patates", "poisson"],
)
def test_ranking_is_deterministic_across_calls(r2, query):
    request = ProductRequest(name=query)

    assert r2.retrieve(request).offer_ids == r2.retrieve(request).offer_ids


@pytest.mark.parametrize(
    "query",
    ["poulet", "pâtes", "liqueur", "patates", "poisson", "gruau"],
)
def test_scores_are_descending_and_bounded(r2, query):
    result = r2.retrieve(ProductRequest(name=query))

    scores = [offer.score for offer in result.offers]

    assert scores == sorted(scores, reverse=True)
    assert all(0.0 <= score <= 1.0 for score in scores)


def test_a_fresh_retriever_ranks_identically(catalog):
    request = ProductRequest(name="poisson")

    first = build_retriever(RetrieverName.R2_LEXICAL, catalog)
    second = build_retriever(RetrieverName.R2_LEXICAL, catalog)

    assert first.retrieve(request).offer_ids == (
        second.retrieve(request).offer_ids
    )


def test_the_candidate_budget_truncates_and_says_so(catalog):
    limited = build_retriever(
        RetrieverName.R2_LEXICAL,
        catalog,
        RetrievalConfig(max_candidates=3),
    )

    result = limited.retrieve(ProductRequest(name="poulet"))

    assert len(result.offers) == 3
    assert result.truncated is True


def test_truncation_keeps_the_best_candidates(catalog):
    full = build_retriever(RetrieverName.R2_LEXICAL, catalog)
    limited = build_retriever(
        RetrieverName.R2_LEXICAL,
        catalog,
        RetrievalConfig(max_candidates=4),
    )

    request = ProductRequest(name="poisson")

    assert limited.retrieve(request).offer_ids == (
        full.retrieve(request).offer_ids[:4]
    )


def test_no_budget_means_no_truncation(catalog):
    unlimited = build_retriever(
        RetrieverName.R2_LEXICAL,
        catalog,
        RetrievalConfig(max_candidates=None),
    )

    result = unlimited.retrieve(ProductRequest(name="poulet"))

    assert result.truncated is False


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("R1_deterministic", RetrieverName.R1_DETERMINISTIC),
        ("R2_lexical", RetrieverName.R2_LEXICAL),
        (RetrieverName.R2_LEXICAL, RetrieverName.R2_LEXICAL),
    ],
)
def test_the_result_reports_which_retriever_produced_it(
    catalog,
    name,
    expected,
):
    retriever = build_retriever(name, catalog)

    assert retriever.retrieve(
        ProductRequest(name="poulet")
    ).retriever is expected


def test_an_unknown_retriever_name_is_rejected(catalog):
    with pytest.raises(ValueError, match="Unknown retriever"):
        build_retriever("R4_magic", catalog)


def test_latency_is_measured_and_non_negative(r2):
    result = r2.retrieve(ProductRequest(name="poulet"))

    assert result.latency_s is not None
    assert result.latency_s >= 0.0


def test_the_config_is_fully_loggable(catalog):
    params = RetrievalConfig().as_params()

    assert params["lexicon_path"] == "none"
    assert params["cache_dir"] == "none"
    assert all(
        isinstance(value, (str, int, float, bool))
        for value in params.values()
    )
    assert "max_candidates" in params
    assert "fuzzy_token_cutoff" in params
    assert "embedding_model" in params


def test_notes_are_expanded_into_params():
    params = RetrievalConfig(notes={"arm": "ablation"}).as_params()

    assert params["note.arm"] == "ablation"


# ============================================================
# 10. R3 — MOCKED EMBEDDINGS ONLY
# ============================================================

def test_r3_builds_its_index_once_and_caches_it(
    catalog,
    fake_client,
    tmp_path,
):
    cold = build_r3(catalog, fake_client, tmp_path)

    assert cold.index.from_cache is False
    assert len(cold.index) > 0
    assert cold.index.dimensions == FakeEmbeddingClient.DIMENSIONS
    assert len(fake_client.calls) == 1

    warm_client = FakeEmbeddingClient(model=fake_client.model)
    warm = build_r3(catalog, warm_client, tmp_path)

    assert warm.index.from_cache is True
    assert warm_client.calls == []
    assert warm.index.names == cold.index.names


def test_the_cache_key_changes_with_the_catalogue(
    catalog,
    fake_client,
    tmp_path,
):
    other = write_catalog(
        tmp_path / "small",
        {
            Store.ECOMAX: [
                {
                    "name": "Tofu ferme",
                    "brand": "Soleil Pur",
                    "price": 3.49,
                    "unit": "454 g",
                }
            ]
        },
        ["Soleil Pur"],
    )

    first = build_r3(catalog, fake_client, tmp_path / "cache")
    second = build_r3(
        other,
        FakeEmbeddingClient(model=fake_client.model),
        tmp_path / "cache",
    )

    assert first.index.cache_key != second.index.cache_key
    assert second.index.from_cache is False


def test_the_cache_key_changes_with_the_model(catalog, tmp_path):
    first = build_r3(
        catalog,
        FakeEmbeddingClient(model="fake/model-a"),
        tmp_path,
    )
    second = build_r3(
        catalog,
        FakeEmbeddingClient(model="fake/model-b"),
        tmp_path,
    )

    assert first.index.cache_key != second.index.cache_key


def test_the_cache_key_ignores_name_order():
    names = ["Carottes", "Bananes", "Œufs gros"]

    assert EmbeddingIndex.cache_key_for(names, "m") == (
        EmbeddingIndex.cache_key_for(list(reversed(names)), "m")
    )


def test_r3_embeds_distinct_names_not_offers(
    catalog,
    fake_client,
    tmp_path,
):
    # 250 offers collapse to the distinct product names; the index is a
    # cache-size optimisation and must not become a deduplication.
    build_r3(catalog, fake_client, tmp_path)

    embedded = fake_client.embedded_texts

    assert len(embedded) == len(set(embedded))
    assert len(embedded) < catalog.count_products()


def test_r3_unions_the_two_channels(catalog, fake_client, tmp_path):
    r3 = build_r3(
        catalog,
        fake_client,
        tmp_path,
        embedding_min_similarity=0.0,
        embedding_top_k=5,
    )

    lexical = r3.lexical.retrieve(ProductRequest(name="gruau"))
    hybrid = r3.retrieve(ProductRequest(name="gruau"))

    assert set(lexical.offer_ids) <= set(hybrid.offer_ids)
    assert hybrid.retriever is RetrieverName.R3_HYBRID


def test_an_embedding_only_candidate_is_labelled_as_such(
    catalog,
    fake_client,
    tmp_path,
):
    r3 = build_r3(
        catalog,
        fake_client,
        tmp_path,
        embedding_min_similarity=0.0,
        embedding_top_k=10,
    )

    result = r3.retrieve(ProductRequest(name="gruau"))
    lexical_ids = set(r3.lexical.retrieve(ProductRequest(name="gruau")).offer_ids)

    embedding_only = [
        offer
        for offer in result.offers
        if offer.offer_id not in lexical_ids
    ]

    assert embedding_only, "The stub index should add candidates."
    assert all(
        offer.sources == [MatchSource.EMBEDDING]
        for offer in embedding_only
    )


def test_embeddings_never_relax_a_hard_constraint(
    catalog,
    fake_client,
    tmp_path,
):
    r3 = build_r3(
        catalog,
        fake_client,
        tmp_path,
        embedding_min_similarity=0.0,
        embedding_top_k=50,
    )

    result = r3.retrieve(
        ProductRequest(name="gruau", brand="Belle Récolte"),
        allowed_stores=[Store.ECOMAX],
    )

    assert result.status is SearchStatus.FOUND
    assert all(
        offer.store is Store.ECOMAX
        and offer.product.brand == "Belle Récolte"
        for offer in result.offers
    )


def test_r3_scores_stay_within_bounds(catalog, fake_client, tmp_path):
    r3 = build_r3(
        catalog,
        fake_client,
        tmp_path,
        embedding_min_similarity=0.0,
        embedding_top_k=10,
    )

    result = r3.retrieve(ProductRequest(name="poulet"))

    assert all(0.0 <= offer.score <= 1.0 for offer in result.offers)


def test_r3_is_deterministic(catalog, fake_client, tmp_path):
    r3 = build_r3(
        catalog,
        fake_client,
        tmp_path,
        embedding_min_similarity=0.0,
        embedding_top_k=10,
    )

    request = ProductRequest(name="poisson")

    assert r3.retrieve(request).offer_ids == r3.retrieve(request).offer_ids


def test_index_params_are_loggable(catalog, fake_client, tmp_path):
    r3 = build_r3(catalog, fake_client, tmp_path)

    params = r3.index_params()

    assert params["embedding_model"] == fake_client.model
    assert params["embedding_index_size"] == len(r3.index)
    assert params["embedding_cache_hit"] is False


# ---- Failure paths -----------------------------------------

def test_r3_is_blocked_without_a_credential(
    catalog,
    monkeypatch,
    tmp_path,
):
    # The credential must be genuinely unreachable, not merely absent
    # from the environment: `_load_api_key` falls back to loading the
    # repository's `.env`, so the repo root is repointed at an empty
    # directory. Without this the test would reach the real gateway.
    monkeypatch.setattr(embeddings_module, "_repo_root", lambda: tmp_path)
    monkeypatch.delenv("AI_GATEWAY_API_KEY", raising=False)

    with pytest.raises(EmbeddingUnavailableError, match="AI_GATEWAY_API_KEY"):
        build_retriever(
            RetrieverName.R3_HYBRID,
            catalog,
            RetrievalConfig(cache_dir=tmp_path / "cache"),
        )


def test_a_blocked_backend_fails_at_construction_not_at_query(
    catalog,
    tmp_path,
):
    class DeadClient(FakeEmbeddingClient):
        def embed(self, texts):
            raise EmbeddingUnavailableError("endpoint unreachable")

    with pytest.raises(EmbeddingUnavailableError):
        build_r3(catalog, DeadClient(), tmp_path)


def test_a_query_embedding_failure_is_raised_not_absorbed(
    catalog,
    fake_client,
    tmp_path,
):
    # R3 must never answer with lexical-only results labelled hybrid.
    r3 = build_r3(catalog, fake_client, tmp_path)

    def fail(texts):
        raise EmbeddingUnavailableError("gateway down")

    r3._client.embed = fail

    with pytest.raises(EmbeddingUnavailableError):
        r3.retrieve(ProductRequest(name="gruau"))


def test_an_empty_catalogue_cannot_be_indexed(fake_client):
    with pytest.raises(EmbeddingUnavailableError):
        EmbeddingIndex.build([], client=fake_client, cache_dir=None)


def test_a_dimension_mismatch_is_reported(catalog, fake_client, tmp_path):
    r3 = build_r3(catalog, fake_client, tmp_path)

    with pytest.raises(EmbeddingUnavailableError, match="dimensions"):
        r3.index.search(
            np.ones(FakeEmbeddingClient.DIMENSIONS + 1, dtype=np.float32),
            top_k=5,
            min_similarity=0.0,
        )


def test_a_corrupt_cache_file_is_rebuilt(catalog, fake_client, tmp_path):
    build_r3(catalog, fake_client, tmp_path)

    cache_file = next(tmp_path.glob("embeddings-*.npz"))
    cache_file.write_bytes(b"not an npz file")

    rebuilt_client = FakeEmbeddingClient(model=fake_client.model)
    rebuilt = build_r3(catalog, rebuilt_client, tmp_path)

    assert rebuilt.index.from_cache is False
    assert len(rebuilt_client.calls) == 1


def test_the_similarity_floor_filters_neighbours(
    catalog,
    fake_client,
    tmp_path,
):
    r3 = build_r3(catalog, fake_client, tmp_path)

    query = fake_client.embed(["gruau"])[0]

    loose = r3.index.search(query, top_k=50, min_similarity=0.0)
    strict = r3.index.search(query, top_k=50, min_similarity=0.99)

    assert len(strict) <= len(loose)
    assert all(similarity >= 0.99 for _, similarity in strict)
