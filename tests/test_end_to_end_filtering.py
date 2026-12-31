"""
Retrieval and semantic filtering, wired together
(`src/alpha/tools/pipeline.py`).

The classifier is always a scripted double, so these tests exercise the
*wiring* — what reaches the model, what comes back, and what the caller
is told — without a network call or a credential. Live model behaviour
belongs to the experiment notebooks.

The two end-to-end properties that matter
-----------------------------------------
1. A product the shopper would accept survives the whole chain with its
   per-store prices intact, ready for CP-SAT.
2. A classification failure yields **no** offers and says so. It never
   looks like "nothing relevant exists", which downstream would become
   an empty basket presented as a correct answer.
"""

import sys

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

for entry in (str(ROOT), str(ROOT / "src")):
    if entry not in sys.path:
        sys.path.insert(0, entry)

from src.alpha.models.common import (  # noqa: E402
    CredentialsError,
    InvalidResponseError,
    ProviderError,
)
from src.alpha.schemas.schema_relevance import (  # noqa: E402
    RelevanceResult,
    RelevanceVerdict,
)
from src.alpha.schemas.schema_request import ProductRequest  # noqa: E402
from src.alpha.schemas.schema_retrieval import RetrieverName  # noqa: E402
from src.alpha.schemas.schema_search import SearchStatus  # noqa: E402
from src.alpha.schemas.schema_store import Store  # noqa: E402
from src.alpha.tools.catalog import ProductCatalog  # noqa: E402
from src.alpha.tools.pipeline import RetrievalPipeline  # noqa: E402
from src.alpha.tools.retrieval import build_retriever  # noqa: E402
from src.alpha.tools.retrieval.text import normalize  # noqa: E402
from src.alpha.tools.semantic_filter import (  # noqa: E402
    SemanticFilter,
    SemanticFilterService,
    SemanticOutcome,
)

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
def retriever(catalog):
    return build_retriever(RetrieverName.R2_LEXICAL, catalog)


class RecordingClassifier:
    """
    A classifier that records what it was asked and answers by rule.

    `decide` receives a candidate name and returns the verdict. Failures
    are injected by passing an exception instance instead.
    """

    def __init__(self, decide=None, failure: BaseException | None = None):
        self.decide = decide or (lambda name: True)
        self.failure = failure
        self.requests: list = []
        self.last_call = None

    def classify(self, request):

        self.requests.append(request)

        if self.failure is not None:
            raise self.failure

        return RelevanceResult(
            verdicts=[
                RelevanceVerdict(
                    candidate_id=candidate.candidate_id,
                    reason="Jugé selon la règle du test.",
                    is_relevant=bool(self.decide(candidate.name)),
                )
                for candidate in request.candidates
            ]
        )

    @property
    def candidate_names(self) -> list[str]:
        return [
            candidate.name
            for request in self.requests
            for candidate in request.candidates
        ]


def make_pipeline(retriever, classifier, **service_kwargs):
    return RetrievalPipeline(
        retriever=retriever,
        semantic=SemanticFilterService(
            classifier=classifier,
            semantic_filter=SemanticFilter(normalize=normalize),
            **service_kwargs,
        ),
    )


def names_of(offers) -> set[str]:
    return {offer.product.name for offer in offers}


# ============================================================
# 1. THE HAPPY PATH
# ============================================================

def test_a_quebec_query_survives_the_whole_chain(retriever):
    # "patates" reaches "Pommes de terre" only because R2 expands it,
    # and only the semantic filter can drop "Patates douces" and the
    # apple products R2's partial coverage drags in.
    keep = {"Pommes de terre jaunes", "Pommes de terre grelots"}

    classifier = RecordingClassifier(decide=lambda name: name in keep)
    pipeline = make_pipeline(retriever, classifier)

    result = pipeline.run(ProductRequest(name="patates"))

    assert result.status is SearchStatus.FOUND
    assert result.semantic_outcome is SemanticOutcome.SUCCESS
    assert result.succeeded is True
    assert names_of(result.offers) == keep
    assert names_of(result.rejected_offers) & {"Patates douces"}


def test_prices_survive_per_store(retriever):
    classifier = RecordingClassifier(
        decide=lambda name: name == "Yogourt grec nature"
    )
    pipeline = make_pipeline(retriever, classifier)

    result = pipeline.run(ProductRequest(name="yoghourt"))

    grouped = result.offers_by_store()

    assert len(grouped) == 5
    assert all(len(offers) == 1 for offers in grouped.values())

    prices = {
        store: offers[0].product.price
        for store, offers in grouped.items()
    }

    # The optimizer's whole purpose: five prices for one product.
    assert len(set(prices.values())) > 1


def test_the_model_sees_deduplicated_candidates(retriever):
    classifier = RecordingClassifier()
    pipeline = make_pipeline(retriever, classifier)

    result = pipeline.run(ProductRequest(name="yoghourt"))

    submitted = classifier.candidate_names

    # Five stores, one product name: the model is asked once.
    assert len(submitted) == len(set(submitted))
    assert len(submitted) < len(result.retrieved_offers)


def test_one_verdict_restores_every_store_offer(retriever):
    classifier = RecordingClassifier(
        decide=lambda name: name == "Yogourt grec nature"
    )
    pipeline = make_pipeline(retriever, classifier)

    result = pipeline.run(ProductRequest(name="yoghourt"))

    assert len(classifier.requests) == 1
    assert len(result.offers) == 5
    assert len({offer.store for offer in result.offers}) == 5


def test_the_query_sent_to_the_model_is_the_users_own_words(retriever):
    classifier = RecordingClassifier()
    pipeline = make_pipeline(retriever, classifier)

    pipeline.run(ProductRequest(name="liqueur"))

    # Not "boisson gazeuse": the filter must judge what the shopper
    # asked for, not what retrieval guessed.
    assert classifier.requests[0].query == "liqueur"


def test_retrieval_leaks_are_cleaned_up_by_the_filter(retriever):
    # R2 drags "Bâtonnets de poisson panés" into a soft-drink query.
    # The filter is what makes that acceptable.
    classifier = RecordingClassifier(
        decide=lambda name: name.startswith("Boisson gazeuse")
    )
    pipeline = make_pipeline(retriever, classifier)

    result = pipeline.run(ProductRequest(name="liqueur"))

    assert "Bâtonnets de poisson panés" in names_of(
        result.retrieved_offers
    )
    assert "Bâtonnets de poisson panés" not in names_of(result.offers)
    assert "Bâtonnets de poisson panés" in names_of(
        result.rejected_offers
    )


def test_accepted_and_rejected_partition_the_candidates(retriever):
    classifier = RecordingClassifier(
        decide=lambda name: "Pommes de terre" in name
    )
    pipeline = make_pipeline(retriever, classifier)

    result = pipeline.run(ProductRequest(name="patates"))

    accepted = {offer.offer_id for offer in result.offers}
    rejected = {offer.offer_id for offer in result.rejected_offers}
    retrieved = {offer.offer_id for offer in result.retrieved_offers}

    assert accepted | rejected == retrieved
    assert accepted & rejected == set()


def test_rejecting_everything_is_an_answer_not_a_failure(retriever):
    classifier = RecordingClassifier(decide=lambda name: False)
    pipeline = make_pipeline(retriever, classifier)

    result = pipeline.run(ProductRequest(name="patates"))

    assert result.semantic_outcome is SemanticOutcome.SUCCESS
    assert result.offers == []
    assert result.semantic_failed is False
    assert result.fallback_offers == []
    assert result.rejected_offers


# ============================================================
# 2. FAILURE IS NEVER A REJECTION
# ============================================================

@pytest.mark.parametrize(
    ("failure", "outcome"),
    [
        (ProviderError("HTTP 503"), SemanticOutcome.API_FAILURE),
        (CredentialsError("no key"), SemanticOutcome.API_FAILURE),
        (
            InvalidResponseError("refusal"),
            SemanticOutcome.INVALID_OUTPUT,
        ),
    ],
)
def test_a_classifier_failure_yields_no_silently_negative_result(
    retriever,
    failure,
    outcome,
):
    classifier = RecordingClassifier(failure=failure)
    pipeline = make_pipeline(retriever, classifier, max_attempts=1)

    result = pipeline.run(ProductRequest(name="patates"))

    # Retrieval worked.
    assert result.status is SearchStatus.FOUND
    assert result.retrieved_offers

    # The semantic stage did not.
    assert result.semantic_outcome is outcome
    assert result.offers == []
    assert result.rejected_offers == []
    assert result.semantic_failed is True
    assert result.succeeded is False
    assert result.semantic_error


def test_a_failure_does_not_mark_candidates_as_rejected(retriever):
    # The distinction a conversational answer depends on: nothing was
    # rejected, because nothing was judged.
    classifier = RecordingClassifier(failure=ProviderError("down"))
    pipeline = make_pipeline(retriever, classifier, max_attempts=1)

    result = pipeline.run(ProductRequest(name="patates"))

    assert result.rejected_offers == []
    assert len(result.fallback_offers) == len(result.retrieved_offers)


def test_fallback_offers_are_opt_in_and_unfiltered(retriever):
    classifier = RecordingClassifier(failure=ProviderError("down"))
    pipeline = make_pipeline(retriever, classifier, max_attempts=1)

    result = pipeline.run(ProductRequest(name="patates"))

    # They are available, but they are NOT in `offers`: the pipeline
    # never trades precision for availability on the caller's behalf.
    assert result.fallback_offers
    assert result.offers == []


def test_a_successful_run_offers_no_fallback(retriever):
    classifier = RecordingClassifier()
    pipeline = make_pipeline(retriever, classifier)

    result = pipeline.run(ProductRequest(name="patates"))

    assert result.fallback_offers == []


def test_an_unexpected_exception_still_propagates(retriever):
    classifier = RecordingClassifier(failure=RuntimeError("boom"))
    pipeline = make_pipeline(retriever, classifier, max_attempts=1)

    with pytest.raises(RuntimeError, match="boom"):
        pipeline.run(ProductRequest(name="patates"))


# ============================================================
# 3. RETRIEVAL FAILURES SHORT-CIRCUIT THE MODEL
# ============================================================

def test_nothing_retrieved_means_no_model_call(retriever):
    classifier = RecordingClassifier()
    pipeline = make_pipeline(retriever, classifier)

    result = pipeline.run(ProductRequest(name="zzz-inexistant"))

    assert result.status is SearchStatus.PRODUCT_NOT_FOUND
    assert result.offers == []
    assert classifier.requests == []
    assert result.semantic_outcome is SemanticOutcome.SKIPPED


@pytest.mark.parametrize(
    ("request_kwargs", "status"),
    [
        ({"brand": "Zorglub"}, SearchStatus.BRAND_NOT_FOUND),
        (
            {"brand": "Choix"},
            SearchStatus.BRAND_CONFIRMATION_REQUIRED,
        ),
        ({"size": "999 g"}, SearchStatus.CONSTRAINT_MISMATCH),
    ],
)
def test_a_constraint_failure_never_reaches_the_model(
    retriever,
    request_kwargs,
    status,
):
    classifier = RecordingClassifier()
    pipeline = make_pipeline(retriever, classifier)

    result = pipeline.run(
        ProductRequest(name="chips", **request_kwargs)
    )

    assert result.status is status
    assert classifier.requests == []
    assert result.offers == []


def test_brand_confirmation_details_reach_the_caller(retriever):
    classifier = RecordingClassifier()
    pipeline = make_pipeline(retriever, classifier)

    result = pipeline.run(
        ProductRequest(name="chips", brand="Choix")
    )

    assert result.suggested_brands == ["Choix Futé"]
    assert result.reason


def test_a_store_restriction_is_honoured_end_to_end(retriever):
    classifier = RecordingClassifier()
    pipeline = make_pipeline(retriever, classifier)

    allowed = [Store.ECOMAX, Store.RABAIS_PLUS]

    result = pipeline.run(
        ProductRequest(name="yoghourt"),
        allowed_stores=allowed,
    )

    assert {offer.store for offer in result.offers} <= set(allowed)


# ============================================================
# 4. RETRIEVAL-ONLY MODE
# ============================================================

def test_retrieval_only_mode_says_no_judgement_was_made(retriever):
    pipeline = RetrievalPipeline(retriever=retriever, semantic=None)

    result = pipeline.run(ProductRequest(name="patates"))

    assert result.status is SearchStatus.FOUND
    assert result.offers == result.retrieved_offers
    assert result.semantic_outcome is SemanticOutcome.SKIPPED
    assert result.semantic_error == "No semantic filter configured."
    # SKIPPED is not a failure, so no fallback is implied.
    assert result.semantic_failed is False
    assert result.succeeded is False


# ============================================================
# 5. REPORTING
# ============================================================

def test_the_result_is_loggable(retriever):
    classifier = RecordingClassifier(
        decide=lambda name: "Pommes de terre" in name
    )
    pipeline = make_pipeline(retriever, classifier)

    params = pipeline.run(ProductRequest(name="patates")).as_params()

    assert params["retriever"] == RetrieverName.R2_LEXICAL.value
    assert params["status"] == "found"
    assert params["semantic_outcome"] == "success"
    assert (
        params["accepted_count"] + params["rejected_count"]
        == params["retrieved_count"]
    )


def test_latencies_are_measured(retriever):
    classifier = RecordingClassifier()
    pipeline = make_pipeline(retriever, classifier)

    result = pipeline.run(ProductRequest(name="patates"))

    assert result.retrieval_latency_s >= 0.0
    assert result.semantic_latency_s >= 0.0
    assert result.total_latency_s >= result.retrieval_latency_s


def test_the_retriever_is_named_in_the_result(catalog):
    classifier = RecordingClassifier()

    for name in (
        RetrieverName.R1_DETERMINISTIC,
        RetrieverName.R2_LEXICAL,
    ):
        pipeline = make_pipeline(
            build_retriever(name, catalog),
            classifier,
        )

        assert pipeline.run(
            ProductRequest(name="croustilles nature")
        ).retriever is name


def test_a_retry_is_visible_in_the_result(retriever):
    class FlakyClassifier(RecordingClassifier):
        def classify(self, request):
            if len(self.requests) == 0:
                self.requests.append(request)
                raise ProviderError("transient")

            return super().classify(request)

    classifier = FlakyClassifier()
    pipeline = make_pipeline(retriever, classifier, max_attempts=2)

    result = pipeline.run(ProductRequest(name="patates"))

    assert result.semantic_outcome is SemanticOutcome.SUCCESS
    assert result.semantic_attempts == 2
