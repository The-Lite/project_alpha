"""
Integration: request -> R2 retrieval -> semantic filter -> optimizer.

The JSON catalogues, the R2 retriever, the pipeline and the solver are
real. Only the LLM is replaced, by a small deterministic classifier.
"""

from pathlib import Path

import pytest

from src.alpha.models.common import ProviderError
from src.alpha.schemas.schema_basket import MissingReason, OptimizationStatus
from src.alpha.schemas.schema_relevance import RelevanceResult, RelevanceVerdict
from src.alpha.schemas.schema_request import BasketRequest, ProductRequest
from src.alpha.schemas.schema_retrieval import RetrieverName
from src.alpha.tools.catalog import ProductCatalog
from src.alpha.tools.optimizer import optimize_pipeline_results, plan_basket
from src.alpha.tools.pipeline import RetrievalPipeline
from src.alpha.tools.retrieval import build_retriever
from src.alpha.tools.semantic_filter import SemanticFilterService

CATALOG_DIR = Path(__file__).resolve().parents[1] / "Project_Alpha_Products_V3"


class FakeClassifier:
    """Reject candidates containing a forbidden word; fail on demand."""

    def __init__(self, forbidden=(), fail_on=()):
        self.forbidden = forbidden
        self.fail_on = fail_on
        self.calls = 0

    def classify(self, request):
        self.calls += 1

        if request.query in self.fail_on:
            raise ProviderError("provider down")

        verdicts = []

        for candidate in request.candidates:
            name = candidate.name.casefold()
            relevant = not any(word in name for word in self.forbidden)
            verdicts.append(
                RelevanceVerdict(
                    candidate_id=candidate.candidate_id,
                    is_relevant=relevant,
                    reason="Règle de test.",
                )
            )

        return RelevanceResult(verdicts=verdicts)


@pytest.fixture(scope="module")
def retriever():
    catalog = ProductCatalog(CATALOG_DIR)
    catalog.load()
    return build_retriever(RetrieverName.R2_LEXICAL, catalog)


def make_basket(*names, **options):
    products = [ProductRequest(name=name) for name in names]
    return BasketRequest(products=products, **options)


def run(retriever, basket, classifier):
    pipeline = RetrievalPipeline(retriever, SemanticFilterService(classifier))
    return plan_basket(basket, pipeline)


def test_complete_flow_returns_an_optimal_basket(retriever):
    basket = make_basket("lait", "patates", "riz", budget_cents=10_000)

    result = run(retriever, basket, FakeClassifier())

    assert result.status is OptimizationStatus.OPTIMAL
    assert [line.request.name for line in result.selected_offers] == [
        "lait", "patates", "riz",
    ]
    assert result.store_count <= 2
    assert result.total_cents + result.remaining_budget_cents == 10_000

    # The original product data survives the whole flow.
    for line in result.selected_offers:
        assert line.offer.product in retriever.search._catalog.get_products(
            line.store
        )


def test_rejected_offers_never_reach_the_basket(retriever):
    basket = make_basket("lait")
    first = run(retriever, basket, FakeClassifier())
    cheapest_name = first.selected_offers[0].offer.product.name

    second = run(
        retriever, basket, FakeClassifier(forbidden=[cheapest_name.casefold()])
    )

    assert second.selected_offers[0].offer.product.name != cheapest_name


def test_filter_failure_is_not_reported_as_unavailable(retriever):
    result = run(
        retriever, make_basket("lait", "riz"), FakeClassifier(fail_on=["riz"])
    )

    assert result.status is OptimizationStatus.MISSING_CANDIDATES
    assert len(result.missing_products) == 1
    assert result.missing_products[0].product_index == 1
    assert result.missing_products[0].reason is MissingReason.NOT_VALIDATED


def test_unfiltered_offers_are_not_accepted_silently(retriever):
    result = plan_basket(make_basket("lait"), RetrievalPipeline(retriever))

    assert result.missing_products[0].reason is MissingReason.NOT_VALIDATED


def test_unknown_product_and_unknown_brand_are_distinguished(retriever):
    basket = BasketRequest(
        products=[
            ProductRequest(name="zzzzzz"),
            ProductRequest(name="lait", brand="Xqwzk"),
        ]
    )

    result = run(retriever, basket, FakeClassifier())

    assert [m.reason for m in result.missing_products] == [
        MissingReason.NO_CANDIDATES,
        MissingReason.CONSTRAINTS_NOT_MET,
    ]


def test_everything_rejected_means_no_candidates(retriever):
    result = run(retriever, make_basket("lait"), FakeClassifier(forbidden=[""]))

    assert result.missing_products[0].reason is MissingReason.NO_CANDIDATES


def test_results_from_another_basket_are_invalid(retriever):
    pipeline = RetrievalPipeline(
        retriever, SemanticFilterService(FakeClassifier())
    )
    results = pipeline.run_basket(make_basket("lait"))

    result = optimize_pipeline_results(make_basket("riz"), results)

    assert result.status is OptimizationStatus.INVALID_INPUT
