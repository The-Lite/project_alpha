"""
The default configuration and the basket entry point.

Offline: prompts are read from a temporary copy of the project's MLflow
database, and no test sends a request to a model.
"""

import shutil

from pathlib import Path

import pytest

from src.alpha.models.claude import DEFAULT_MODEL, ClaudeRelevanceClassifier
from src.alpha.models.common import CredentialsError, ProviderError
from src.alpha.schemas.schema_relevance import RelevanceResult, RelevanceVerdict
from src.alpha.schemas.schema_request import BasketRequest, ProductRequest
from src.alpha.schemas.schema_retrieval import RetrieverName
from src.alpha.schemas.schema_search import SearchStatus
from src.alpha.schemas.schema_store import Store
from src.alpha.tools import pipeline as pipeline_module
from src.alpha.tools.catalog import ProductCatalog
from src.alpha.tools.pipeline import (
    DEFAULT_CATALOG_DIR,
    RetrievalPipeline,
    build_default_pipeline,
)
from src.alpha.tools.retrieval import build_retriever
from src.alpha.tools.semantic_filter import (
    REPO_ROOT,
    PromptRegistryError,
    SemanticFilterService,
    SemanticOutcome,
    load_prompt_text,
    load_registered_prompt,
    mlflow_store_uri,
)


class AcceptAll:
    """Accept every candidate, except for queries told to fail."""

    def __init__(self, failing_query=None):
        self.failing_query = failing_query

    def classify(self, request):
        if request.query == self.failing_query:
            raise ProviderError("simulated outage")

        return RelevanceResult(
            verdicts=[
                RelevanceVerdict(
                    candidate_id=candidate.candidate_id,
                    is_relevant=True,
                    reason="Accepté.",
                )
                for candidate in request.candidates
            ]
        )


@pytest.fixture(scope="module")
def catalog():
    loaded = ProductCatalog(DEFAULT_CATALOG_DIR)
    loaded.load()
    return loaded


@pytest.fixture(scope="module")
def registry_uri(tmp_path_factory):
    # The database is local, so a fresh clone does not have one yet.
    source = REPO_ROOT / "mlflow.db"
    if not source.is_file():
        pytest.skip("No mlflow.db: run training.experiments.register_prompt.")

    copy = tmp_path_factory.mktemp("registry") / "mlflow.db"
    shutil.copy(source, copy)
    return f"sqlite:///{copy.as_posix()}"


@pytest.fixture
def default_environment(monkeypatch, registry_uri):
    """Skip the real .env, and use the registry copy."""

    monkeypatch.setattr(pipeline_module, "_load_environment", lambda: None)
    monkeypatch.setenv("MLFLOW_REGISTRY_URI", registry_uri)
    monkeypatch.setenv("AI_GATEWAY_API_KEY", "not-a-real-key")


def make_pipeline(catalog, classifier):
    return RetrievalPipeline(
        build_retriever("R2_lexical", catalog),
        SemanticFilterService(classifier),
    )


# ============================================================
# PROMPT REGISTRY
# ============================================================

def test_registered_v2_is_the_v2_file(registry_uri):
    prompt = load_registered_prompt(store_uri=registry_uri)

    assert prompt.uri == "prompts:/alpha-semantic-relevance/2"
    assert prompt.text == load_prompt_text("claude", "v2")


def test_an_unregistered_version_is_an_error(registry_uri):
    with pytest.raises(PromptRegistryError, match="/99"):
        load_registered_prompt(version=99, store_uri=registry_uri)


def test_a_missing_database_is_an_error_and_is_not_created(tmp_path):
    missing = tmp_path / "absent.db"

    with pytest.raises(PromptRegistryError, match="not found"):
        load_registered_prompt(store_uri=f"sqlite:///{missing.as_posix()}")

    assert not missing.exists()


@pytest.mark.parametrize("configured", [None, "sqlite:///mlflow.db"])
def test_the_store_does_not_depend_on_the_current_directory(
    monkeypatch, tmp_path, configured
):
    monkeypatch.delenv("MLFLOW_REGISTRY_URI", raising=False)
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)

    if configured:
        monkeypatch.setenv("MLFLOW_TRACKING_URI", configured)

    monkeypatch.chdir(tmp_path)

    path = Path(mlflow_store_uri()[len("sqlite:///"):])

    assert path == REPO_ROOT / "mlflow.db"


# ============================================================
# DEFAULT CONFIGURATION
# ============================================================

def test_the_default_pipeline_is_r2_haiku_and_prompt_v2(default_environment):
    pipeline = build_default_pipeline()
    classifier = pipeline.semantic.classifier

    assert pipeline.retriever.name is RetrieverName.R2_LEXICAL
    assert isinstance(classifier, ClaudeRelevanceClassifier)
    assert classifier.config.model == DEFAULT_MODEL
    assert DEFAULT_MODEL == "anthropic/claude-haiku-5.5"
    assert classifier.prompt_uri == "prompts:/alpha-semantic-relevance/2"
    assert classifier.prompt_template == load_prompt_text("claude", "v2")


def test_a_missing_credential_fails_at_construction(
    default_environment, monkeypatch, catalog
):
    monkeypatch.delenv("AI_GATEWAY_API_KEY")

    with pytest.raises(CredentialsError):
        build_default_pipeline(catalog)


def test_an_unavailable_registry_never_falls_back_to_the_file(
    default_environment, monkeypatch, catalog, tmp_path
):
    missing = tmp_path / "absent.db"
    monkeypatch.setenv("MLFLOW_REGISTRY_URI", f"sqlite:///{missing.as_posix()}")

    with pytest.raises(PromptRegistryError):
        build_default_pipeline(catalog)


# ============================================================
# BASKET
# ============================================================

def test_a_basket_keeps_order_duplicates_and_missing_products(catalog):
    names = ["lait", "produit inexistant xyz", "gruau", "lait"]
    basket = BasketRequest(products=[ProductRequest(name=n) for n in names])

    results = make_pipeline(catalog, AcceptAll()).run_basket(basket)

    assert [result.request.name for result in results] == names
    assert results[1].status is not SearchStatus.FOUND
    assert results[1].offers == []
    assert results[0].offers == results[3].offers != []


def test_a_basket_honours_the_allowed_stores(catalog):
    basket = BasketRequest(
        products=[ProductRequest(name="lait")],
        allowed_stores=[Store.ECOMAX],
    )

    [result] = make_pipeline(catalog, AcceptAll()).run_basket(basket)

    assert {offer.store for offer in result.offers} == {Store.ECOMAX}


def test_one_failed_product_is_explicit_and_leaves_the_others(catalog):
    basket = BasketRequest(
        products=[ProductRequest(name="lait"), ProductRequest(name="gruau")]
    )

    failed, succeeded = make_pipeline(
        catalog, AcceptAll(failing_query="lait")
    ).run_basket(basket)

    assert failed.semantic_failed
    assert failed.semantic_outcome is SemanticOutcome.API_FAILURE
    assert "simulated outage" in failed.semantic_error
    assert failed.offers == [] and failed.rejected_offers == []
    assert succeeded.succeeded


def test_offers_keep_the_original_catalogue_record(catalog):
    basket = BasketRequest(products=[ProductRequest(name="lait")])

    [result] = make_pipeline(catalog, AcceptAll()).run_basket(basket)

    for offer in result.offers:
        assert offer.offer_id.startswith(f"{offer.store.value}#")
        assert offer.product in catalog.get_products(offer.store)
