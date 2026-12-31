"""
Provider-neutral semantic filtering.

Two layers live here, deliberately separated:

`SemanticFilter`
    Pure logic. Builds a `RelevanceRequest` out of retrieved
    offers, deduplicates candidates on their normalized name,
    validates a model answer against the request, and restores the
    original offers behind the accepted candidates. It never calls
    a provider and never reads a credential.

`SemanticFilterService`
    Execution policy. Wraps any duck-typed classifier
    (`classify(RelevanceRequest) -> RelevanceResult`) with a
    bounded retry and a `SemanticFilterReport` that distinguishes a
    successful classification, an unusable answer, an API failure
    and an empty candidate set. A failure is never converted into
    negative classifications.

`load_prompt_text` / `SemanticModelConfig` / `build_semantic_service`
    Configuration-driven selection of a provider and a prompt
    version, so a caller switches between Claude and Jev, or
    between prompt v1 and v2, without editing code. No client is
    built and no credential is read at import time.

`load_registered_prompt`
    Loads one exact prompt version from the MLflow Prompt Registry.
    This is what the default pipeline uses. It raises
    `PromptRegistryError` rather than falling back to a local file.
"""

import os
import time

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Generic, Iterable, TypeVar

from src.alpha.models.common import (
    CallMetadata,
    CredentialsError,
    InvalidResponseError,
    ProviderError,
)
from src.alpha.schemas.schema_relevance import (
    RelevanceCandidate,
    RelevanceRequest,
    RelevanceResult,
    RelevanceVerdict,
)

T = TypeVar("T")


class RelevanceValidationError(ValueError):
    """A model answer does not match its semantic request."""


@dataclass
class PreparedRelevanceRequest(Generic[T]):
    request: RelevanceRequest
    offer_mapping: dict[str, list[T]]


class SemanticFilter:

    def __init__(
        self,
        normalize: Callable[[str], str],
    ) -> None:
        self.normalize = normalize

    def prepare_request(
        self,
        query: str,
        offers: Iterable[T],
        get_name: Callable[[T], str],
    ) -> PreparedRelevanceRequest[T] | None:

        candidates: list[RelevanceCandidate] = []
        offer_mapping: dict[str, list[T]] = {}
        name_to_candidate_id: dict[str, str] = {}

        for offer in offers:

            name = get_name(offer)
            normalized_name = self.normalize(name)

            if not normalized_name.strip():
                raise ValueError("Empty normalized name.")

            if normalized_name not in name_to_candidate_id:

                candidate_id = str(len(candidates))

                candidates.append(
                    RelevanceCandidate(
                        candidate_id=candidate_id,
                        name=name,
                    )
                )

                name_to_candidate_id[normalized_name] = candidate_id

            candidate_id = name_to_candidate_id[normalized_name]

            offer_mapping.setdefault(candidate_id, []).append(offer)

        if not candidates:
            return None

        request = RelevanceRequest(
            query=query,
            candidates=candidates,
        )

        return PreparedRelevanceRequest(
            request=request,
            offer_mapping=offer_mapping,
        )

    # ========================================================
    # RESULT VALIDATION
    # ========================================================

    def validate_result(
        self,
        request: RelevanceRequest,
        result: RelevanceResult,
    ) -> None:
        """
        Verify that a model answer matches the original request.

        A valid result contains exactly one verdict per requested
        candidate, with no duplicate, unknown or missing IDs.

        Raises:
            RelevanceValidationError:
                The answer does not correspond to the request.
        """

        requested_ids = {
            candidate.candidate_id
            for candidate in request.candidates
        }

        returned_ids = [
            verdict.candidate_id
            for verdict in result.verdicts
        ]

        # Duplicate verdicts for the same candidate.

        duplicates = sorted(
            {
                candidate_id
                for candidate_id in returned_ids
                if returned_ids.count(candidate_id) > 1
            }
        )

        if duplicates:
            raise RelevanceValidationError(
                f"Duplicate verdict IDs: {duplicates}"
            )

        returned_set = set(returned_ids)

        # Candidate IDs that were never requested.

        unknown = sorted(returned_set - requested_ids)

        if unknown:
            raise RelevanceValidationError(
                f"Unknown candidate IDs: {unknown}"
            )

        # Requested candidates without a verdict.

        missing = sorted(requested_ids - returned_set)

        if missing:
            raise RelevanceValidationError(
                f"Missing candidate IDs: {missing}"
            )

    # ========================================================
    # OFFER RESTORATION
    # ========================================================

    def restore_offers(
        self,
        prepared: PreparedRelevanceRequest[T],
        result: RelevanceResult,
    ) -> list[T]:
        """
        Return the original offers behind the accepted candidates.

        Deduplication happens on product names, so one accepted
        candidate can restore several offers across stores. The
        mapping never leaves the Python application.

        Raises:
            RelevanceValidationError:
                The answer does not correspond to the request.
        """

        self.validate_result(prepared.request, result)

        offers: list[T] = []

        for verdict in result.verdicts:

            if not verdict.is_relevant:
                continue

            offers.extend(
                prepared.offer_mapping.get(
                    verdict.candidate_id,
                    [],
                )
            )

        return offers


# ============================================================
# SEMANTIC FILTERING SERVICE
# ============================================================
#
# `SemanticFilter` above is pure: it prepares a request, validates
# an answer and restores offers. It never calls a provider.
#
# `SemanticFilterService` adds the one thing the pipeline needs on
# top of that: a bounded, honest execution policy around a
# duck-typed classifier.
#
#     classify(request: RelevanceRequest) -> RelevanceResult
#
# Nothing below changes the behaviour or the signatures of
# `SemanticFilter`, `PreparedRelevanceRequest`, `prepare_request`,
# `validate_result` or `restore_offers`.


class SemanticOutcome(str, Enum):
    """
    What actually happened during one semantic filtering attempt.

    The four values are mutually exclusive and deliberately
    distinguishable, because the pipeline must react differently
    to "the model said no" and "we never got an answer".

    SUCCESS
        A validated verdict exists for every candidate. This is the
        only outcome under which `offers` may be non-empty, and the
        only one under which an empty `offers` list genuinely means
        "the model rejected every candidate".

    INVALID_OUTPUT
        The provider answered, but the answer is unusable:
        malformed structured output, schema violation, refusal,
        truncation, or verdicts whose candidate IDs do not match
        the request.

    API_FAILURE
        No usable answer was obtained from the provider: HTTP
        error, timeout, outage, exhausted retries, or a missing or
        rejected credential.

    SKIPPED
        There was nothing to classify. No provider call was made.
    """

    SUCCESS = "success"
    INVALID_OUTPUT = "invalid_output"
    API_FAILURE = "api_failure"
    SKIPPED = "skipped"


@dataclass
class SemanticFilterReport(Generic[T]):
    """
    The result of one semantic filtering run, failures included.

    Invariant, enforced in `__post_init__` and relied upon by the
    pipeline: `offers` and `verdicts` are empty unless `outcome` is
    `SemanticOutcome.SUCCESS`. A failed or invalid classification is
    never reported as "every candidate was irrelevant", and no
    unvalidated product is ever handed downstream as if it had
    passed semantic filtering.

    Attributes:
        outcome:
            What happened. Check this before reading `offers`.

        offers:
            The original offers behind the accepted candidates.
            Empty unless `outcome is SUCCESS`.

        verdicts:
            The validated per-candidate verdicts, accepted and
            rejected alike. Empty unless `outcome is SUCCESS`.

        error:
            Human-readable failure description, `None` on success.
            Provider messages only; never a credential.

        attempts:
            How many provider calls were actually issued. Zero for
            `SKIPPED`.

        metadata:
            The classifier's `last_call` record when it exposes
            one: model, latency, tokens, cost. Credentials are not
            part of `CallMetadata` and are never read here.

        candidate_count:
            How many unique semantic candidates were submitted.
    """

    outcome: SemanticOutcome
    offers: list[T] = field(default_factory=list)
    verdicts: list["RelevanceVerdict"] = field(default_factory=list)
    error: str | None = None
    attempts: int = 0
    metadata: "CallMetadata | None" = None
    candidate_count: int = 0

    def __post_init__(self) -> None:

        if self.outcome is not SemanticOutcome.SUCCESS and (
            self.offers or self.verdicts
        ):
            raise RelevanceValidationError(
                f"Outcome {self.outcome.value} cannot carry offers or "
                f"verdicts: only a successful classification may."
            )

    @property
    def succeeded(self) -> bool:
        """True only when a validated classification was obtained."""

        return self.outcome is SemanticOutcome.SUCCESS

    @property
    def needs_fallback(self) -> bool:
        """
        True when the caller must decide what to do without us.

        An invalid answer and an API failure both leave the request
        unanswered. `SKIPPED` does not: there was simply nothing to
        classify.
        """

        return self.outcome in (
            SemanticOutcome.INVALID_OUTPUT,
            SemanticOutcome.API_FAILURE,
        )

    def as_params(self) -> dict[str, Any]:
        """Loggable summary, excluding anything secret."""

        return {
            "semantic_outcome": self.outcome.value,
            "semantic_attempts": self.attempts,
            "semantic_candidate_count": self.candidate_count,
            "semantic_relevant_count": sum(
                1 for verdict in self.verdicts if verdict.is_relevant
            ),
            "semantic_offer_count": len(self.offers),
            "semantic_error": self.error,
        }


class SemanticFilterService(Generic[T]):
    """
    Execute one semantic classification with a bounded retry policy.

    Retry policy
    ------------
    Two failure families are retried, both with the same bounded
    attempt budget, because both are observed to be transient in
    this project:

    - `ProviderError` — HTTP error, timeout, rate limit, outage.
      The provider never saw a usable request, or never answered.
      Retrying is the textbook response.

    - `InvalidResponseError` — the provider answered, but the
      answer is unusable. This is retried too, deliberately. The
      only invalid-output event observed in this project's own
      evaluation artifacts was a Claude answer that echoed the
      bracketed display form of a candidate ID (`[0]`) instead of
      the bare ID (`0`). That is a sampling accident, not a
      deterministic fault: an identical second request is very
      likely to produce a conforming answer. Retrying a reroll
      costs one cheap call and recovers a prediction that would
      otherwise be lost. The budget stays small so a genuinely
      broken prompt or schema fails fast instead of looping.

    `CredentialsError` is never retried: a missing or rejected
    credential cannot fix itself, and repeating the call only
    multiplies authentication failures. It is reported as
    `API_FAILURE`.

    Any other exception from the classifier is not swallowed. An
    unexpected fault must surface as a crash rather than be
    silently recoded as "no relevant product".
    """

    def __init__(
        self,
        classifier: Any,
        semantic_filter: SemanticFilter | None = None,
        max_attempts: int = 2,
        backoff_s: float = 0.0,
    ) -> None:
        """
        Args:
            classifier:
                Any object exposing
                `classify(RelevanceRequest) -> RelevanceResult`.
                Constructed by the caller, so this service never
                reads a credential and never builds a client.

            semantic_filter:
                The pure filter used to prepare requests, validate
                answers and restore offers. Defaults to an identity
                normalizer, which deduplicates on the exact product
                name.

            max_attempts:
                Total provider calls allowed, retries included.
                Must be at least 1.

            backoff_s:
                Base delay between attempts. The delay doubles per
                retry. Zero disables sleeping, which is what the
                tests and notebooks want.
        """

        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1.")

        if backoff_s < 0:
            raise ValueError("backoff_s cannot be negative.")

        self.classifier = classifier
        self.filter = semantic_filter or SemanticFilter(normalize=str)
        self.max_attempts = max_attempts
        self.backoff_s = backoff_s

    # ========================================================
    # MAIN ENTRY POINT
    # ========================================================

    def filter_offers(
        self,
        query: str,
        offers: Iterable[T],
        get_name: Callable[[T], str],
    ) -> SemanticFilterReport[T]:
        """
        Keep only the offers a validated classification accepted.

        Returns a report in every case. This method raises only for
        caller errors (an empty query, an offer with an empty name);
        a provider problem becomes a non-SUCCESS outcome, never an
        exception and never a silent rejection.
        """

        if not query.strip():
            raise ValueError("Empty semantic query.")

        prepared = self.filter.prepare_request(
            query=query,
            offers=offers,
            get_name=get_name,
        )

        if prepared is None:
            return SemanticFilterReport(
                outcome=SemanticOutcome.SKIPPED,
                error=None,
                attempts=0,
                candidate_count=0,
            )

        candidate_count = len(prepared.request.candidates)

        last_error: Exception | None = None
        outcome = SemanticOutcome.API_FAILURE
        attempts = 0

        for attempt in range(1, self.max_attempts + 1):

            attempts = attempt

            try:
                result = self.classifier.classify(prepared.request)

                # Defence in depth: the adapters validate too, but
                # a test double or a future adapter may not.
                offers_kept = self.filter.restore_offers(prepared, result)

            except CredentialsError as error:
                # Not retryable: a missing credential is permanent
                # for the lifetime of this process.
                return SemanticFilterReport(
                    outcome=SemanticOutcome.API_FAILURE,
                    error=self._describe(error),
                    attempts=attempt,
                    metadata=self._metadata(),
                    candidate_count=candidate_count,
                )

            except InvalidResponseError as error:
                last_error = error
                outcome = SemanticOutcome.INVALID_OUTPUT

            except RelevanceValidationError as error:
                # Same failure class as InvalidResponseError, raised
                # by the pure filter rather than by an adapter.
                last_error = error
                outcome = SemanticOutcome.INVALID_OUTPUT

            except ProviderError as error:
                last_error = error
                outcome = SemanticOutcome.API_FAILURE

            else:
                return SemanticFilterReport(
                    outcome=SemanticOutcome.SUCCESS,
                    offers=offers_kept,
                    verdicts=list(result.verdicts),
                    error=None,
                    attempts=attempt,
                    metadata=self._metadata(),
                    candidate_count=candidate_count,
                )

            if attempt < self.max_attempts and self.backoff_s > 0:
                time.sleep(self.backoff_s * (2 ** (attempt - 1)))

        return SemanticFilterReport(
            outcome=outcome,
            error=(
                f"{self._describe(last_error)} "
                f"(after {attempts} attempt(s))"
            ),
            attempts=attempts,
            metadata=self._metadata(),
            candidate_count=candidate_count,
        )

    # ========================================================
    # INTERNALS
    # ========================================================

    def _metadata(self) -> "CallMetadata | None":
        """
        Read the classifier's last-call record, if it keeps one.

        `CallMetadata` holds provider, model, latency, tokens and
        cost. It carries no credential, and this service never
        touches the classifier's key, environment or client.
        """

        metadata = getattr(self.classifier, "last_call", None)

        return metadata if isinstance(metadata, CallMetadata) else None

    @staticmethod
    def _describe(error: Exception | None) -> str:
        """Render an error without leaking anything but its message."""

        if error is None:
            return "Unknown semantic filtering failure."

        return f"{type(error).__name__}: {error}"


# ============================================================
# PROVIDER AND PROMPT SELECTION
# ============================================================
#
# Claude is the provisional default for this milestone. Jev stays
# fully selectable so the two can be compared on the same frozen
# candidate set, and prompt v1 stays loadable beside v2 so the
# original and the corrected prompt can be compared as well.
#
# Nothing here constructs a client or reads a credential at import
# time: `build_semantic_service()` does that, and only when it is
# not handed a classifier already.

PROVIDER_CLAUDE = "claude"
PROVIDER_JEV = "jev"

SUPPORTED_PROVIDERS = (PROVIDER_CLAUDE, PROVIDER_JEV)

DEFAULT_PROMPT_VERSION = "v2"

# <repo root>/training/prompts
DEFAULT_PROMPT_DIR = Path(__file__).resolve().parents[3] / "training" / "prompts"

# One naming convention per provider, so a new version is a new
# file and never an edit to a published one.
PROMPT_FILENAMES = {
    PROVIDER_CLAUDE: "semantic_relevance_{version}.txt",
    PROVIDER_JEV: "semantic_relevance_jev_{version}.txt",
}


def normalize_provider(provider: str) -> str:
    """Validate a provider name, case- and whitespace-insensitively."""

    name = (provider or "").strip().lower()

    if name not in SUPPORTED_PROVIDERS:
        raise ValueError(
            f"Unknown semantic provider {provider!r}. "
            f"Supported: {', '.join(SUPPORTED_PROVIDERS)}."
        )

    return name


def prompt_path(
    provider: str,
    version: str = DEFAULT_PROMPT_VERSION,
    prompt_dir: Path | None = None,
) -> Path:
    """Resolve the file holding one provider's prompt at one version."""

    name = normalize_provider(provider)
    directory = Path(prompt_dir) if prompt_dir is not None else DEFAULT_PROMPT_DIR

    return directory / PROMPT_FILENAMES[name].format(version=version.strip())


def load_prompt_text(
    provider: str,
    version: str = DEFAULT_PROMPT_VERSION,
    prompt_dir: Path | None = None,
) -> str:
    """
    Read a versioned prompt from disk.

    Every published version stays readable: an evaluation comparing
    v1 against v2 loads both through this function, on the same
    candidate set, without touching code.

    Raises:
        FileNotFoundError: that provider has no such version.
    """

    path = prompt_path(provider, version, prompt_dir)

    if not path.is_file():
        raise FileNotFoundError(
            f"No {provider} semantic prompt at version {version!r}: {path}"
        )

    text = path.read_text(encoding="utf-8")

    if not text.strip():
        raise ValueError(f"Prompt file is empty: {path}")

    return text


# ============================================================
# MLFLOW PROMPT REGISTRY
# ============================================================

REPO_ROOT = Path(__file__).resolve().parents[3]

# The pinned production prompt. No alias is used on purpose: the
# held-out set has not been reviewed, so V2 is a provisional choice
# and an alias would suggest it had been promoted.
DEFAULT_PROMPT_NAME = "alpha-semantic-relevance"
DEFAULT_REGISTERED_VERSION = 2


class PromptRegistryError(RuntimeError):
    """The requested prompt version could not be read from MLflow."""


@dataclass(frozen=True)
class RegisteredPrompt:
    """One exact prompt version, as stored in the registry."""

    name: str
    version: int
    text: str

    @property
    def uri(self) -> str:
        return f"prompts:/{self.name}/{self.version}"


def mlflow_store_uri() -> str:
    """
    Locate the project's MLflow store, whatever the current directory.

    `MLFLOW_REGISTRY_URI`, then `MLFLOW_TRACKING_URI`, take precedence
    over the repository's `mlflow.db`. A relative SQLite path is
    anchored to the repository root: MLflow would otherwise resolve it
    against the current directory and create an empty database there.
    """

    uri = (
        os.environ.get("MLFLOW_REGISTRY_URI")
        or os.environ.get("MLFLOW_TRACKING_URI")
        or "sqlite:///mlflow.db"
    )

    prefix = "sqlite:///"

    if not uri.startswith(prefix):
        return uri

    # Joining an absolute path to REPO_ROOT leaves it unchanged.
    path = REPO_ROOT / uri[len(prefix):]

    return prefix + path.as_posix()


def load_registered_prompt(
    name: str = DEFAULT_PROMPT_NAME,
    version: int = DEFAULT_REGISTERED_VERSION,
    store_uri: str | None = None,
) -> RegisteredPrompt:
    """
    Read one exact prompt version from the MLflow Prompt Registry.

    Raises:
        PromptRegistryError: the registry or that version is
            unavailable. The local prompt file is never substituted,
            because the run would then claim a version it did not use.
    """

    uri = store_uri or mlflow_store_uri()
    prefix = "sqlite:///"

    # MLflow silently creates a missing SQLite file. Check first, so a
    # wrong path is reported as such and leaves nothing behind.
    if uri.startswith(prefix) and not Path(uri[len(prefix):]).is_file():
        raise PromptRegistryError(
            f"MLflow registry database not found: {uri[len(prefix):]}"
        )

    try:
        from mlflow import MlflowClient

        client = MlflowClient(tracking_uri=uri, registry_uri=uri)
        prompt = client.get_prompt_version(name, version)

    except Exception as error:
        raise PromptRegistryError(
            f"Could not load prompts:/{name}/{version} from MLflow: "
            f"{type(error).__name__}: {error}"
        ) from error

    if prompt is None:
        raise PromptRegistryError(
            f"prompts:/{name}/{version} is not registered in MLflow."
        )

    if not isinstance(prompt.template, str) or not prompt.template.strip():
        raise PromptRegistryError(
            f"prompts:/{name}/{version} is not a non-empty text prompt."
        )

    return RegisteredPrompt(
        name=name,
        version=int(prompt.version),
        text=prompt.template,
    )


@dataclass
class SemanticModelConfig:
    """
    Which semantic classifier to run, and how.

    Everything a caller needs to switch provider or prompt version
    by configuration. Every field is loggable as an MLflow param;
    none of them is or contains a credential.
    """

    provider: str = PROVIDER_CLAUDE
    prompt_version: str = DEFAULT_PROMPT_VERSION
    prompt_dir: Path | None = None

    # Exact registered prompt URI, when the prompt came from the
    # MLflow Prompt Registry. Recorded on traces for reproducibility.
    prompt_uri: str | None = None

    # Provider model override. None keeps the adapter's default.
    model: str | None = None

    # Jev only: the P(true) cut-off. Ignored for Claude.
    threshold: float | None = None

    # Service-level bounded retry, on top of each adapter's own
    # transport retry.
    max_attempts: int = 2
    backoff_s: float = 0.0

    def __post_init__(self) -> None:
        self.provider = normalize_provider(self.provider)

    def as_params(self) -> dict[str, Any]:
        """Loggable parameters, excluding anything secret."""

        return {
            "semantic_provider": self.provider,
            "semantic_prompt_version": self.prompt_version,
            "semantic_prompt_uri": self.prompt_uri,
            "semantic_model_override": self.model,
            "semantic_threshold": self.threshold,
            "semantic_max_attempts": self.max_attempts,
            "semantic_backoff_s": self.backoff_s,
        }


def build_classifier(
    config: SemanticModelConfig | None = None,
    prompt_text: str | None = None,
    **adapter_kwargs: Any,
) -> Any:
    """
    Construct the configured classifier.

    The provider adapters are imported lazily, inside this
    function, for two reasons: they import this module, and
    importing the Claude adapter pulls in the `anthropic` SDK,
    which no caller should pay for just to use `SemanticFilter`.

    A credential is read only here, by the adapter itself, and only
    when no client or transport double is injected through
    `adapter_kwargs`.

    Args:
        config: Provider and prompt selection. Defaults to Claude
            on the default prompt version.
        prompt_text: Prompt text to use instead of reading the
            versioned file, e.g. one pulled from the MLflow Prompt
            Registry.
        **adapter_kwargs: Passed straight to the adapter, including
            `client=` for Claude or `transport=` for Jev.
    """

    config = config or SemanticModelConfig()

    template = prompt_text if prompt_text is not None else load_prompt_text(
        provider=config.provider,
        version=config.prompt_version,
        prompt_dir=config.prompt_dir,
    )

    if config.provider == PROVIDER_CLAUDE:

        from src.alpha.models.claude import (
            ClaudeConfig,
            ClaudeRelevanceClassifier,
        )

        provider_config = ClaudeConfig()

        if config.model is not None:
            provider_config.model = config.model

        return ClaudeRelevanceClassifier(
            prompt_template=template,
            config=provider_config,
            prompt_uri=config.prompt_uri,
            **adapter_kwargs,
        )

    from src.alpha.models.jev import (
        JevConfig,
        JevRelevanceClassifier,
    )

    provider_config = JevConfig()

    if config.model is not None:
        provider_config.model = config.model

    if config.threshold is not None:
        provider_config.threshold = config.threshold

    return JevRelevanceClassifier(
        prompt_template=template,
        config=provider_config,
        prompt_uri=config.prompt_uri,
        **adapter_kwargs,
    )


def build_semantic_service(
    config: SemanticModelConfig | None = None,
    classifier: Any | None = None,
    semantic_filter: SemanticFilter | None = None,
    prompt_text: str | None = None,
    **adapter_kwargs: Any,
) -> SemanticFilterService:
    """
    Build a ready-to-use semantic filtering service.

    Pass `classifier` to reuse an existing one, or a test double,
    in which case nothing is constructed and no prompt is read.
    """

    config = config or SemanticModelConfig()

    if classifier is None:
        classifier = build_classifier(
            config=config,
            prompt_text=prompt_text,
            **adapter_kwargs,
        )

    return SemanticFilterService(
        classifier=classifier,
        semantic_filter=semantic_filter,
        max_attempts=config.max_attempts,
        backoff_s=config.backoff_s,
    )
