"""
Embedding client and the in-memory catalogue index used by R3.

Design constraints this file respects
-------------------------------------
* **No vector database.** The index is a numpy array held in the
  process, built from the JSON catalogue. 250 offers collapse to ~140
  distinct product names; at 768 float32 dimensions that is under half a
  megabyte.
* **Embed once.** Vectors are cached on disk under `runtime/cache/`,
  keyed by a hash of *the exact names embedded* plus the model id. Change
  a product name or the model and the key changes; change neither and no
  HTTP call is made. Per-query embedding of the catalogue would be both
  slow and expensive and is never done.
* **No torch, no sentence-transformers.** Vectors come from the AI
  Gateway over HTTPS; similarity is numpy.
* **Fail loudly, never silently.** Every failure mode — missing
  credential, HTTP error, malformed payload, dimension mismatch — raises
  `EmbeddingUnavailableError`. R3 builds its index eagerly in its
  constructor, so a blocked embedding backend surfaces at
  `build_retriever(...)` time. An experiment can then report R3 as
  *blocked*; it can never report lexical-only numbers as if they were
  hybrid numbers.

Secrets never appear in a log line, an exception message or an artifact:
only the presence or absence of `AI_GATEWAY_API_KEY` is ever reported.
"""

from __future__ import annotations

import hashlib
import json
import os

from dataclasses import dataclass
from pathlib import Path

import numpy as np


# ============================================================
# 1. ERRORS
# ============================================================

class EmbeddingUnavailableError(RuntimeError):
    """
    The embedding backend cannot serve this index.

    Raised at construction or index-build time, never swallowed. Callers
    catch this exact type to mark R3 blocked.
    """


# ============================================================
# 2. CREDENTIALS
# ============================================================

def _load_api_key(env_var: str = "AI_GATEWAY_API_KEY") -> str:
    """
    Read the gateway credential, loading `.env` if needed.

    `python-dotenv` is optional at import time: if it is absent we still
    honour a credential already present in the environment.
    """

    key = os.getenv(env_var)

    if not key:
        try:
            from dotenv import load_dotenv

            load_dotenv(_repo_root() / ".env")

        except ImportError:
            pass

        key = os.getenv(env_var)

    if not key:
        raise EmbeddingUnavailableError(
            f"{env_var} is not set. R3 requires the AI Gateway "
            f"embeddings credential; define it in .env at the repo root."
        )

    return key


def _repo_root() -> Path:
    """`src/alpha/tools/retrieval/embeddings.py` -> repo root."""

    return Path(__file__).resolve().parents[4]


# ============================================================
# 3. THE CLIENT
# ============================================================

@dataclass
class GatewayEmbeddingClient:
    """
    Minimal client for `POST /v1/embeddings` on the AI Gateway.

    Verified models (dimensions in brackets):

        google/text-multilingual-embedding-002   [768]   <- default
        openai/text-embedding-3-small            [1536]
        cohere/embed-v4.0                        [1536]

    The default is the multilingual Google model: the corpus is French,
    much of it Quebec French, and it is the cheapest of the three per
    token at the smallest dimensionality, which also keeps the cache
    small.
    """

    model: str
    endpoint: str
    batch_size: int = 32
    timeout_s: float = 60.0
    env_var: str = "AI_GATEWAY_API_KEY"

    def embed(self, texts: list[str]) -> np.ndarray:
        """
        Embed texts in order, returning an (n, d) float32 array.

        Requests are batched at `batch_size`. Any transport or payload
        problem is re-raised as `EmbeddingUnavailableError`.
        """

        if not texts:
            return np.zeros((0, 0), dtype=np.float32)

        try:
            import requests

        except ImportError as error:  # pragma: no cover - requests ships with mlflow
            raise EmbeddingUnavailableError(
                "The `requests` package is required to reach the AI Gateway."
            ) from error

        key = _load_api_key(self.env_var)

        vectors: list[list[float]] = []

        for start in range(0, len(texts), self.batch_size):

            batch = texts[start : start + self.batch_size]

            try:
                response = requests.post(
                    self.endpoint,
                    headers={
                        "Authorization": f"Bearer {key}",
                        "Content-Type": "application/json",
                    },
                    json={"model": self.model, "input": batch},
                    timeout=self.timeout_s,
                )

            except Exception as error:
                raise EmbeddingUnavailableError(
                    f"Embedding request failed for model {self.model}: "
                    f"{type(error).__name__}."
                ) from error

            if response.status_code != 200:
                raise EmbeddingUnavailableError(
                    f"Embedding endpoint returned HTTP "
                    f"{response.status_code} for model {self.model}."
                )

            try:
                payload = response.json()
                rows = payload["data"]

            except Exception as error:
                raise EmbeddingUnavailableError(
                    "Embedding response was not the expected JSON shape."
                ) from error

            if len(rows) != len(batch):
                raise EmbeddingUnavailableError(
                    f"Embedding endpoint returned {len(rows)} vectors "
                    f"for {len(batch)} inputs."
                )

            # The API documents `index`; sorting on it defends against a
            # provider that reorders a batch.
            rows = sorted(rows, key=lambda row: row.get("index", 0))

            for row in rows:
                vectors.append(row["embedding"])

        matrix = np.asarray(vectors, dtype=np.float32)

        if matrix.ndim != 2 or matrix.shape[0] != len(texts):
            raise EmbeddingUnavailableError(
                f"Embedding matrix has shape {matrix.shape}, expected "
                f"({len(texts)}, d)."
            )

        return matrix


# ============================================================
# 4. NORMALIZED VECTOR MATH
# ============================================================

def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    """Scale each row to unit length, leaving zero rows alone."""

    if matrix.size == 0:
        return matrix

    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0

    return (matrix / norms).astype(np.float32)


# ============================================================
# 5. THE IN-MEMORY INDEX
# ============================================================

class EmbeddingIndex:
    """
    Unit-normalized embeddings of the distinct catalogue product names.

    Keyed on the *name*, not the offer: five stores selling
    "Lait 2 %" need one vector, and the retriever maps a matched name
    back to every offer that carries it. That is a cache-size
    optimisation only — offers are never merged downstream.

    Cosine similarity is a single matrix-vector product against
    unit-normalized rows, so a query costs one HTTP call plus an O(n*d)
    dot product: microseconds for n ~ 140.
    """

    CACHE_VERSION = 1

    def __init__(
        self,
        names: list[str],
        vectors: np.ndarray,
        model: str,
        cache_key: str,
        from_cache: bool,
    ) -> None:

        if vectors.shape[0] != len(names):
            raise EmbeddingUnavailableError(
                "Index built with mismatched names and vectors."
            )

        self.names = names
        self.vectors = vectors
        self.model = model
        self.cache_key = cache_key
        self.from_cache = from_cache

    # --------------------------------------------------------

    @property
    def dimensions(self) -> int:
        return int(self.vectors.shape[1]) if self.vectors.size else 0

    def __len__(self) -> int:
        return len(self.names)

    # --------------------------------------------------------
    # Building
    # --------------------------------------------------------

    @staticmethod
    def cache_key_for(names: list[str], model: str) -> str:
        """
        Content hash of what is being embedded, plus the model id.

        Order-insensitive by construction (names are sorted before
        hashing), so a catalogue whose files are read in a different
        order still hits the same cache entry.
        """

        payload = json.dumps(
            {
                "version": EmbeddingIndex.CACHE_VERSION,
                "model": model,
                "names": sorted(names),
            },
            ensure_ascii=False,
            sort_keys=True,
        )

        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    @classmethod
    def build(
        cls,
        names: list[str],
        *,
        client: GatewayEmbeddingClient,
        cache_dir: Path | None = None,
    ) -> "EmbeddingIndex":
        """
        Load the index from cache, or embed once and write the cache.

        Raises `EmbeddingUnavailableError` if the vectors are neither
        cached nor obtainable. It never returns a partial index.
        """

        if not names:
            raise EmbeddingUnavailableError(
                "Cannot build an embedding index over an empty catalogue."
            )

        names = sorted(set(names))

        key = cls.cache_key_for(names, client.model)

        cache_dir = (
            Path(cache_dir)
            if cache_dir is not None
            else _repo_root() / "runtime" / "cache"
        )

        cache_file = cache_dir / f"embeddings-{_slug(client.model)}-{key}.npz"

        # ---- Cache hit. ----

        if cache_file.is_file():

            try:
                payload = np.load(cache_file, allow_pickle=False)
                cached_names = [str(name) for name in payload["names"]]
                vectors = payload["vectors"].astype(np.float32)

            except Exception:
                cached_names, vectors = [], np.zeros((0, 0), dtype=np.float32)

            if cached_names == names and vectors.shape[0] == len(names):
                return cls(
                    names=names,
                    vectors=l2_normalize(vectors),
                    model=client.model,
                    cache_key=key,
                    from_cache=True,
                )

        # ---- Cache miss: embed once. ----

        vectors = l2_normalize(client.embed(names))

        cache_dir.mkdir(parents=True, exist_ok=True)

        np.savez_compressed(
            cache_file,
            names=np.asarray(names, dtype=object).astype("U"),
            vectors=vectors,
        )

        return cls(
            names=names,
            vectors=vectors,
            model=client.model,
            cache_key=key,
            from_cache=False,
        )

    # --------------------------------------------------------
    # Querying
    # --------------------------------------------------------

    def search(
        self,
        query_vector: np.ndarray,
        top_k: int,
        min_similarity: float,
    ) -> list[tuple[str, float]]:
        """
        Nearest product names by cosine similarity, best first.

        Ties break on the name so the ordering is reproducible rather
        than dependent on numpy's partition internals.
        """

        if len(self) == 0 or top_k <= 0:
            return []

        query = l2_normalize(query_vector.reshape(1, -1))[0]

        if query.shape[0] != self.dimensions:
            raise EmbeddingUnavailableError(
                f"Query vector has {query.shape[0]} dimensions, index "
                f"has {self.dimensions}."
            )

        similarities = self.vectors @ query

        ordered = sorted(
            (
                (self.names[position], float(similarities[position]))
                for position in range(len(self.names))
                if float(similarities[position]) >= min_similarity
            ),
            key=lambda item: (-item[1], item[0]),
        )

        return ordered[:top_k]


def _slug(text: str) -> str:
    """Filesystem-safe form of a model identifier."""

    return "".join(
        character if character.isalnum() else "-"
        for character in text
    ).strip("-")
