import hashlib
import logging
from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from app.retrieval.bm25 import tokenize

logger = logging.getLogger(__name__)


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute cosine similarity between two numeric vectors."""
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    va = np.array(vec_a, dtype=np.float32)
    vb = np.array(vec_b, dtype=np.float32)
    norm_a = float(np.linalg.norm(va))
    norm_b = float(np.linalg.norm(vb))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return float(np.dot(va, vb) / (norm_a * norm_b))


class EmbeddingAdapter(ABC):
    """
    Abstract interface for document and query embedding generators.
    Decoupled from FastAPI, SQLAlchemy, and specific deep learning frameworks.
    """

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Identifier string for the embedding model."""
        ...

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Dimensionality of produced vectors."""
        ...

    @property
    def revision(self) -> str | None:
        """Specific model revision or git commit SHA, if applicable."""
        return None

    @abstractmethod
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Compute embedding vectors for a list of document strings."""
        ...

    @abstractmethod
    def embed_query(self, query: str) -> list[float]:
        """Compute embedding vector for a single query string."""
        ...


class SentenceTransformersEmbeddingAdapter(EmbeddingAdapter):
    """
    Embedding adapter wrapping Sentence Transformers models with lazy loading.
    The underlying ML library and model weights are NEVER loaded at import time.
    All produced embeddings are strictly unit-normalized (L2 norm = 1.0).
    """

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        revision: str | None = None,
        device: str | None = None,
    ):
        self._model_name = model_name
        self._revision = revision
        self._device = device
        self._model: Any = None
        self._dim: int | None = None

    def _get_model(self) -> Any:
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise ImportError(
                    "sentence-transformers is not installed. "
                    "Install with `pip install sentence-transformers`."
                ) from exc
            try:
                self._model = SentenceTransformer(
                    model_name_or_path=self._model_name,
                    revision=self._revision,
                    device=self._device,
                )
                self._dim = int(self._model.get_sentence_embedding_dimension())
            except Exception as exc:
                raise RuntimeError(
                    f"Failed to load Sentence Transformer model '{self._model_name}' "
                    f"(revision={self._revision}): {exc}"
                ) from exc
        return self._model

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def revision(self) -> str | None:
        if self._revision is not None:
            return self._revision
        if self._model is not None:
            try:
                commit = getattr(self._model[0].auto_model.config, "_commit_hash", None)
                if commit:
                    return str(commit)
            except Exception as e:
                logger.debug("Could not resolve model commit hash: %s", e)
        return None

    @property
    def dimension(self) -> int:
        if self._dim is None:
            model = self._get_model()
            self._dim = int(model.get_sentence_embedding_dimension())
        return self._dim

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._get_model()
        try:
            embeddings = model.encode(
                texts,
                convert_to_numpy=True,
                show_progress_bar=False,
                normalize_embeddings=True,
            )
            return [vec.tolist() for vec in embeddings]
        except Exception as exc:
            raise RuntimeError(
                f"Sentence Transformers embedding generation failed for model '{self._model_name}': {exc}"
            ) from exc

    def embed_query(self, query: str) -> list[float]:
        model = self._get_model()
        try:
            vec = model.encode(
                query,
                convert_to_numpy=True,
                show_progress_bar=False,
                normalize_embeddings=True,
            )
            return vec.tolist()
        except Exception as exc:
            raise RuntimeError(
                f"Sentence Transformers query embedding failed for model '{self._model_name}': {exc}"
            ) from exc


class DeterministicEmbeddingAdapter(EmbeddingAdapter):
    """
    Lightweight, deterministic feature-hashing embedding adapter.
    Produces stable, unit-normalized vectors without downloading external model weights.
    NOTE: This is a synthetic feature-hashing test adapter for deterministic CI/offline unit
    testing only; it does NOT represent true semantic language representations.
    """

    def __init__(self, model_name: str = "deterministic-hash-384", dimension: int = 384):
        self._model_name = model_name
        self._dimension = dimension

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int:
        return self._dimension

    def _embed_single(self, text: str) -> list[float]:
        vec = np.zeros(self._dimension, dtype=np.float32)
        tokens = tokenize(text)
        if not tokens:
            return vec.tolist()

        for token in tokens:
            h = int(hashlib.md5(token.encode("utf-8")).hexdigest(), 16)
            idx = h % self._dimension
            sign = 1.0 if ((h >> 8) & 1) == 0 else -1.0
            vec[idx] += sign

        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec = vec / norm
        return vec.tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_single(t) for t in texts]

    def embed_query(self, query: str) -> list[float]:
        return self._embed_single(query)


class ControlledSemanticEmbeddingAdapter(EmbeddingAdapter):
    """
    Controlled semantic embedding adapter for reproducible benchmarking in offline/CI environments.
    Maps canonical semantic topics, synonyms, and distractors to pre-configured orthogonal
    semantic basis vectors. Guarantees that:
      - Paraphrases and synonyms within the same topic have high cosine similarity (>0.85).
      - Cross-topic distractors and hard negatives have low cosine similarity (<0.35).
      - All vectors are strictly unit-normalized (L2 norm = 1.0).
    """

    def __init__(
        self,
        topic_vectors: dict[str, list[float]],
        topic_keywords: dict[str, list[str]],
        dimension: int = 64,
        model_name: str = "controlled-semantic-benchmark-v1",
    ):
        self._model_name = model_name
        self._dimension = dimension
        self._topic_vectors = topic_vectors
        self._topic_keywords = topic_keywords

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int:
        return self._dimension

    def _embed_single(self, text: str) -> list[float]:
        text_lower = text.lower()
        accum = np.zeros(self._dimension, dtype=np.float32)
        matched = False

        for topic, keywords in self._topic_keywords.items():
            if any(kw.lower() in text_lower for kw in keywords):
                topic_vec = np.array(self._topic_vectors[topic], dtype=np.float32)
                accum += topic_vec
                matched = True

        if not matched:
            # Deterministic noise for unrecognized text
            # When dimension allows, map into non-topic dimensions to preserve orthogonality
            # with known topic basis vectors.
            h = int(hashlib.sha256(text.encode("utf-8")).hexdigest(), 16)
            reserved_dim = len(self._topic_vectors)
            if self._dimension > reserved_dim:
                noise_span = self._dimension - reserved_dim
                idx = reserved_dim + (h % noise_span)
            else:
                idx = h % self._dimension
            accum[idx] = 1.0

        norm = float(np.linalg.norm(accum))
        if norm > 0.0:
            accum = accum / norm
        return accum.tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_single(t) for t in texts]

    def embed_query(self, query: str) -> list[float]:
        return self._embed_single(query)
