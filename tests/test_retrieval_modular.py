import pytest

from app.retrieval.base import Retriever
from app.retrieval.bm25 import BM25PlusRetriever
from app.retrieval.dense import DenseEmbeddingRetriever
from app.retrieval.embeddings import (
    DeterministicEmbeddingAdapter,
    EmbeddingAdapter,
    SentenceTransformersEmbeddingAdapter,
    cosine_similarity,
)
from app.retrieval.hybrid import HybridRetriever


class MockEmbeddingAdapter(EmbeddingAdapter):
    """Predictable mock embedding adapter for mathematical and unit tests."""

    def __init__(
        self, mapping: dict[str, list[float]], model_name: str = "mock-dim-3", dimension: int = 3
    ):
        self._mapping = mapping
        self._model_name = model_name
        self._dim = dimension

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int:
        return self._dim

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._mapping.get(t, [0.0] * self._dim) for t in texts]

    def embed_query(self, query: str) -> list[float]:
        return self._mapping.get(query, [0.0] * self._dim)


def test_retriever_protocol_conformance():
    chunks = [{"id": "c1", "document_id": "d1", "text": "hello world"}]
    adapter = DeterministicEmbeddingAdapter(dimension=16)

    bm25 = BM25PlusRetriever(chunks)
    dense = DenseEmbeddingRetriever(chunks, embedding_adapter=adapter)
    hybrid = HybridRetriever(bm25, dense)

    assert isinstance(bm25, Retriever)
    assert isinstance(dense, Retriever)
    assert isinstance(hybrid, Retriever)


def test_cosine_similarity_edge_cases():
    assert cosine_similarity([1.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)
    assert cosine_similarity([1.0, 0.0], [-1.0, 0.0]) == pytest.approx(-1.0)
    assert cosine_similarity([0.0, 0.0], [1.0, 1.0]) == 0.0  # Zero vector
    assert cosine_similarity([1.0], [1.0, 2.0]) == 0.0  # Mismatched length


def test_dense_retrieval_ranking_and_similarity():
    # Setup mock vectors where query is closest to chunk 2
    mock_vectors = {
        "cat sitting on a mat": [1.0, 0.0, 0.0],
        "astrophysics deep space exploration": [0.0, 1.0, 0.0],
        "feline rested on rug": [0.9, 0.1, 0.0],
        "cat query": [1.0, 0.0, 0.0],
    }
    adapter = MockEmbeddingAdapter(mock_vectors, dimension=3)

    chunks = [
        {"id": "c1", "document_id": "d1", "text": "cat sitting on a mat"},
        {"id": "c2", "document_id": "d2", "text": "astrophysics deep space exploration"},
        {"id": "c3", "document_id": "d3", "text": "feline rested on rug"},
    ]
    retriever = DenseEmbeddingRetriever(chunks, embedding_adapter=adapter)

    results = retriever.search("cat query", top_k=2)
    assert len(results) == 2
    assert results[0]["id"] == "c1"
    assert results[0]["score"] == pytest.approx(1.0)
    assert results[1]["id"] == "c3"
    assert results[1]["score"] > 0.8


def test_dense_retrieval_empty_corpus_and_no_match():
    adapter = DeterministicEmbeddingAdapter(dimension=16)
    empty_retriever = DenseEmbeddingRetriever([], embedding_adapter=adapter)
    assert empty_retriever.search("test query") == []

    chunks = [{"id": "c1", "document_id": "d1", "text": "something"}]
    retriever = DenseEmbeddingRetriever(chunks, embedding_adapter=adapter)
    assert retriever.search("", top_k=5) == []
    assert retriever.search("query", top_k=0) == []


def test_dense_retrieval_model_and_dim_mismatch_guards():
    adapter = MockEmbeddingAdapter({}, model_name="model-A", dimension=3)
    chunks_wrong_model = [
        {
            "id": "c1",
            "document_id": "d1",
            "text": "text",
            "embedding": [1.0, 0.0, 0.0],
            "embedding_model": "model-B",
        }
    ]
    with pytest.raises(ValueError, match="Incompatible embedding model"):
        DenseEmbeddingRetriever(chunks_wrong_model, embedding_adapter=adapter)

    chunks_wrong_dim = [
        {
            "id": "c1",
            "document_id": "d1",
            "text": "text",
            "embedding": [1.0, 0.0],
            "embedding_model": "model-A",
        }
    ]
    with pytest.raises(ValueError, match="Incompatible embedding dimension"):
        DenseEmbeddingRetriever(chunks_wrong_dim, embedding_adapter=adapter)


def test_rrf_correctness_and_weighting():
    # Create two dummy retrievers with explicit ranked outputs
    class DummyRetriever:
        def __init__(self, ranked_ids: list[str]):
            self.ranked_ids = ranked_ids

        def search(self, query: str, top_k: int = 5) -> list[dict]:
            return [
                {"id": cid, "document_id": f"doc-{cid}", "text": f"text-{cid}", "score": 10.0 - i}
                for i, cid in enumerate(self.ranked_ids[:top_k])
            ]

    # Retriever A ranks: [c1, c2]
    # Retriever B ranks: [c2, c1]
    ret_a = DummyRetriever(["c1", "c2"])
    ret_b = DummyRetriever(["c2", "c1"])

    # Equal weights (w_a = 1.0, w_b = 1.0, k = 60)
    # RRF score for c1 = 1/(60+1) + 1/(60+2) = 1/61 + 1/62 = 0.0163934 + 0.016129 = 0.032522
    # RRF score for c2 = 1/(60+2) + 1/(60+1) = 0.032522
    hybrid_equal = HybridRetriever(ret_a, ret_b, rrf_k=60, bm25_weight=1.0, dense_weight=1.0)
    res_equal = hybrid_equal.search("query", top_k=2)
    assert len(res_equal) == 2
    assert res_equal[0]["score"] == pytest.approx(1 / 61 + 1 / 62)
    assert res_equal[1]["score"] == pytest.approx(1 / 61 + 1 / 62)

    # Weighted: BM25 (ret_a) weighted 2.0x, Dense (ret_b) weighted 1.0x
    # Score c1 = 2/(61) + 1/(62) = 0.0327868 + 0.016129 = 0.0489158
    # Score c2 = 2/(62) + 1/(61) = 0.032258 + 0.0163934 = 0.0486514
    # c1 must strictly rank higher than c2!
    hybrid_weighted = HybridRetriever(ret_a, ret_b, rrf_k=60, bm25_weight=2.0, dense_weight=1.0)
    res_weighted = hybrid_weighted.search("query", top_k=2)
    assert res_weighted[0]["id"] == "c1"
    assert res_weighted[1]["id"] == "c2"
    assert res_weighted[0]["score"] > res_weighted[1]["score"]


def test_hybrid_invalid_parameters():
    dummy = BM25PlusRetriever([])
    with pytest.raises(ValueError, match="rrf_k must be an integer >= 1"):
        HybridRetriever(dummy, dummy, rrf_k=0)
    with pytest.raises(ValueError, match="Weights must be non-negative"):
        HybridRetriever(dummy, dummy, bm25_weight=-1.0)
    with pytest.raises(ValueError, match="At least one retriever weight must be positive"):
        HybridRetriever(dummy, dummy, bm25_weight=0.0, dense_weight=0.0)


def test_sentence_transformers_lazy_loading():
    # Instantiate adapter; verify model is not loaded upon creation
    adapter = SentenceTransformersEmbeddingAdapter(model_name="all-MiniLM-L6-v2")
    assert adapter._model is None
    assert adapter.model_name == "all-MiniLM-L6-v2"
