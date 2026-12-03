import json
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.db.database import Base
from app.db.models import Chunk, Dataset, EvaluationRun
from app.evaluation.metrics import (
    context_coverage,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from app.retrieval.dense import DenseEmbeddingRetriever
from app.retrieval.embeddings import (
    ControlledSemanticEmbeddingAdapter,
    DeterministicEmbeddingAdapter,
    SentenceTransformersEmbeddingAdapter,
)
from app.schemas.evaluations import EvaluationRequest
from app.services.evaluation_service import compare_evaluation_runs, run_retrieval_evaluation


@pytest.fixture
def memory_db():
    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    db = Session()
    try:
        yield db
    finally:
        db.close()


def test_lazy_model_loading_and_revision():
    adapter = SentenceTransformersEmbeddingAdapter(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        revision="v1.0-test",
    )
    # Model and dimension must NOT be loaded upon instantiation
    assert adapter._model is None
    assert adapter.model_name == "sentence-transformers/all-MiniLM-L6-v2"
    assert adapter.revision == "v1.0-test"


def test_embedding_normalization():
    # 1. Deterministic adapter vectors must be strictly L2-normalized
    det_adapter = DeterministicEmbeddingAdapter(dimension=128)
    vecs = det_adapter.embed_documents(["hello world", "information retrieval systems", ""])
    for v in vecs[:2]:
        norm = np.linalg.norm(np.array(v, dtype=np.float32))
        assert norm == pytest.approx(1.0, rel=1e-5)

    # 2. Controlled semantic adapter vectors must be strictly L2-normalized
    controlled = ControlledSemanticEmbeddingAdapter(
        topic_vectors={"security": [1.0, 0.0, 0.0]},
        topic_keywords={"security": ["encryption", "security"]},
        dimension=3,
    )
    c_vec = controlled.embed_query("data encryption security protocol")
    norm_c = np.linalg.norm(np.array(c_vec, dtype=np.float32))
    assert norm_c == pytest.approx(1.0, rel=1e-5)


def test_real_adapter_interface_with_mocked_sentence_transformer(monkeypatch):
    mock_model_instance = MagicMock()
    mock_model_instance.get_sentence_embedding_dimension.return_value = 4
    # Simulate normalized output vectors from encode()
    mock_model_instance.encode.return_value = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )

    fake_module = MagicMock()
    fake_module.SentenceTransformer.return_value = mock_model_instance
    monkeypatch.setitem(__import__("sys").modules, "sentence_transformers", fake_module)

    adapter = SentenceTransformersEmbeddingAdapter(
        model_name="mocked-st-model",
        revision="commit-abc",
    )
    assert adapter.dimension == 4
    assert adapter.revision == "commit-abc"

    docs = ["doc one", "doc two"]
    embeddings = adapter.embed_documents(docs)
    assert len(embeddings) == 2
    assert len(embeddings[0]) == 4

    # Verify normalize_embeddings=True was passed to SentenceTransformer.encode()
    mock_model_instance.encode.assert_called_with(
        docs,
        convert_to_numpy=True,
        show_progress_bar=False,
        normalize_embeddings=True,
    )


def test_semantic_retrieval_and_distractor_separation():
    controlled = ControlledSemanticEmbeddingAdapter(
        topic_vectors={
            "wellness": [1.0, 0.0, 0.0],
            "aviation": [0.2, 0.9, 0.0],
        },
        topic_keywords={
            "wellness": ["therapy", "counseling", "mental health"],
            "aviation": ["international flight", "business class", "airlines"],
        },
        dimension=3,
    )

    chunks = [
        {
            "id": "c_wellness",
            "document_id": "d1",
            "text": "Confidential therapy and mental health support",
        },
        {
            "id": "c_aviation",
            "document_id": "d2",
            "text": "International flight booking in business class",
        },
    ]
    retriever = DenseEmbeddingRetriever(chunks, embedding_adapter=controlled)

    # Paraphrased query with no direct word overlap with chunk 1 text
    res = retriever.search("accessing psychological counseling", top_k=2)
    assert len(res) == 2
    assert res[0]["id"] == "c_wellness"
    assert res[0]["score"] == pytest.approx(1.0)
    assert res[1]["id"] == "c_aviation"
    assert 0.0 < res[1]["score"] < 0.3


def test_benchmark_dataset_integrity():
    dataset_path = Path("benchmark/benchmark_dataset_v1.json")
    assert dataset_path.exists(), "Benchmark dataset file must exist"

    raw = json.loads(dataset_path.read_text(encoding="utf-8"))
    assert raw["version"] == "1.0.0"
    assert len(raw["cases"]) == 10

    case_ids = [c["case_id"] for c in raw["cases"]]
    assert len(case_ids) == len(set(case_ids)), "All case_ids must be strictly unique"

    for c in raw["cases"]:
        assert "question" in c and len(c["question"]) > 0
        assert "category" in c
        if c["category"] == "no_relevant_result":
            assert c["relevant_chunk_ids"] == []
            assert c["relevant_document_ids"] == []
            assert c["reference_context"] is None
        else:
            assert len(c["relevant_chunk_ids"]) > 0
            # Ensure stable chunk naming format: doc_id_cXXXX
            assert all("_c" in cid for cid in c["relevant_chunk_ids"])


def test_metric_edge_cases():
    # 1. Unlabelled case returns None
    assert recall_at_k(["c1"], [], k=1) is None
    assert precision_at_k(["c1"], [], k=1) is None
    assert reciprocal_rank(["c1"], []) is None
    assert ndcg_at_k(["c1"], [], k=1) is None
    assert context_coverage(["any text"], None) is None

    # 2. Precision@K penalizes under-retrieval
    assert precision_at_k(["c1"], ["c1"], k=5) == pytest.approx(1 / 5)

    # 3. Reciprocal rank returns 0.0 when relevant item is not in retrieved list
    assert reciprocal_rank(["c2", "c3"], ["c1"]) == 0.0

    # 4. nDCG@K returns 0.0 when none of the retrieved items are relevant
    assert ndcg_at_k(["c2", "c3"], ["c1"], k=2) == 0.0


def test_comparison_endpoint_reliability(memory_db):
    ds = Dataset(id="ds-comp", name="comp-test", version="1.0.0", cases=[])
    memory_db.add(ds)

    # Run 1: baseline with 0.0 MRR
    run1 = EvaluationRun(
        id="run-1",
        dataset_id="ds-comp",
        status="completed",
        config={"top_k": 3, "retriever": "bm25"},
        summary={"recall_at_k": 0.0, "mrr": 0.0, "ndcg_at_k": 0.5},
        case_results=[],
    )
    # Run 2: candidate with 0.8 MRR
    run2 = EvaluationRun(
        id="run-2",
        dataset_id="ds-comp",
        status="completed",
        config={"top_k": 3, "retriever": "hybrid"},
        summary={"recall_at_k": 1.0, "mrr": 0.8, "ndcg_at_k": 0.5},
        case_results=[],
    )
    memory_db.add_all([run1, run2])
    memory_db.commit()

    res = compare_evaluation_runs(memory_db, ["run-1", "run-2"])
    # Division by zero: relative delta must be None (not an undefined percentage or error)
    assert res["relative_deltas"]["mrr"] is None
    assert any(
        "relative improvement is undefined because baseline score is 0.0" in w
        for w in res["warnings"]
    )
    # Identical non-zero metrics: relative delta must be 0.0
    assert res["relative_deltas"]["ndcg_at_k"] == 0.0
    assert res["all_same_dataset"] is True
    assert res["all_same_top_k"] is True


def test_comparison_different_datasets_and_top_k_warnings(memory_db):
    ds1 = Dataset(id="ds-1", name="d1", version="1.0.0", cases=[])
    ds2 = Dataset(id="ds-2", name="d2", version="1.0.0", cases=[])
    memory_db.add_all([ds1, ds2])

    run_diff_ds = EvaluationRun(
        id="run-diff-1",
        dataset_id="ds-1",
        status="completed",
        config={"top_k": 3},
        summary={"recall_at_k": 0.8},
        case_results=[],
    )
    run_diff_topk = EvaluationRun(
        id="run-diff-2",
        dataset_id="ds-2",
        status="completed",
        config={"top_k": 10},
        summary={"recall_at_k": 0.9},
        case_results=[],
    )
    memory_db.add_all([run_diff_ds, run_diff_topk])
    memory_db.commit()

    res = compare_evaluation_runs(memory_db, ["run-diff-1", "run-diff-2"])
    assert res["all_same_dataset"] is False
    assert res["all_same_top_k"] is False
    # Relative deltas must be disabled across different datasets
    assert res["relative_deltas"] is None
    assert any("different datasets" in w for w in res["warnings"])
    assert any("different top_k" in w for w in res["warnings"])


def test_comparison_missing_run_id_raises(memory_db):
    with pytest.raises(ValueError, match="Evaluation runs not found"):
        compare_evaluation_runs(memory_db, ["non-existent-1", "non-existent-2"])


def test_experiment_config_persistence_and_reproducibility(memory_db):
    ds = Dataset(
        id="ds-repro",
        name="repro-dataset",
        version="2.1.0",
        cases=[
            {
                "case_id": "c1",
                "question": "What is the policy?",
                "reference_context": "The policy is standard.",
                "relevant_chunk_ids": ["chunk-1"],
            }
        ],
    )
    chunk = Chunk(
        id="chunk-1",
        document_id="doc-1",
        chunk_index=0,
        text="The policy is standard and applied to all.",
        token_count=8,
    )
    memory_db.add_all([ds, chunk])
    memory_db.commit()

    req = EvaluationRequest(dataset_id="ds-repro", top_k=5, retriever_type="bm25")

    # Run 1
    run_a = run_retrieval_evaluation(memory_db, ds, req)
    # Run 2
    run_b = run_retrieval_evaluation(memory_db, ds, req)

    # 1. Config metadata persistence
    cfg = run_a.config
    assert cfg["retriever"] == "bm25"
    assert cfg["top_k"] == 5
    assert cfg["dataset_version"] == "2.1.0"
    assert cfg["chunking"]["strategy"] == "character-window"
    assert "timestamp" in cfg
    assert cfg["metrics_version"] == "1.0.0"

    # 2. Strict reproducibility: exact scores must match
    assert run_a.summary["recall_at_k"] == run_b.summary["recall_at_k"]
    assert run_a.summary["mrr"] == run_b.summary["mrr"]
    assert (
        run_a.case_results[0]["retrieved"][0]["score"]
        == run_b.case_results[0]["retrieved"][0]["score"]
    )
