import pytest

from app.evaluation.metrics import (
    context_coverage,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)


def test_retrieval_metrics():
    retrieved = ["a", "x", "b"]
    relevant = ["a", "b"]
    assert recall_at_k(retrieved, relevant, 3) == 1.0
    assert precision_at_k(retrieved, relevant, 3) == pytest.approx(2 / 3)
    assert reciprocal_rank(retrieved, relevant) == 1.0
    assert 0 < ndcg_at_k(retrieved, relevant, 3) <= 1.0


def test_unlabelled_case_returns_none():
    assert recall_at_k(["a"], [], 1) is None
    assert precision_at_k(["a"], [], 1) is None
    assert reciprocal_rank(["a"], []) is None
    assert ndcg_at_k(["a"], [], 1) is None


def test_context_coverage():
    score = context_coverage(
        ["employees receive 18 annual leave days"], "employees receive 18 days annual leave"
    )
    assert score is not None and score > 0.5
    assert context_coverage(["some text"], None) is None
    assert context_coverage(["some text"], "   ") is None
    assert context_coverage(["some text"], "!!!") is None


def test_metric_boundary_empty_retrieved_results():
    assert recall_at_k([], ["c1"], 5) == 0.0
    assert precision_at_k([], ["c1"], 5) == 0.0
    assert reciprocal_rank([], ["c1"]) == 0.0
    assert ndcg_at_k([], ["c1"], 5) == 0.0


def test_metric_boundary_duplicate_retrieved_chunks():
    """Recall deduplicates retrieved IDs; precision and nDCG evaluate positionally."""
    retrieved = ["c1", "c1", "c2"]
    relevant = ["c1", "c2"]
    assert recall_at_k(retrieved, relevant, 3) == 1.0
    # Positional count in top-3: all 3 slots are in relevant -> 3 / 3 = 1.0
    assert precision_at_k(retrieved, relevant, 3) == 1.0
    assert reciprocal_rank(retrieved, relevant) == 1.0
    assert ndcg_at_k(retrieved, relevant, 3) > 1.0  # positional DCG without dedup


def test_metric_boundary_duplicate_relevant_ids():
    assert recall_at_k(["c1"], ["c1", "c1"], 5) == 1.0
    assert precision_at_k(["c1"], ["c1", "c1"], 5) == pytest.approx(1 / 5)
    assert reciprocal_rank(["c1"], ["c1", "c1"]) == 1.0
    assert ndcg_at_k(["c1"], ["c1", "c1"], 5) == 1.0


def test_metric_boundary_k_zero_and_k_exceeds_results():
    assert recall_at_k(["c1"], ["c1"], 0) == 0.0
    assert precision_at_k(["c1"], ["c1"], 0) == 0.0
    assert ndcg_at_k(["c1"], ["c1"], 0) == 0.0

    # K > available results: Precision@K uses K (10) as denominator
    assert recall_at_k(["c1"], ["c1"], 10) == 1.0
    assert precision_at_k(["c1"], ["c1"], 10) == pytest.approx(0.1)


def test_metric_boundary_no_relevant_in_top_k_and_multiple_ranks():
    assert recall_at_k(["d1", "d2", "c1"], ["c1"], 2) == 0.0
    assert precision_at_k(["d1", "d2", "c1"], ["c1"], 2) == 0.0
    assert ndcg_at_k(["d1", "d2", "c1"], ["c1"], 2) == 0.0

    retrieved = ["x", "r1", "y", "r2"]
    relevant = ["r1", "r2"]
    assert recall_at_k(retrieved, relevant, 4) == 1.0
    assert precision_at_k(retrieved, relevant, 4) == pytest.approx(0.5)
    assert reciprocal_rank(retrieved, relevant) == pytest.approx(0.5)
    assert 0.0 < ndcg_at_k(retrieved, relevant, 4) < 1.0
