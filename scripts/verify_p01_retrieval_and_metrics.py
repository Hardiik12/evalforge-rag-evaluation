#!/usr/bin/env python3
"""EvalForge Project 01 - Retrieval Engine & Metric Boundary Verification Script.

Tests BM25+, Dense (Sentence Transformers), and Hybrid (RRF) retrieval modes on a
controlled corpus, and verifies all boundary edge cases for IR metrics.
"""

import json
import os

from app.evaluation.metrics import (
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from app.retrieval.bm25 import BM25PlusRetriever
from app.retrieval.dense import DenseEmbeddingRetriever
from app.retrieval.embeddings import (
    SentenceTransformersEmbeddingAdapter,
)
from app.retrieval.hybrid import HybridRetriever


def log(msg: str):
    print(f"[P01-RETRIEVAL-AUDIT] {msg}")

def main():
    log("==================================================================")
    log("EvalForge Project 01 - Retrieval Engine & Metric Boundary Audit")
    log("==================================================================")

    # 1. Controlled Corpus Definition
    corpus = [
        {
            "id": "chunk_01",
            "text": "EvalForge uses BM25Plus for lexical keyword search over documents and chunks.",
            "topic": "lexical"
        },
        {
            "id": "chunk_02",
            "text": "Dense semantic retrieval uses vector embeddings and cosine similarity to find relevant passages.",
            "topic": "dense"
        },
        {
            "id": "chunk_03",
            "text": "Reciprocal Rank Fusion combines lexical and dense ranking orders into a unified hybrid result.",
            "topic": "hybrid"
        },
        {
            "id": "chunk_04",
            "text": "PostgreSQL provides relational storage with jsonb and pgvector extensions for scalable retrieval.",
            "topic": "database"
        },
        {
            "id": "chunk_05",
            "text": "Natural language inference verifies factual consistency between claims and reference contexts.",
            "topic": "verification"
        }
    ]

    query = "How does hybrid retrieval combine lexical keyword search and semantic vector embeddings?"
    relevant_ids = ["chunk_03", "chunk_01", "chunk_02"]

    # 2. Test BM25+
    log("Step 1: Testing BM25+ Lexical Retriever...")
    bm25 = BM25PlusRetriever(corpus)
    bm25_res = bm25.search(query, top_k=3)
    bm25_retrieved_ids = [r["id"] for r in bm25_res]
    bm25_recall = recall_at_k(bm25_retrieved_ids, relevant_ids, k=3)
    bm25_precision = precision_at_k(bm25_retrieved_ids, relevant_ids, k=3)
    bm25_mrr = reciprocal_rank(bm25_retrieved_ids, relevant_ids)
    bm25_ndcg = ndcg_at_k(bm25_retrieved_ids, relevant_ids, k=3)
    log(f"BM25+ Retrieved: {bm25_retrieved_ids}")
    log(f"BM25+ Metrics: Recall@3={bm25_recall:.3f}, Precision@3={bm25_precision:.3f}, MRR={bm25_mrr:.3f}, nDCG@3={bm25_ndcg:.3f}")

    # 3. Test Dense Retrieval (Live Sentence Transformers)
    log("Step 2: Testing Dense Semantic Retriever (SentenceTransformers all-MiniLM-L6-v2)...")
    st_adapter = SentenceTransformersEmbeddingAdapter("all-MiniLM-L6-v2")
    dense = DenseEmbeddingRetriever(corpus, embedding_adapter=st_adapter)
    dense_res = dense.search(query, top_k=3)
    dense_retrieved_ids = [r["id"] for r in dense_res]
    dense_recall = recall_at_k(dense_retrieved_ids, relevant_ids, k=3)
    dense_precision = precision_at_k(dense_retrieved_ids, relevant_ids, k=3)
    dense_mrr = reciprocal_rank(dense_retrieved_ids, relevant_ids)
    dense_ndcg = ndcg_at_k(dense_retrieved_ids, relevant_ids, k=3)
    log(f"Dense Retrieved: {dense_retrieved_ids}")
    log(f"Dense Metrics: Recall@3={dense_recall:.3f}, Precision@3={dense_precision:.3f}, MRR={dense_mrr:.3f}, nDCG@3={dense_ndcg:.3f}")

    # 4. Test Hybrid Retrieval (RRF)
    log("Step 3: Testing Hybrid Retriever (RRF bm25_weight=1.0, dense_weight=1.0, rrf_k=60)...")
    hybrid = HybridRetriever(bm25, dense, rrf_k=60, bm25_weight=1.0, dense_weight=1.0)
    hybrid_res = hybrid.search(query, top_k=3)
    hybrid_retrieved_ids = [r["id"] for r in hybrid_res]
    hybrid_recall = recall_at_k(hybrid_retrieved_ids, relevant_ids, k=3)
    hybrid_precision = precision_at_k(hybrid_retrieved_ids, relevant_ids, k=3)
    hybrid_mrr = reciprocal_rank(hybrid_retrieved_ids, relevant_ids)
    hybrid_ndcg = ndcg_at_k(hybrid_retrieved_ids, relevant_ids, k=3)
    log(f"Hybrid Retrieved: {hybrid_retrieved_ids}")
    log(f"Hybrid Metrics: Recall@3={hybrid_recall:.3f}, Precision@3={hybrid_precision:.3f}, MRR={hybrid_mrr:.3f}, nDCG@3={hybrid_ndcg:.3f}")

    engines_data = {
        "controlled_corpus_size": len(corpus),
        "test_query": query,
        "ground_truth_relevant_ids": relevant_ids,
        "engines": {
            "bm25_plus": {
                "algorithm": "BM25+ (Lv & Zhai 2011)",
                "adapter": "Pure Python BM25PlusRetriever",
                "retrieved_ids": bm25_retrieved_ids,
                "ranking_order": [r["id"] for r in bm25_res],
                "scores": [r["score"] for r in bm25_res],
                "metrics": {
                    "recall_at_3": bm25_recall,
                    "precision_at_3": bm25_precision,
                    "mrr": bm25_mrr,
                    "ndcg_at_3": bm25_ndcg
                }
            },
            "dense_semantic": {
                "algorithm": "Cosine Similarity over Vector Embeddings",
                "adapter": "SentenceTransformersEmbeddingAdapter",
                "model_name": "all-MiniLM-L6-v2",
                "dimension": st_adapter.dimension,
                "retrieved_ids": dense_retrieved_ids,
                "ranking_order": [r["id"] for r in dense_res],
                "scores": [r["score"] for r in dense_res],
                "metrics": {
                    "recall_at_3": dense_recall,
                    "precision_at_3": dense_precision,
                    "mrr": dense_mrr,
                    "ndcg_at_3": dense_ndcg
                }
            },
            "hybrid_rrf": {
                "algorithm": "Reciprocal Rank Fusion (Cormack et al. 2009)",
                "adapter": "HybridRetriever (fusing BM25+ and Dense)",
                "config": {"bm25_weight": 1.0, "dense_weight": 1.0, "rrf_k": 60},
                "retrieved_ids": hybrid_retrieved_ids,
                "ranking_order": [r["id"] for r in hybrid_res],
                "scores": [r["score"] for r in hybrid_res],
                "metrics": {
                    "recall_at_3": hybrid_recall,
                    "precision_at_3": hybrid_precision,
                    "mrr": hybrid_mrr,
                    "ndcg_at_3": hybrid_ndcg
                }
            }
        }
    }

    # 5. Metric Boundary Verification
    log("Step 4: Executing Metric Boundary Edge Case Suite...")
    boundary_cases = []

    # Case 1: Empty retrieved results
    c1_rec = recall_at_k([], ["c1"], k=5)
    c1_prec = precision_at_k([], ["c1"], k=5)
    c1_mrr = reciprocal_rank([], ["c1"])
    c1_ndcg = ndcg_at_k([], ["c1"], k=5)
    boundary_cases.append({
        "case": "Empty retrieved results",
        "input": {"retrieved": [], "relevant": ["c1"], "k": 5},
        "expected": {"recall": 0.0, "precision": 0.0, "mrr": 0.0, "ndcg": 0.0},
        "actual": {"recall": c1_rec, "precision": c1_prec, "mrr": c1_mrr, "ndcg": c1_ndcg},
        "verdict": "PASS" if (c1_rec == 0.0 and c1_prec == 0.0 and c1_mrr == 0.0 and c1_ndcg == 0.0) else "FAIL"
    })

    # Case 2: Empty relevant-document sets
    c2_rec = recall_at_k(["c1"], [], k=5)
    c2_prec = precision_at_k(["c1"], [], k=5)
    c2_mrr = reciprocal_rank(["c1"], [])
    c2_ndcg = ndcg_at_k(["c1"], [], k=5)
    boundary_cases.append({
        "case": "Empty relevant-document sets (unlabelled)",
        "input": {"retrieved": ["c1"], "relevant": [], "k": 5},
        "expected": {"recall": None, "precision": None, "mrr": None, "ndcg": None},
        "actual": {"recall": c2_rec, "precision": c2_prec, "mrr": c2_mrr, "ndcg": c2_ndcg},
        "explanation": "When relevant set is empty, case is unlabelled ground-truth; returns None so it does not distort mean metrics.",
        "verdict": "PASS" if (c2_rec is None and c2_prec is None and c2_mrr is None and c2_ndcg is None) else "FAIL"
    })

    # Case 3: Missing relevance labels (relevant is None or empty)
    c3_rec = recall_at_k(["c1"], [], k=3)
    boundary_cases.append({
        "case": "Missing relevance labels",
        "input": {"retrieved": ["c1"], "relevant": [], "k": 3},
        "expected": {"recall": None},
        "actual": {"recall": c3_rec},
        "verdict": "PASS" if c3_rec is None else "FAIL"
    })

    # Case 4: Duplicate retrieved chunks
    c4_rec = recall_at_k(["c1", "c1", "c2"], ["c1", "c2"], k=3)
    c4_prec = precision_at_k(["c1", "c1", "c2"], ["c1", "c2"], k=3)
    c4_mrr = reciprocal_rank(["c1", "c1", "c2"], ["c1"])
    boundary_cases.append({
        "case": "Duplicate retrieved chunks",
        "input": {"retrieved": ["c1", "c1", "c2"], "relevant": ["c1", "c2"], "k": 3},
        "expected": {"recall": 1.0, "precision": 1.0, "mrr": 1.0},
        "actual": {"recall": c4_rec, "precision": c4_prec, "mrr": c4_mrr},
        "explanation": "Recall deduplicates retrieved set via set intersection (|found| / |relevant| = 2/2 = 1.0). Precision evaluates positional relevance without deduplication (sum(item in relevant) / k = 3/3 = 1.0).",
        "verdict": "PASS" if (c4_rec == 1.0 and c4_prec == 1.0 and c4_mrr == 1.0) else "FAIL"
    })

    # Case 5: Duplicate relevance IDs
    c5_rec = recall_at_k(["c1"], ["c1", "c1"], k=5)
    boundary_cases.append({
        "case": "Duplicate relevance IDs",
        "input": {"retrieved": ["c1"], "relevant": ["c1", "c1"], "k": 5},
        "expected": {"recall": 1.0},
        "actual": {"recall": c5_rec},
        "explanation": "Relevant list is converted to set in recall calculation, deduplicating targets.",
        "verdict": "PASS" if c5_rec == 1.0 else "FAIL"
    })

    # Case 6: K = 0
    c6_rec = recall_at_k(["c1"], ["c1"], k=0)
    c6_prec = precision_at_k(["c1"], ["c1"], k=0)
    boundary_cases.append({
        "case": "K = 0 boundary",
        "input": {"retrieved": ["c1"], "relevant": ["c1"], "k": 0},
        "expected": {"recall": 0.0, "precision": 0.0},
        "actual": {"recall": c6_rec, "precision": c6_prec},
        "explanation": "Zero items evaluated at K=0; returns 0.0 safely without division by zero.",
        "verdict": "PASS" if (c6_rec == 0.0 and c6_prec == 0.0) else "FAIL"
    })

    # Case 7: K greater than available results
    c7_rec = recall_at_k(["c1"], ["c1"], k=10)
    c7_prec = precision_at_k(["c1"], ["c1"], k=10)
    boundary_cases.append({
        "case": "K greater than available results",
        "input": {"retrieved": ["c1"], "relevant": ["c1"], "k": 10},
        "expected": {"recall": 1.0, "precision": 0.1},
        "actual": {"recall": c7_rec, "precision": c7_prec},
        "explanation": "Recall is 1/1=1.0; precision evaluates against denominator K=10, so 1/10=0.1.",
        "verdict": "PASS" if (c7_rec == 1.0 and abs(c7_prec - 0.1) < 1e-4) else "FAIL"
    })

    # Case 8: No relevant documents in top K
    c8_rec = recall_at_k(["distractor1", "distractor2"], ["target1"], k=2)
    c8_mrr = reciprocal_rank(["distractor1", "distractor2"], ["target1"])
    boundary_cases.append({
        "case": "No relevant documents in top K",
        "input": {"retrieved": ["distractor1", "distractor2"], "relevant": ["target1"], "k": 2},
        "expected": {"recall": 0.0, "mrr": 0.0},
        "actual": {"recall": c8_rec, "mrr": c8_mrr},
        "verdict": "PASS" if (c8_rec == 0.0 and c8_mrr == 0.0) else "FAIL"
    })

    # Case 9: Multiple relevant documents at different ranks
    c9_rec = recall_at_k(["irrel", "rel1", "irrel", "rel2"], ["rel1", "rel2"], k=4)
    c9_mrr = reciprocal_rank(["irrel", "rel1", "irrel", "rel2"], ["rel1", "rel2"])
    c9_ndcg = ndcg_at_k(["irrel", "rel1", "irrel", "rel2"], ["rel1", "rel2"], k=4)
    boundary_cases.append({
        "case": "Multiple relevant documents at different ranks",
        "input": {"retrieved": ["irrel", "rel1", "irrel", "rel2"], "relevant": ["rel1", "rel2"], "k": 4},
        "expected": {"recall": 1.0, "mrr": 0.5},
        "actual": {"recall": c9_rec, "mrr": c9_mrr, "ndcg": c9_ndcg},
        "explanation": "First relevant is at rank 2 (MRR=1/2=0.5). Both found in top 4 (Recall=2/2=1.0).",
        "verdict": "PASS" if (c9_rec == 1.0 and c9_mrr == 0.5) else "FAIL"
    })

    final_payload = {
        "retrieval_engines_verification": engines_data,
        "metric_boundary_verification": {
            "total_cases": len(boundary_cases),
            "passed": sum(1 for c in boundary_cases if c["verdict"] == "PASS"),
            "failed": sum(1 for c in boundary_cases if c["verdict"] == "FAIL"),
            "cases": boundary_cases
        }
    }

    workspace_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    default_out = os.path.join(workspace_root, "artifacts", "project_verification", "P01", "retrieval_engines_and_metrics_verification.json")
    out_file = os.environ.get("OUTPUT_JSON", default_out)
    os.makedirs(os.path.dirname(out_file), exist_ok=True)
    with open(out_file, "w") as f:
        json.dump(final_payload, f, indent=2)
    log(f"Verification output successfully written to {out_file}")

if __name__ == "__main__":
    main()
