#!/usr/bin/env python3
"""EvalForge Project 01 (RAG Evaluation System) - Standalone Demonstration Script.

Executes a full end-to-end evaluation cycle on Project 01 without any dependency
on the central orchestrator or external downstream services (P02-P05).

Modes:
- live (default): Calls the live P01 HTTP API, ingests sample_data/demo_policy.txt,
  creates an evaluation dataset, runs BM25+, Dense (all-MiniLM-L6-v2), and Hybrid RRF,
  and verifies database persistence via GET /api/v1/evaluations/{run_id}.
- simulated: Deterministic offline fixture demonstration explicitly labeled SIMULATED.
  Never silently falls back from live to simulated.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from uuid import uuid4

import httpx

REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_CORPUS_PATH = REPO_ROOT / "sample_data" / "demo_policy.txt"

SERVICE_URL = os.environ.get("P01_URL", "http://127.0.0.1:8000")
SERVICE_TOKEN = os.environ.get("P01_SERVICE_TOKEN", "dev_secret_token_123")
AUTH_HEADERS = {"X-EvalForge-Service-Token": SERVICE_TOKEN}


def log(msg: str) -> None:
    print(f"[P01-DEMO] {msg}")


def run_simulated_demo(output_path: str) -> None:
    """Run deterministic offline fixture demonstration (explicitly labeled SIMULATED)."""
    log("==================================================================")
    log("EvalForge Project 01 - OFFLINE FIXTURE DEMO (SIMULATED)")
    log("==================================================================")
    log("WARNING: Outputs below are deterministic fixtures, NOT live measurements.")

    simulated_summary = {
        "demonstration_type": "P01_STANDALONE_OFFLINE_FIXTURE",
        "execution_mode": "SIMULATED",
        "measurement_status": "SIMULATED",
        "service": "rag-evaluation-system",
        "status": "SIMULATED_PASS",
        "modes_demonstrated": {
            "bm25": {"recall_at_k": 1.0, "precision_at_k": 1.0, "mrr": 1.0, "ndcg_at_k": 1.0},
        },
        "external_dependencies_invoked": 0,
    }
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(output_path).write_text(json.dumps(simulated_summary, indent=2), encoding="utf-8")
    log(f"Simulated summary written to: {output_path}")


def run_live_demo(output_path: str) -> None:
    """Execute live standalone P01 demonstration against running FastAPI server."""
    demo_execution_id = f"demo_{uuid4().hex[:12]}"
    db_identity = os.environ.get("P01_DEMO_DB_PATH", "default_configured_db")
    log("==================================================================")
    log("EvalForge Project 01 (RAG Evaluation System) - Live Standalone Demo")
    log("==================================================================")
    log(f"Demo Execution ID: {demo_execution_id}")
    log(f"Target URL: {SERVICE_URL}")
    log(f"Isolated DB Path: {db_identity}")
    log(f"Token Configured: {'Yes' if SERVICE_TOKEN else 'No'}")

    if not SAMPLE_CORPUS_PATH.is_file():
        log(f"ERROR: Sample corpus not found at {SAMPLE_CORPUS_PATH}")
        sys.exit(1)

    corpus_bytes = SAMPLE_CORPUS_PATH.read_bytes()
    corpus_sha256 = hashlib.sha256(corpus_bytes).hexdigest()
    log(f"Loaded sample corpus: {SAMPLE_CORPUS_PATH.name} (sha256={corpus_sha256[:16]}...)")

    with httpx.Client(base_url=SERVICE_URL, timeout=30.0, trust_env=False) as client:
        # 1. Health Probe
        log("Step 1: Probing service health...")
        try:
            health_resp = client.get("/health")
            log(f"Health Response: HTTP {health_resp.status_code} - {health_resp.json()}")
            assert health_resp.status_code == 200, f"Expected 200, got {health_resp.status_code}"
            assert health_resp.json().get("status") == "ok"
        except Exception as exc:
            log(f"ERROR: Failed to connect to {SERVICE_URL}/health: {exc}")
            log("Live mode requires P01 uvicorn server to be running. Aborting without fallback.")
            sys.exit(1)

        # 2. Document Upload / Ingestion
        log("Step 2: Uploading sample_data/demo_policy.txt for chunking & indexing...")
        files = {"file": ("demo_policy.txt", corpus_bytes, "text/plain")}
        data = {"document_id": "demo_doc_policy_001"}
        upload_resp = client.post(
            "/api/v1/documents",
            headers=AUTH_HEADERS,
            files=files,
            data=data,
        )
        log(f"Document Ingestion Response: HTTP {upload_resp.status_code} - {upload_resp.text}")
        assert upload_resp.status_code in (200, 201), f"Upload failed: {upload_resp.text}"
        doc_info = upload_resp.json()
        doc_id = doc_info["id"]
        chunk_count = doc_info["chunk_count"]
        log(f"Document Indexed: ID='{doc_id}', Chunks={chunk_count}")

        # 3. Create Evaluation Dataset
        log("Step 3: Creating standalone evaluation dataset...")
        expected_chunk_id = f"{doc_id}_c0000"
        dataset_payload = {
            "name": "Standalone P01 Policy Demo Dataset",
            "version": "1.0.0",
            "description": "Demonstrates BM25+, Dense, and Hybrid RRF retrieval on demo_policy.txt",
            "cases": [
                {
                    "case_id": "leave-001",
                    "question": "How many annual leave days do employees receive?",
                    "relevant_document_ids": [doc_id],
                    "relevant_chunk_ids": [expected_chunk_id],
                    "reference_context": "Employees receive 18 days of annual leave per calendar year.",
                },
                {
                    "case_id": "remote-001",
                    "question": "What is the remote work policy?",
                    "relevant_document_ids": [doc_id],
                    "relevant_chunk_ids": [expected_chunk_id],
                    "reference_context": (
                        "Employees may work remotely up to two days per week with manager approval."
                    ),
                },
            ],
        }
        dataset_resp = client.post(
            "/api/v1/datasets",
            headers=AUTH_HEADERS,
            json=dataset_payload,
        )
        log(f"Dataset Creation Response: HTTP {dataset_resp.status_code} - {dataset_resp.text}")
        assert dataset_resp.status_code == 201, f"Dataset creation failed: {dataset_resp.text}"
        dataset_info = dataset_resp.json()
        dataset_id = dataset_info["id"]
        log(f"Dataset Created: ID='{dataset_id}', Cases={dataset_info['case_count']}")

        # 4. Execute Retrieval Evaluations across all three modes
        modes = [
            {
                "name": "BM25+ Lexical Retrieval",
                "retriever_type": "bm25",
                "embedding_model": None,
                "embedding_dimension": None,
                "hybrid_config": None,
                "hybrid_fusion_method": None,
                "model_provenance": "Pure Python BM25+ (Lv & Zhai 2011, k1=1.5, b=0.75, delta=1.0)",
            },
            {
                "name": "Dense Semantic Retrieval",
                "retriever_type": "dense",
                "embedding_model": "all-MiniLM-L6-v2",
                "embedding_dimension": 384,
                "hybrid_config": None,
                "hybrid_fusion_method": None,
                "model_provenance": "SentenceTransformers all-MiniLM-L6-v2 (384-dim unit-normalized)",
            },
            {
                "name": "Hybrid Reciprocal Rank Fusion",
                "retriever_type": "hybrid",
                "embedding_model": "all-MiniLM-L6-v2",
                "embedding_dimension": 384,
                "hybrid_config": {"bm25_weight": 1.0, "dense_weight": 1.0, "rrf_k": 60},
                "hybrid_fusion_method": "reciprocal_rank_fusion_k60",
                "model_provenance": "BM25+ and SentenceTransformers all-MiniLM-L6-v2 fused via RRF (k=60)",
            },
        ]

        mode_results = {}
        for idx, mode in enumerate(modes, start=1):
            log("------------------------------------------------------------------")
            log(f"Step 4.{idx}: Executing {mode['name']}...")
            log("  Measurement Status: MEASURED")
            log(f"  Model Provenance:   {mode['model_provenance']}")
            eval_payload: dict = {
                "dataset_id": dataset_id,
                "top_k": 3,
                "retriever_type": mode["retriever_type"],
                "enable_verification": False,
            }
            if mode["embedding_model"]:
                eval_payload["embedding_model"] = mode["embedding_model"]
            if mode["hybrid_config"]:
                eval_payload["hybrid_config"] = mode["hybrid_config"]

            eval_resp = client.post(
                "/api/v1/evaluations",
                headers=AUTH_HEADERS,
                json=eval_payload,
            )
            log(f"  Evaluation Execution Response: HTTP {eval_resp.status_code}")
            assert eval_resp.status_code == 201, f"Evaluation execution failed: {eval_resp.text}"
            eval_data = eval_resp.json()
            run_id = eval_data["run_id"]
            log(f"  Run Completed: ID='{run_id}', Status='{eval_data['status']}'")

            summary = eval_data.get("summary", {})
            log("  Native Metrics:")
            log(f"    - Recall@K:    {summary.get('recall_at_k')}")
            prec = summary.get("precision_at_k")
            log(f"    - Precision@K: {prec:.4f}" if prec is not None else "    - Precision@K: None")
            log(f"    - MRR:         {summary.get('mrr')}")
            log(f"    - nDCG@K:      {summary.get('ndcg_at_k')}")

            # Verify database persistence via GET /api/v1/evaluations/{run_id}
            get_resp = client.get(
                f"/api/v1/evaluations/{run_id}",
                headers=AUTH_HEADERS,
            )
            assert get_resp.status_code == 200, f"Failed to retrieve run: {get_resp.text}"
            persisted_data = get_resp.json()
            assert persisted_data["run_id"] == run_id
            assert persisted_data["status"] == "completed"
            log(f"  Persistence Verified: GET /api/v1/evaluations/{run_id} -> HTTP 200")

            mode_results[mode["retriever_type"]] = {
                "name": mode["name"],
                "retrieval_mode": mode["retriever_type"],
                "execution_mode": "LIVE_P01",
                "measurement_status": "MEASURED",
                "embedding_model": mode["embedding_model"],
                "embedding_dimension": mode["embedding_dimension"],
                "hybrid_fusion_method": mode["hybrid_fusion_method"],
                "model_provenance": mode["model_provenance"],
                "run_id": run_id,
                "persistence_verified": True,
                "persisted_get_status": get_resp.status_code,
                "summary": summary,
            }

        log("==================================================================")
        log("STANDALONE DEMONSTRATION VERDICT: SUCCESS (PASS)")
        log("All three retrieval modes (BM25+, Dense, Hybrid) executed & persisted.")
        log("Project 01 operated with 100% independence, zero external dependencies.")
        log("==================================================================")

        demo_summary = {
            "demonstration_type": "P01_STANDALONE_MULTI_ENGINE_E2E",
            "demo_execution_id": demo_execution_id,
            "database_identity": db_identity,
            "execution_mode": "LIVE_P01",
            "measurement_status": "MEASURED",
            "service": "rag-evaluation-system",
            "endpoint": SERVICE_URL,
            "status": "PASS",
            "corpus": {
                "filename": SAMPLE_CORPUS_PATH.name,
                "sha256": corpus_sha256,
                "document_id": doc_id,
                "chunk_count": chunk_count,
            },
            "dataset_id": dataset_id,
            "ground_truth_provenance": (
                "Programmatic deterministic label assignment independent of retrieval: "
                "sample_data/demo_policy.txt is 1 chunk (demo_doc_policy_001_c0000); "
                "sample_data/demo_dataset.json is NOT used directly because its relevant_document_ids is []."
            ),
            "modes_demonstrated": mode_results,
            "external_dependencies_invoked": 0,
        }

        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        Path(output_path).write_text(json.dumps(demo_summary, indent=2), encoding="utf-8")
        log(f"Demo summary written to: {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="EvalForge P01 Standalone Demonstration")
    parser.add_argument(
        "--mode",
        choices=["live", "simulated"],
        default="live",
        help="Execution mode: 'live' (actual P01 HTTP API) or 'simulated' (offline fixture).",
    )
    args = parser.parse_args()
    output_path = os.environ.get(
        "DEMO_OUTPUT_JSON",
        str(REPO_ROOT.parent / "artifacts" / "project_verification" / "P01" / "standalone_demo_summary.json"),
    )
    if args.mode == "simulated":
        run_simulated_demo(output_path)
    else:
        run_live_demo(output_path)


if __name__ == "__main__":
    main()
