"""Evaluation Service orchestrating retrieval and verification pipelines.

Integrates Project 01 retrieval evaluation with Project 02 NLI hallucination verification.
Maintains 100% backward compatibility for retrieval-only workflows.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import logging
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from sqlalchemy.orm import Session

from app.core.config import settings
from app.db.models import Chunk, Dataset, EvaluationRun
from app.evaluation.metrics import (
    context_coverage,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from app.retrieval.bm25 import BM25PlusRetriever
from app.retrieval.dense import DenseEmbeddingRetriever
from app.retrieval.embeddings import (
    DeterministicEmbeddingAdapter,
    EmbeddingAdapter,
    SentenceTransformersEmbeddingAdapter,
)
from app.retrieval.hybrid import HybridRetriever
from app.schemas.evaluations import EvaluationRequest

logger = logging.getLogger(__name__)


def _load_verification_integration() -> Any:
    """Lazily load the optional Project 02 verification client module."""
    try:
        from app.services import verification_client as verification_module
    except ImportError as exc:
        raise RuntimeError(
            "Optional Project 02 verification integration is enabled, but "
            "'app.services.verification_client' is not available."
        ) from exc
    return verification_module


def _resolve_embedding_adapter(model_name: str) -> EmbeddingAdapter:
    """Resolve an embedding adapter from model identifier."""
    if model_name.startswith("deterministic") or model_name == "mock":
        return DeterministicEmbeddingAdapter(model_name=model_name)
    return SentenceTransformersEmbeddingAdapter(model_name=model_name)


def _execute_retrieval_and_metrics(
    db: Session,
    dataset: Dataset,
    request: EvaluationRequest,
    embedding_adapter: EmbeddingAdapter | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any], Any]:
    """Execute the retrieval pass across all dataset cases and compute retrieval metrics."""
    top_k = request.top_k
    retriever_type = request.retriever_type

    chunks_db = db.query(Chunk).all()
    chunk_dicts = [
        {
            "id": c.id,
            "document_id": c.document_id,
            "text": c.text,
            "embedding": c.embedding,
            "embedding_model": c.embedding_model,
            "embedding_dim": c.embedding_dim,
        }
        for c in chunks_db
    ]

    used_adapter = None
    if retriever_type == "bm25":
        retriever = BM25PlusRetriever(chunk_dicts)
    elif retriever_type in ("dense", "hybrid"):
        used_adapter = embedding_adapter or _resolve_embedding_adapter(request.embedding_model)
        dense_retriever = DenseEmbeddingRetriever(chunk_dicts, embedding_adapter=used_adapter)

        # Sync any newly generated embeddings back to the database
        if chunk_dicts and any(c.get("embedding") is None for c in chunk_dicts):
            for db_chunk in chunks_db:
                for idx, c_dict in enumerate(chunk_dicts):
                    if c_dict["id"] == db_chunk.id and db_chunk.embedding is None:
                        computed_vec = dense_retriever._vectors[idx]
                        db_chunk.embedding = computed_vec
                        db_chunk.embedding_model = used_adapter.model_name
                        db_chunk.embedding_dim = used_adapter.dimension
            try:
                db.commit()
            except Exception:
                db.rollback()

        if retriever_type == "dense":
            retriever = dense_retriever
        else:
            bm25_retriever = BM25PlusRetriever(chunk_dicts)
            retriever = HybridRetriever(
                bm25_retriever=bm25_retriever,
                dense_retriever=dense_retriever,
                rrf_k=request.hybrid_config.rrf_k,
                bm25_weight=request.hybrid_config.bm25_weight,
                dense_weight=request.hybrid_config.dense_weight,
            )
    else:
        raise ValueError(f"Unknown retriever_type: {retriever_type}")

    case_items: list[dict[str, Any]] = []
    for case in dataset.cases:
        retrieved = retriever.search(case["question"], top_k=top_k)
        retrieved_chunk_ids = [x["id"] for x in retrieved]
        retrieved_doc_ids = [x["document_id"] for x in retrieved]
        relevant_chunks = case.get("relevant_chunk_ids", [])
        relevant_docs = case.get("relevant_document_ids", [])

        retrieved_ids = retrieved_chunk_ids if relevant_chunks else retrieved_doc_ids
        relevant_ids = relevant_chunks if relevant_chunks else relevant_docs
        retrieved_texts = [x["text"] for x in retrieved]

        metrics = {
            "recall_at_k": recall_at_k(retrieved_ids, relevant_ids, top_k),
            "precision_at_k": precision_at_k(retrieved_ids, relevant_ids, top_k),
            "mrr": reciprocal_rank(retrieved_ids, relevant_ids),
            "ndcg_at_k": ndcg_at_k(retrieved_ids, relevant_ids, top_k),
            "reference_context_coverage": context_coverage(
                retrieved_texts, case.get("reference_context")
            ),
        }
        retrieved_hits = [
            {
                "chunk_id": x["id"],
                "document_id": x["document_id"],
                "score": x["score"],
                "text": x["text"],
                "fusion_meta": x.get("fusion_meta"),
            }
            for x in retrieved
        ]
        labeling = (
            "chunk"
            if relevant_chunks
            else ("document" if relevant_docs else "unlabelled")
        )

        case_items.append({
            "case": case,
            "retrieved_hits": retrieved_hits,
            "metrics": metrics,
            "labeling": labeling,
        })

    metric_names = [
        "recall_at_k",
        "precision_at_k",
        "mrr",
        "ndcg_at_k",
        "reference_context_coverage",
    ]
    retrieval_summary: dict[str, Any] = {}
    for name in metric_names:
        values = [item["metrics"][name] for item in case_items if item["metrics"][name] is not None]
        retrieval_summary[name] = sum(values) / len(values) if values else None

    retrieval_summary["evaluated_cases"] = len(case_items)
    retrieval_summary["labelled_cases"] = sum(
        item["labeling"] != "unlabelled" for item in case_items
    )

    return case_items, retrieval_summary, used_adapter


async def run_unified_evaluation(
    db: Session,
    dataset: Dataset,
    request_or_top_k: EvaluationRequest | int,
    verification_client: Any = None,
    embedding_adapter: EmbeddingAdapter | None = None,
) -> EvaluationRun:
    """Execute unified retrieval + verification evaluation across a dataset."""
    if isinstance(request_or_top_k, int):
        request = EvaluationRequest(
            dataset_id=dataset.id,
            top_k=request_or_top_k,
            retriever_type="bm25",
            enable_verification=False,
        )
    else:
        request = request_or_top_k

    should_verify = (
        request.enable_verification
        if request.enable_verification is not None
        else settings.verification_enabled
    )

    case_items, retrieval_summary, used_adapter = _execute_retrieval_and_metrics(
        db, dataset, request, embedding_adapter
    )

    run_id = str(uuid4())
    case_results: list[dict[str, Any]] = []

    # Optional Project 02 verification client (loaded only when enabled)
    vc_mod: Any = None
    v_client: Any = None
    close_client_at_end = False
    if should_verify:
        vc_mod = _load_verification_integration()
        v_client = verification_client or vc_mod.VerificationClient()
        close_client_at_end = verification_client is None

    try:
        for item in case_items:
            case = item["case"]
            retrieved_hits = item["retrieved_hits"]
            retrieval_metrics = item["metrics"]
            labeling = item["labeling"]

            # Resolve answers with strict semantic separation (F-01)
            reference_answer = case.get("reference_answer")
            raw_candidate_answer = case.get("candidate_answer")
            legacy_answer = case.get("answer")

            candidate_answer = None
            candidate_source = None
            legacy_warning = None

            if request.candidate_answers and case.get("case_id") in request.candidate_answers:
                candidate_answer = request.candidate_answers[case["case_id"]]
                candidate_source = "runtime_override"
            elif raw_candidate_answer is not None and str(raw_candidate_answer).strip():
                candidate_answer = raw_candidate_answer
                candidate_source = "case_candidate"
            elif legacy_answer is not None and str(legacy_answer).strip() and reference_answer is None:
                # Legacy fallback only when reference_answer is NOT specified
                candidate_answer = legacy_answer
                candidate_source = "legacy_fallback"
                legacy_warning = (
                    "Using deprecated legacy 'answer' field as candidate_answer. "
                    "Please update dataset case to use 'candidate_answer' or 'reference_answer'."
                )

            # Resolve candidate claims
            candidate_claims = None
            if request.candidate_claims and case.get("case_id") in request.candidate_claims:
                candidate_claims = request.candidate_claims[case["case_id"]]

            # Default verification state: skipped
            verification_status = "skipped_disabled"
            verification_summary = None
            verification_claims: list[dict[str, Any]] = []
            verification_error = None
            integration_meta: dict[str, Any] = {
                "contract_version": "1.0.0",
                "request_id": f"{run_id}_{case.get('case_id', 'case')}",
                "analysis_id": None,
                "verifier": None,
                "threshold_version": None,
                "thresholds_used": None,
                "score_semantics": None,
                "verification_skipped": True,
                "skip_reason": "Verification is disabled.",
                "candidate_source": candidate_source,
                "legacy_answer_warning": legacy_warning,
            }

            if should_verify:
                if not candidate_answer or not str(candidate_answer).strip():
                    verification_status = "skipped_no_answer"
                    integration_meta["skip_reason"] = "No candidate answer supplied in case or request."
                elif len(retrieved_hits) == 0:
                    verification_status = "skipped_no_evidence"
                    integration_meta["skip_reason"] = "Retrieval returned zero evidence chunks."
                else:
                    integration_meta["verification_skipped"] = False
                    integration_meta["skip_reason"] = None
                    try:
                        shared_req = vc_mod.build_shared_evidence_request(
                            request_id=f"{run_id}_{case['case_id']}",
                            query=case["question"],
                            answer=str(candidate_answer),
                            retrieved_hits=retrieved_hits,
                            retrieval_strategy=request.retriever_type,
                            claims=candidate_claims,
                        )
                        v_resp = await v_client.verify(shared_req)
                        verification_status = "completed"
                        verification_summary = v_resp.summary.model_dump()
                        verification_claims = [c.model_dump() for c in v_resp.claims]
                        integration_meta["analysis_id"] = v_resp.analysis_id
                        integration_meta["verifier"] = v_resp.verifier
                        integration_meta["threshold_version"] = v_resp.threshold_version
                        integration_meta["thresholds_used"] = v_resp.thresholds_used
                        integration_meta["score_semantics"] = v_resp.score_semantics
                    except vc_mod.VerificationServiceUnavailableError as exc:
                        verification_status = "failed_service_unavailable"
                        verification_error = {
                            "error_code": (
                                exc.error_detail.error_code
                                if exc.error_detail
                                else "MODEL_UNAVAILABLE"
                            ),
                            "message": exc.message,
                            "status_code": exc.status_code or 503,
                        }
                    except vc_mod.VerificationTimeoutError as exc:
                        verification_status = "failed_timeout"
                        verification_error = {
                            "error_code": "TIMEOUT",
                            "message": exc.message,
                            "status_code": None,
                        }
                    except vc_mod.VerificationValidationError as exc:
                        verification_status = "failed_validation"
                        verification_error = {
                            "error_code": (
                                exc.error_detail.error_code
                                if exc.error_detail
                                else "INVALID_REQUEST"
                            ),
                            "message": exc.message,
                            "status_code": exc.status_code or 422,
                        }
                    except vc_mod.VerificationInferenceError as exc:
                        verification_status = "failed_inference"
                        verification_error = {
                            "error_code": (
                                exc.error_detail.error_code
                                if exc.error_detail
                                else "INFERENCE_FAILURE"
                            ),
                            "message": exc.message,
                            "status_code": exc.status_code or 500,
                        }
                    except vc_mod.VerificationResponseSchemaError as exc:
                        verification_status = "failed_invalid_response"
                        verification_error = {
                            "error_code": "INVALID_RESPONSE_SCHEMA",
                            "message": exc.message,
                            "status_code": exc.status_code or 200,
                        }
                    except vc_mod.VerificationClientError as exc:
                        verification_status = "failed_client_error"
                        verification_error = {
                            "error_code": "CLIENT_ERROR",
                            "message": exc.message,
                            "status_code": exc.status_code,
                        }
                    except Exception as exc:
                        verification_status = "failed_client_error"
                        verification_error = {
                            "error_code": "UNEXPECTED_ERROR",
                            "message": str(exc),
                            "status_code": None,
                        }

            case_results.append({
                "case_id": case.get("case_id"),
                "question": case.get("question"),
                "reference_answer": reference_answer,
                "candidate_answer": candidate_answer,
                "candidate_source": candidate_source,
                # Top-level backward compatibility fields
                "retrieved": retrieved_hits,
                "metrics": retrieval_metrics,
                "labeling": labeling,
                # Structured sub-sections
                "retrieval": {
                    "retrieved": retrieved_hits,
                    "metrics": retrieval_metrics,
                    "labeling": labeling,
                },
                "verification": {
                    "status": verification_status,
                    "summary": verification_summary,
                    "claims": verification_claims,
                    "error": verification_error,
                },
                "integration_metadata": integration_meta,
            })
    finally:
        if close_client_at_end and v_client is not None:
            await v_client.close()

    # Aggregate verification summary
    status_counts: dict[str, int] = {}
    for r in case_results:
        st = r["verification"]["status"]
        status_counts[st] = status_counts.get(st, 0) + 1

    completed_cases = [r for r in case_results if r["verification"]["status"] == "completed"]
    answerable_cases = [
        r for r in case_results
        if r.get("candidate_answer") is not None and str(r["candidate_answer"]).strip()
    ]
    completed_answerable_cases = [
        r for r in completed_cases
        if r.get("candidate_answer") is not None and str(r["candidate_answer"]).strip()
    ]
    zero_claim_completed_cases = [
        r for r in completed_cases
        if r["verification"].get("summary") and r["verification"]["summary"].get("total_claims", 0) == 0
    ]

    tot_answerable = len(answerable_cases)
    tot_requested = len(case_results)
    num_completed = len(completed_cases)
    num_completed_answerable = len(completed_answerable_cases)

    # Decoupled verification coverage metrics (F-02)
    # Zero-answerable-case denominator returns null (None), not zero or one
    answerable_verification_coverage = (
        round(num_completed_answerable / tot_answerable, 4)
        if tot_answerable > 0
        else None
    )
    dataset_verification_ratio = (
        round(num_completed / tot_requested, 4)
        if tot_requested > 0
        else None
    )

    verification_summary_agg: dict[str, Any] | None = None
    if should_verify and completed_cases:
        tot_claims = sum(
            r["verification"]["summary"]["total_claims"]
            for r in completed_cases
            if r["verification"]["summary"]
        )
        sup_claims = sum(
            r["verification"]["summary"]["supported"]
            for r in completed_cases
            if r["verification"]["summary"]
        )
        con_claims = sum(
            r["verification"]["summary"]["contradicted"]
            for r in completed_cases
            if r["verification"]["summary"]
        )
        ins_claims = sum(
            r["verification"]["summary"]["insufficient"]
            for r in completed_cases
            if r["verification"]["summary"]
        )
        conflicts = sum(
            r["verification"]["summary"].get("conflict_count", 0)
            for r in completed_cases
            if r["verification"]["summary"]
        )
        entity_mismatches = sum(
            r["verification"]["summary"].get("entity_mismatch_count", 0)
            for r in completed_cases
            if r["verification"]["summary"]
        )

        verification_summary_agg = {
            "total_claims": tot_claims,
            # Harmonized keys (F-04)
            "supported_claims": sup_claims,
            "contradicted_claims": con_claims,
            "insufficient_claims": ins_claims,
            "supported": sup_claims,
            "contradicted": con_claims,
            "insufficient": ins_claims,
            # Rates
            "supported_rate": round(sup_claims / tot_claims, 4) if tot_claims > 0 else 0.0,
            "contradicted_rate": round(con_claims / tot_claims, 4) if tot_claims > 0 else 0.0,
            "insufficient_rate": round(ins_claims / tot_claims, 4) if tot_claims > 0 else 0.0,
            # Counts
            "conflict_count": conflicts,
            "entity_mismatch_count": entity_mismatches,
            # Decoupled coverage metrics (F-02)
            "answerable_verification_coverage": answerable_verification_coverage,
            "dataset_verification_ratio": dataset_verification_ratio,
            "verification_coverage": answerable_verification_coverage,  # Backward compatible alias
            "total_answerable_cases": tot_answerable,
            "completed_answerable_cases": num_completed_answerable,
            "total_requested_cases": tot_requested,
            "completed_cases": num_completed,
            "zero_claim_completed_cases": len(zero_claim_completed_cases),
            "false_support_rate": None,
        }
    elif should_verify:
        verification_summary_agg = {
            "total_claims": 0,
            "supported_claims": 0,
            "contradicted_claims": 0,
            "insufficient_claims": 0,
            "supported": 0,
            "contradicted": 0,
            "insufficient": 0,
            "supported_rate": 0.0,
            "contradicted_rate": 0.0,
            "insufficient_rate": 0.0,
            "conflict_count": 0,
            "entity_mismatch_count": 0,
            "answerable_verification_coverage": answerable_verification_coverage,
            "dataset_verification_ratio": dataset_verification_ratio,
            "verification_coverage": answerable_verification_coverage,
            "total_answerable_cases": tot_answerable,
            "completed_answerable_cases": 0,
            "total_requested_cases": tot_requested,
            "completed_cases": 0,
            "zero_claim_completed_cases": 0,
            "false_support_rate": None,
        }

    unified_summary: dict[str, Any] = {
        # Top-level metric floats for 100% backward compatibility
        **retrieval_summary,
        # Distinct sections
        "retrieval": retrieval_summary,
        "verification": verification_summary_agg,
        "integration": {
            "verification_enabled": should_verify,
            "status_counts": status_counts,
        },
    }

    eval_timestamp = datetime.now(UTC).isoformat()
    eval_case_ids = [
        item["case"].get("case_id") for item in case_items if item["case"].get("case_id")
    ]

    primary_verifier = None
    primary_thresh_ver = None
    primary_thresh_used = None
    if completed_cases:
        meta = completed_cases[0].get("integration_metadata", {})
        primary_verifier = meta.get("verifier")
        primary_thresh_ver = meta.get("threshold_version")
        primary_thresh_used = meta.get("thresholds_used")

    verifier_model = None
    model_revision = None
    if primary_verifier:
        if "@" in primary_verifier:
            verifier_model, model_revision = primary_verifier.split("@", 1)
        else:
            verifier_model = primary_verifier

    if request.candidate_answer_mode:
        candidate_mode = request.candidate_answer_mode
    else:
        used_sources = {
            r.get("candidate_source") for r in case_results if r.get("candidate_source")
        }
        if len(used_sources) == 1:
            candidate_mode = next(iter(used_sources))
        elif len(used_sources) > 1:
            candidate_mode = "mixed"
        else:
            candidate_mode = "unknown"

    experiment_config: dict[str, Any] = {
        "retriever": request.retriever_type,
        "top_k": request.top_k,
        "dataset_id": dataset.id,
        "dataset_version": getattr(dataset, "version", "1.0.0"),
        "case_ids": eval_case_ids,
        "candidate_answer_mode": candidate_mode,
        "chunking": {
            "strategy": "character-window",
            "chunk_size": settings.chunk_size,
            "chunk_overlap": settings.chunk_overlap,
        },
        "embedding_model": used_adapter.model_name if used_adapter else None,
        "embedding": {
            "model_name": used_adapter.model_name if used_adapter else None,
            "revision": getattr(used_adapter, "revision", None) if used_adapter else None,
            "dimension": used_adapter.dimension if used_adapter else None,
            "normalized": True if used_adapter else None,
        },
        "hybrid_config": (
            request.hybrid_config.model_dump() if request.retriever_type == "hybrid" else None
        ),
        "verification": {
            "enabled": should_verify,
            "service_url": settings.verification_service_url,
            "strategy": "conflict_aware_composite",
            "verification_strategy": "conflict_aware_composite",
            "contract_version": "1.0.0",
            "metric_version": "1.0.0",
            "metrics_version": "1.0.0",
            "verifier": primary_verifier,
            "verifier_model": verifier_model,
            "model_revision": model_revision,
            "threshold_version": primary_thresh_ver,
            "thresholds_used": primary_thresh_used,
            "candidate_answer_mode": candidate_mode,
            "case_ids": eval_case_ids,
        },
        "metrics_version": "1.0.0",
        "timestamp": eval_timestamp,
    }

    run = EvaluationRun(
        id=run_id,
        dataset_id=dataset.id,
        status="completed",
        config=experiment_config,
        summary=unified_summary,
        case_results=case_results,
    )
    db.add(run)
    db.commit()
    db.refresh(run)
    return run


def _execute_retrieval_evaluation_sync(
    db: Session,
    dataset: Dataset,
    request: EvaluationRequest,
    embedding_adapter: EmbeddingAdapter | None = None,
) -> EvaluationRun:
    """Synchronous execution path for retrieval-only evaluation without asyncio overhead."""
    case_items, retrieval_summary, used_adapter = _execute_retrieval_and_metrics(
        db, dataset, request, embedding_adapter
    )

    run_id = str(uuid4())
    case_results: list[dict[str, Any]] = []
    status_counts = {"skipped_disabled": len(case_items)}

    for item in case_items:
        case = item["case"]
        retrieved_hits = item["retrieved_hits"]
        retrieval_metrics = item["metrics"]
        labeling = item["labeling"]

        reference_answer = case.get("reference_answer")
        candidate_answer = None
        candidate_source = None
        legacy_warning = None

        if request.candidate_answers and case.get("case_id") in request.candidate_answers:
            candidate_answer = request.candidate_answers[case["case_id"]]
            candidate_source = "runtime_override"
        elif case.get("candidate_answer") is not None:
            candidate_answer = case.get("candidate_answer")
            candidate_source = "case_candidate"
        elif case.get("answer") is not None and reference_answer is None:
            candidate_answer = case.get("answer")
            candidate_source = "legacy_fallback"
            legacy_warning = (
                "Using deprecated 'answer' field as candidate_answer because reference_answer is absent."
            )
        elif reference_answer is not None and case.get("candidate_answer") is None:
            candidate_answer = None
            candidate_source = None

        case_results.append({
            "case_id": case.get("case_id"),
            "question": case.get("question"),
            "reference_answer": reference_answer,
            "candidate_answer": candidate_answer,
            "candidate_source": candidate_source,
            "retrieved": retrieved_hits,
            "metrics": retrieval_metrics,
            "labeling": labeling,
            "retrieval": {
                "retrieved": retrieved_hits,
                "metrics": retrieval_metrics,
                "labeling": labeling,
            },
            "verification": {
                "status": "skipped_disabled",
                "summary": None,
                "claims": [],
                "error": None,
            },
            "integration_metadata": {
                "contract_version": "1.0.0",
                "request_id": f"{run_id}_{case.get('case_id', 'case')}",
                "analysis_id": None,
                "verifier": None,
                "threshold_version": None,
                "thresholds_used": None,
                "score_semantics": None,
                "verification_skipped": True,
                "skip_reason": "Verification is disabled.",
                "candidate_source": candidate_source,
                "legacy_answer_warning": legacy_warning,
            },
        })

    eval_case_ids = [
        item["case"].get("case_id") for item in case_items if item["case"].get("case_id")
    ]

    if request.candidate_answer_mode:
        candidate_mode = request.candidate_answer_mode
    else:
        used_sources = {
            r.get("candidate_source") for r in case_results if r.get("candidate_source")
        }
        if len(used_sources) == 1:
            candidate_mode = next(iter(used_sources))
        elif len(used_sources) > 1:
            candidate_mode = "mixed"
        else:
            candidate_mode = "unknown"

    eval_timestamp = datetime.now(UTC).isoformat()
    experiment_config: dict[str, Any] = {
        "retriever": request.retriever_type,
        "top_k": request.top_k,
        "dataset_id": dataset.id,
        "dataset_version": getattr(dataset, "version", "1.0.0"),
        "case_ids": eval_case_ids,
        "candidate_answer_mode": candidate_mode,
        "chunking": {
            "strategy": "character-window",
            "chunk_size": settings.chunk_size,
            "chunk_overlap": settings.chunk_overlap,
        },
        "embedding_model": used_adapter.model_name if used_adapter else None,
        "embedding": {
            "model_name": used_adapter.model_name if used_adapter else None,
            "revision": getattr(used_adapter, "revision", None) if used_adapter else None,
            "dimension": used_adapter.dimension if used_adapter else None,
            "normalized": True if used_adapter else None,
        },
        "hybrid_config": (
            request.hybrid_config.model_dump() if request.retriever_type == "hybrid" else None
        ),
        "verification": {
            "enabled": False,
            "service_url": settings.verification_service_url,
            "strategy": "conflict_aware_composite",
            "verification_strategy": "conflict_aware_composite",
            "contract_version": "1.0.0",
            "metric_version": "1.0.0",
            "metrics_version": "1.0.0",
            "verifier": None,
            "verifier_model": None,
            "model_revision": None,
            "threshold_version": None,
            "thresholds_used": None,
            "candidate_answer_mode": candidate_mode,
            "case_ids": eval_case_ids,
        },
        "metrics_version": "1.0.0",
        "timestamp": eval_timestamp,
    }

    unified_summary: dict[str, Any] = {
        **retrieval_summary,
        "retrieval": retrieval_summary,
        "verification": None,
        "integration": {
            "verification_enabled": False,
            "status_counts": status_counts,
        },
    }

    run = EvaluationRun(
        id=run_id,
        dataset_id=dataset.id,
        status="completed",
        config=experiment_config,
        summary=unified_summary,
        case_results=case_results,
    )
    db.add(run)
    db.commit()
    db.refresh(run)
    return run


def run_retrieval_evaluation(
    db: Session,
    dataset: Dataset,
    request_or_top_k: EvaluationRequest | int,
    embedding_adapter: EmbeddingAdapter | None = None,
) -> EvaluationRun:
    """Synchronous entry point maintaining 100% backward compatibility."""
    if isinstance(request_or_top_k, int):
        request = EvaluationRequest(
            dataset_id=dataset.id,
            top_k=request_or_top_k,
            retriever_type="bm25",
            enable_verification=False,
        )
    else:
        request = request_or_top_k

    should_verify = (
        request.enable_verification
        if request.enable_verification is not None
        else settings.verification_enabled
    )

    if not should_verify:
        return _execute_retrieval_evaluation_sync(db, dataset, request, embedding_adapter)

    # If verification is enabled in a sync context, execute the async coroutine safely
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None

    if loop and loop.is_running():
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(
                asyncio.run,
                run_unified_evaluation(db, dataset, request, embedding_adapter=embedding_adapter),
            ).result()

    return asyncio.run(
        run_unified_evaluation(db, dataset, request, embedding_adapter=embedding_adapter)
    )


def _extract_run_verification_metadata(run: EvaluationRun) -> dict[str, Any]:
    """Extract verification provenance across config, summary, and case_results."""
    cfg = run.config or {}
    vc = cfg.get("verification") if isinstance(cfg.get("verification"), dict) else {}

    first_meta: dict[str, Any] = {}
    for cr in run.case_results or []:
        meta = cr.get("integration_metadata")
        if isinstance(meta, dict) and not meta.get("verification_skipped") and meta.get("verifier"):
            first_meta = meta
            break
    if not first_meta and run.case_results and isinstance(run.case_results[0].get("integration_metadata"), dict):
        first_meta = run.case_results[0]["integration_metadata"]

    verifier = vc.get("verifier") or first_meta.get("verifier")
    verifier_model = vc.get("verifier_model")
    model_revision = vc.get("model_revision")
    if verifier and isinstance(verifier, str):
        if "@" in verifier:
            v_mod, v_rev = verifier.split("@", 1)
            if not verifier_model:
                verifier_model = v_mod
            if not model_revision:
                model_revision = v_rev
        elif not verifier_model:
            verifier_model = verifier

    threshold_version = vc.get("threshold_version") or first_meta.get("threshold_version")
    thresholds_used = vc.get("thresholds_used") or first_meta.get("thresholds_used")
    strategy = vc.get("strategy") or vc.get("verification_strategy")
    contract_version = vc.get("contract_version") or first_meta.get("contract_version")
    metric_version = (
        vc.get("metric_version")
        or vc.get("metrics_version")
        or cfg.get("metrics_version")
    )

    case_ids = vc.get("case_ids") or cfg.get("case_ids")
    if not case_ids and run.case_results:
        case_ids = [cr.get("case_id") for cr in run.case_results if cr.get("case_id")]

    candidate_answer_mode = vc.get("candidate_answer_mode") or cfg.get("candidate_answer_mode")
    if not candidate_answer_mode and run.case_results:
        sources = {
            cr.get("candidate_source")
            for cr in run.case_results
            if cr.get("candidate_source")
        }
        if len(sources) == 1:
            candidate_answer_mode = next(iter(sources))
        elif len(sources) > 1:
            candidate_answer_mode = "mixed"

    return {
        "run_id": run.id,
        "dataset_id": run.dataset_id,
        "verifier": verifier,
        "verifier_model": verifier_model,
        "model_revision": model_revision,
        "threshold_version": threshold_version,
        "thresholds_used": thresholds_used,
        "strategy": strategy,
        "contract_version": contract_version,
        "metric_version": metric_version,
        "case_ids": case_ids,
        "candidate_answer_mode": candidate_answer_mode,
    }


def _audit_verification_compatibility(
    ordered_runs: list[EvaluationRun],
    all_same_dataset: bool,
) -> tuple[bool, dict[str, bool], list[str]]:
    """Strictly verify compatibility across 10 dimensions for cross-run verification comparison."""
    checks: dict[str, bool] = {
        "verifier_model": False,
        "model_revision": False,
        "threshold_version": False,
        "numerical_thresholds": False,
        "verification_strategy": False,
        "contract_version": False,
        "metric_version": False,
        "dataset_identity": False,
        "case_identity": False,
        "candidate_answer_mode": False,
    }
    reasons: list[str] = []

    if not ordered_runs:
        reasons.append("No evaluation runs provided.")
        return False, checks, reasons

    metas = [_extract_run_verification_metadata(r) for r in ordered_runs]
    base = metas[0]

    # 1. verifier_model
    vm_vals = [m["verifier_model"] for m in metas]
    if all(v is not None and v == base["verifier_model"] for v in vm_vals):
        checks["verifier_model"] = True
    else:
        reasons.append(
            f"verifier_model mismatch or missing provenance across runs: {vm_vals}"
        )

    # 2. model_revision
    rev_vals = [m["model_revision"] for m in metas]
    if all(r is not None and r == base["model_revision"] for r in rev_vals):
        checks["model_revision"] = True
    else:
        reasons.append(
            f"model_revision mismatch or missing provenance across runs: {rev_vals}"
        )

    # 3. threshold_version
    tv_vals = [m["threshold_version"] for m in metas]
    if all(t is not None and t == base["threshold_version"] for t in tv_vals):
        checks["threshold_version"] = True
    else:
        reasons.append(
            f"threshold_version mismatch or missing provenance across runs: {tv_vals}"
        )

    # 4. numerical_thresholds
    def _thresholds_equal(th1: Any, th2: Any) -> bool:
        if not isinstance(th1, dict) or not isinstance(th2, dict):
            return False
        if not th1 or not th2:
            return False
        if th1.keys() != th2.keys():
            return False
        for k in th1:
            try:
                if abs(float(th1[k]) - float(th2[k])) > 1e-9:
                    return False
            except (ValueError, TypeError):
                if th1[k] != th2[k]:
                    return False
        return True

    th_vals = [m["thresholds_used"] for m in metas]
    if all(th is not None and _thresholds_equal(th, base["thresholds_used"]) for th in th_vals):
        checks["numerical_thresholds"] = True
    else:
        reasons.append(
            f"numerical_thresholds mismatch or missing provenance across runs: {th_vals}"
        )

    # 5. verification_strategy
    strat_vals = [m["strategy"] for m in metas]
    if all(s is not None and s == base["strategy"] for s in strat_vals):
        checks["verification_strategy"] = True
    else:
        reasons.append(
            f"verification_strategy mismatch or missing provenance across runs: {strat_vals}"
        )

    # 6. contract_version
    cv_vals = [m["contract_version"] for m in metas]
    if all(c is not None and c == base["contract_version"] for c in cv_vals):
        checks["contract_version"] = True
    else:
        reasons.append(
            f"contract_version mismatch or missing provenance across runs: {cv_vals}"
        )

    # 7. metric_version
    mv_vals = [m["metric_version"] for m in metas]
    if all(m_val is not None and m_val == base["metric_version"] for m_val in mv_vals):
        checks["metric_version"] = True
    else:
        reasons.append(
            f"metric_version mismatch or missing provenance across runs: {mv_vals}"
        )

    # 8. dataset_identity
    ds_vals = [m["dataset_id"] for m in metas]
    if all_same_dataset and all(d is not None and d == base["dataset_id"] for d in ds_vals):
        checks["dataset_identity"] = True
    else:
        reasons.append(
            f"dataset_identity mismatch: runs evaluated on different datasets: {ds_vals}"
        )

    # 9. case_identity
    case_id_sets = [set(m["case_ids"]) if m["case_ids"] else set() for m in metas]
    if all(len(s) > 0 and s == case_id_sets[0] for s in case_id_sets):
        checks["case_identity"] = True
    else:
        reasons.append(
            "case_identity mismatch: evaluated case IDs differ, are empty, or missing provenance across runs."
        )

    # 10. candidate_answer_mode
    cam_vals = [m["candidate_answer_mode"] for m in metas]
    if all(
        c is not None and c not in ("unknown", "") and c == base["candidate_answer_mode"]
        for c in cam_vals
    ):
        checks["candidate_answer_mode"] = True
    else:
        reasons.append(
            f"candidate_answer_mode mismatch or unknown across runs: {cam_vals}"
        )

    compatible = all(checks.values())
    return compatible, checks, reasons


def compare_evaluation_runs(db: Session, run_ids: list[str]) -> dict[str, Any]:
    """Compare multiple evaluation runs side-by-side.

    Produces retrieval metric comparisons, verification metric comparisons,
    controlled relative deltas, and configuration discrepancy warnings.
    """
    runs = db.query(EvaluationRun).filter(EvaluationRun.id.in_(run_ids)).all()
    found_ids = {r.id for r in runs}
    missing = [rid for rid in run_ids if rid not in found_ids]
    if missing:
        raise ValueError(f"Evaluation runs not found: {missing}")

    ordered_runs = [next(r for r in runs if r.id == rid) for rid in run_ids]

    dataset_ids = list({r.dataset_id for r in ordered_runs})
    all_same_dataset = len(dataset_ids) == 1

    top_k_values = [r.config.get("top_k") for r in ordered_runs]
    all_same_top_k = len(set(top_k_values)) == 1

    warnings: list[str] = []
    if not all_same_dataset:
        warnings.append(
            "Runs were evaluated on different datasets; relative percentage comparison is disabled."
        )
    if not all_same_top_k:
        warnings.append(
            f"Runs used different top_k values ({top_k_values}); "
            "rank-depth metrics are not directly comparable."
        )

    # 1. Retrieval metrics comparison
    metric_names = [
        "recall_at_k",
        "precision_at_k",
        "mrr",
        "ndcg_at_k",
        "reference_context_coverage",
    ]
    metrics_comparison: dict[str, dict[str, float | None]] = {}
    for m in metric_names:
        metrics_comparison[m] = {}
        for r in ordered_runs:
            val = (
                r.summary.get("retrieval", {}).get(m)
                if isinstance(r.summary.get("retrieval"), dict)
                else r.summary.get(m)
            )
            metrics_comparison[m][r.id] = val

    relative_deltas: dict[str, float | None] | None = None
    if len(ordered_runs) == 2 and all_same_dataset:
        r1, r2 = ordered_runs[0], ordered_runs[1]
        relative_deltas = {}
        for m in metric_names:
            v1 = metrics_comparison[m][r1.id]
            v2 = metrics_comparison[m][r2.id]
            if v1 is None or v2 is None:
                relative_deltas[m] = None
            elif v1 == 0.0:
                if v2 == 0.0:
                    relative_deltas[m] = 0.0
                else:
                    relative_deltas[m] = None
                    warnings.append(
                        f"Metric '{m}' relative improvement is undefined because baseline score is 0.0."
                    )
            else:
                delta_pct = ((v2 - v1) / v1) * 100.0
                relative_deltas[m] = round(delta_pct, 2)

    # 2. Verification metrics comparison
    runs_with_verification = [
        r for r in ordered_runs
        if isinstance(r.summary.get("verification"), dict)
        and r.summary.get("verification") is not None
        and (
            r.config.get("verification", {}).get("enabled", False)
            or r.summary["verification"].get("dataset_verification_ratio") is not None
            or r.summary["verification"].get("total_claims", 0) > 0
        )
    ]

    verification_comparison: dict[str, dict[str, float | None]] | None = None
    verification_relative_deltas: dict[str, float | None] | None = None
    config_comparison: dict[str, Any] | None = None

    if len(runs_with_verification) == len(ordered_runs):
        v_metric_names = ["supported_rate", "contradicted_rate", "insufficient_rate"]
        verification_comparison = {
            m: {r.id: r.summary["verification"].get(m) for r in ordered_runs}
            for m in v_metric_names
        }

        compatible, checks, reasons = _audit_verification_compatibility(
            ordered_runs, all_same_dataset
        )
        config_comparison = {
            "compatible": compatible,
            "checks": checks,
            "reasons": reasons,
        }

        if not compatible:
            warnings.append(
                f"Runs used incompatible verification configurations; cross-run verification percentage deltas are disabled: {'; '.join(reasons)}"
            )
        elif len(ordered_runs) == 2 and all_same_dataset:
            r1, r2 = ordered_runs[0], ordered_runs[1]
            verification_relative_deltas = {}
            for m in v_metric_names:
                v1 = verification_comparison[m][r1.id]
                v2 = verification_comparison[m][r2.id]
                if v1 is None or v2 is None:
                    verification_relative_deltas[m] = None
                elif v1 == 0.0:
                    verification_relative_deltas[m] = 0.0 if v2 == 0.0 else None
                else:
                    delta_pct = ((v2 - v1) / v1) * 100.0
                    verification_relative_deltas[m] = round(delta_pct, 2)
    elif runs_with_verification:
        warnings.append(
            "Some runs in comparison do not have completed verification; "
            "verification metric comparison is omitted."
        )
        config_comparison = {
            "compatible": False,
            "checks": {
                "verifier_model": False,
                "model_revision": False,
                "threshold_version": False,
                "numerical_thresholds": False,
                "verification_strategy": False,
                "contract_version": False,
                "metric_version": False,
                "dataset_identity": all_same_dataset,
                "case_identity": False,
                "candidate_answer_mode": False,
            },
            "reasons": ["Some runs in comparison do not have completed verification."],
        }

    return {
        "runs": [
            {
                "run_id": r.id,
                "dataset_id": r.dataset_id,
                "status": r.status,
                "config": r.config,
                "summary": r.summary,
                "created_at": r.created_at.isoformat() if r.created_at else None,
            }
            for r in ordered_runs
        ],
        "metrics_comparison": metrics_comparison,
        "relative_deltas": relative_deltas,
        "verification_comparison": verification_comparison,
        "verification_relative_deltas": verification_relative_deltas,
        "config_comparison": config_comparison,
        "verification_compatibility": config_comparison,
        "dataset_ids": dataset_ids,
        "all_same_dataset": all_same_dataset,
        "all_same_top_k": all_same_top_k,
        "warnings": warnings,
    }
