"""Comprehensive test suite for Phase 4: Unified Evaluation Pipeline.

Covers all 21 required integration scenarios:
1. Retrieval-only backward compatibility.
2. Explicit verification disablement (skipped_disabled).
3. Verification enabled with valid candidate answer (completed).
4. Candidate answer source resolution hierarchy (request override vs dataset case).
5. Missing candidate answer handling (skipped_no_answer).
6. Empty retrieval evidence handling (skipped_no_evidence).
7. Successful Project 02 response handling (contract fields preservation).
8. Multiple claims verification (candidate_claims with mixed verdicts).
9. Preservation of chunk IDs and provenance across boundaries.
10. Preservation of retrieval metrics across verification failures.
11. Verifier service unavailable (failed_service_unavailable).
12. Verifier timeout (failed_timeout).
13. Verifier validation error (failed_validation).
14. Verifier inference error (failed_inference).
15. Verifier malformed response (failed_invalid_response).
16. Verification metrics aggregation (coverage, conflict_count, verified_ratio).
17. Persistence and reload via API (GET /api/v1/evaluations/{run_id}).
18. Comparison across compatible runs.
19. Comparison across incompatible verifier configurations.
20. No fabricated INSUFFICIENT verdicts on failure.
21. No false-support-rate calculation without ground-truth labels.
"""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import MagicMock
from uuid import uuid4

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.api.v1.routes.evaluations import get_verification_client
from app.core.config import settings
from app.db.database import Base, get_db
from app.db.models import Chunk, Dataset, Document, EvaluationRun
from app.main import app
from app.schemas.evaluations import EvaluationRequest
from app.schemas.shared_contract import (
    SharedClaimIn,
    SharedEvidenceRequest,
    Verdict,
)
from app.services.evaluation_service import (
    compare_evaluation_runs,
    run_retrieval_evaluation,
    run_unified_evaluation,
)

# ============================================================================
# Fixtures and Helpers
# ============================================================================


@pytest.fixture
def memory_db():
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    TestingSession = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    db = TestingSession()
    try:
        yield db
    finally:
        db.close()


@pytest.fixture
def sample_data(memory_db: Session):
    """Seed documents, chunks, and a dataset with multiple test cases."""
    # 1. Document & Chunks
    doc_hr = Document(
        id="doc_hr",
        filename="hr_policy.txt",
        content_hash="hash_hr_01",
        status="indexed",
    )
    c1 = Chunk(
        id="chunk_01",
        document_id="doc_hr",
        chunk_index=0,
        text="Full-time employees receive 20 days of paid time off per calendar year.",
        token_count=15,
    )
    c2 = Chunk(
        id="chunk_02",
        document_id="doc_hr",
        chunk_index=1,
        text="Expense reports must be submitted within 30 days of the transaction date.",
        token_count=15,
    )
    memory_db.add_all([doc_hr, c1, c2])

    # 2. Dataset Cases
    cases = [
        {
            "case_id": "c1",
            "question": "How many days PTO do employees get?",
            "answer": "Employees receive 20 days PTO.",
            "relevant_chunk_ids": ["chunk_01"],
            "relevant_document_ids": ["doc_hr"],
        },
        {
            "case_id": "c2",
            "question": "When are expense reports due?",
            "answer": "Expense reports are due within 30 days.",
            "relevant_chunk_ids": ["chunk_02"],
            "relevant_document_ids": ["doc_hr"],
        },
        {
            "case_id": "c3_no_answer",
            "question": "What is the pet policy in the office?",
            "answer": None,
            "relevant_chunk_ids": [],
            "relevant_document_ids": [],
        },
    ]

    dataset = Dataset(
        id="ds_test",
        name="test-corpus-dataset",
        version="1.0.0",
        cases=cases,
    )
    memory_db.add(dataset)
    memory_db.commit()

    return {
        "dataset": dataset,
        "doc_hr": doc_hr,
        "chunks": [c1, c2],
    }


def _make_p02_response_dict(
    request_id: str,
    verdict: Verdict = Verdict.SUPPORTED,
    chunk_ids: list[str] | None = None,
    verifier: str = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli@6f5cf0a2b59cabb106aca4c287eed12e357e90eb",
    threshold_version: str = "v2_empirical_calibrated",
) -> dict[str, Any]:
    cids = chunk_ids or ["chunk_01"]
    return {
        "contract_version": "1.0.0",
        "request_id": request_id,
        "analysis_id": f"analysis-{uuid4()}",
        "status": "completed",
        "verifier": verifier,
        "threshold_version": threshold_version,
        "thresholds_used": {
            "entailment_threshold": 0.80,
            "contradiction_threshold": 0.70,
            "conflict_threshold": 0.40,
        },
        "score_semantics": "heuristic_decision_score_uncalibrated: Not a probability.",
        "summary": {
            "total_claims": 1,
            "supported": 1 if verdict == Verdict.SUPPORTED else 0,
            "contradicted": 1 if verdict == Verdict.CONTRADICTED else 0,
            "insufficient": 1 if verdict == Verdict.INSUFFICIENT else 0,
            "supported_rate": 1.0 if verdict == Verdict.SUPPORTED else 0.0,
            "contradicted_rate": 1.0 if verdict == Verdict.CONTRADICTED else 0.0,
            "insufficient_rate": 1.0 if verdict == Verdict.INSUFFICIENT else 0.0,
            "conflict_count": 0,
            "entity_mismatch_count": 0,
        },
        "claims": [
            {
                "claim_id": "c_0",
                "text": "Full-time employees receive 20 days PTO.",
                "answer_start": 0,
                "answer_end": 40,
                "verdict": verdict.value,
                "explanation": f"Claim verified as {verdict.value}.",
                "heuristic_score": 0.95,
                "conflict_detected": False,
                "conflict_categories": [],
                "entity_resolution": {"overall_status": "exact_match", "can_verify_nli": True},
                "supporting_chunk_ids": cids if verdict == Verdict.SUPPORTED else [],
                "contradicting_chunk_ids": cids if verdict == Verdict.CONTRADICTED else [],
                "forward_passes": len(cids),
                "evidence_scores": [
                    {
                        "chunk_id": cid,
                        "document_id": "doc_hr",
                        "retrieval_score": 0.95,
                        "retrieval_rank": idx + 1,
                        "retrieval_strategy": "bm25",
                        "entailment": 0.95 if verdict == Verdict.SUPPORTED else 0.05,
                        "contradiction": 0.95 if verdict == Verdict.CONTRADICTED else 0.05,
                        "neutral": 0.90 if verdict == Verdict.INSUFFICIENT else 0.05,
                    }
                    for idx, cid in enumerate(cids)
                ],
            }
        ],
    }


# ============================================================================
# Tests
# ============================================================================


def test_01_retrieval_only_backward_compatibility(memory_db: Session, sample_data: dict[str, Any]):
    """1. Retrieval-only backward compatibility.

    enable_verification: false produces identical retrieval metrics to pre-Phase 4,
    with verification.status == 'skipped_disabled' and no verification metrics in summary.
    """
    dataset = sample_data["dataset"]
    payload = EvaluationRequest(
        dataset_id=dataset.id,
        top_k=3,
        retriever_type="bm25",
        enable_verification=False,
    )

    # Sync runner (pre-existing API)
    sync_run = run_retrieval_evaluation(memory_db, dataset, payload)

    # Top-level metric floats exist and are valid
    assert "recall_at_k" in sync_run.summary
    assert "mrr" in sync_run.summary
    assert "ndcg_at_k" in sync_run.summary
    assert "reference_context_coverage" in sync_run.summary
    assert "precision_at_k" in sync_run.summary
    assert sync_run.summary["recall_at_k"] > 0.0

    # Structured sub-sections exist
    assert "retrieval" in sync_run.summary
    assert sync_run.summary["retrieval"]["recall_at_k"] == sync_run.summary["recall_at_k"]
    assert sync_run.summary["verification"] is None

    # Case-level verification status
    for cr in sync_run.case_results:
        assert cr["verification"]["status"] == "skipped_disabled"
        assert cr["verification"]["summary"] is None
        assert cr["verification"]["claims"] == []
        assert cr["integration_metadata"]["verification_skipped"] is True
        assert cr["integration_metadata"]["skip_reason"] == "Verification is disabled."


@pytest.mark.anyio
async def test_02_explicit_verification_disablement(memory_db: Session, sample_data: dict[str, Any]):
    """2. Explicit verification disablement.

    Passing enable_verification=False guarantees the verifier client is never called,
    even if an active client is provided.
    """
    dataset = sample_data["dataset"]
    payload = EvaluationRequest(
        dataset_id=dataset.id,
        top_k=2,
        retriever_type="bm25",
        enable_verification=False,
    )

    # A mock client that would raise if verify() was invoked
    failing_client = MagicMock()
    failing_client.verify.side_effect = RuntimeError("Verifier must NOT be called!")

    run = await run_unified_evaluation(
        memory_db, dataset, payload, verification_client=failing_client
    )

    assert run.status == "completed"
    failing_client.verify.assert_not_called()
    assert run.summary["integration"]["status_counts"]["skipped_disabled"] == len(dataset.cases)


@pytest.mark.p02_integration
@pytest.mark.anyio
async def test_03_verification_enabled_with_valid_candidate_answer(
    memory_db: Session, sample_data: dict[str, Any]
):
    """3. Verification enabled with valid candidate answer.

    End-to-end verification produces completed status, claim verdicts,
    and populated verification summary metrics.
    """
    _vc = pytest.importorskip("app.services.verification_client")
    MockVerificationClient = _vc.MockVerificationClient
    dataset = sample_data["dataset"]
    payload = EvaluationRequest(
        dataset_id=dataset.id,
        top_k=2,
        retriever_type="bm25",
        enable_verification=True,
    )

    mock_client = MockVerificationClient(default_verdict=Verdict.SUPPORTED)

    run = await run_unified_evaluation(
        memory_db, dataset, payload, verification_client=mock_client
    )

    assert run.status == "completed"
    # c1 and c2 have answers and evidence -> completed
    c1_res = next(r for r in run.case_results if r["case_id"] == "c1")
    assert c1_res["verification"]["status"] == "completed"
    assert c1_res["verification"]["summary"]["supported"] == 1
    assert c1_res["verification"]["claims"][0]["verdict"] == "SUPPORTED"
    assert c1_res["integration_metadata"]["verification_skipped"] is False

    # Summary verification metrics
    v_sum = run.summary["verification"]
    assert v_sum is not None
    assert v_sum["total_claims"] == 2
    assert v_sum["supported_claims"] == 2
    assert v_sum["supported_rate"] == 1.0
    assert v_sum["verification_coverage"] == 1.0
    assert run.summary["integration"]["status_counts"]["completed"] == 2


@pytest.mark.p02_integration
@pytest.mark.anyio
async def test_04_candidate_answer_resolution_hierarchy(
    memory_db: Session, sample_data: dict[str, Any]
):
    """4. Candidate answer source resolution hierarchy.

    Request candidate_answers override takes strict precedence over dataset EvaluationCase.answer.
    """
    _vc = pytest.importorskip("app.services.verification_client")
    MockVerificationClient = _vc.MockVerificationClient
    dataset = sample_data["dataset"]
    payload = EvaluationRequest(
        dataset_id=dataset.id,
        top_k=2,
        retriever_type="bm25",
        enable_verification=True,
        candidate_answers={
            "c1": "Runtime override: full-time workers get 20 days paid leave.",
            "c3_no_answer": "Runtime answer for case 3.",
        },
    )

    recorded_answers: dict[str, str] = {}

    class RecordingMockClient(MockVerificationClient):
        async def verify(self, request: SharedEvidenceRequest):
            recorded_answers[request.request_id] = request.answer
            return await super().verify(request)

    client = RecordingMockClient(default_verdict=Verdict.SUPPORTED)

    run = await run_unified_evaluation(memory_db, dataset, payload, verification_client=client)

    # c1 used runtime override
    c1_res = next(r for r in run.case_results if r["case_id"] == "c1")
    assert c1_res["candidate_answer"] == "Runtime override: full-time workers get 20 days paid leave."

    # c2 used dataset case answer
    c2_res = next(r for r in run.case_results if r["case_id"] == "c2")
    assert c2_res["candidate_answer"] == "Expense reports are due within 30 days."


@pytest.mark.p02_integration
@pytest.mark.anyio
async def test_05_missing_candidate_answer_handling(
    memory_db: Session, sample_data: dict[str, Any]
):
    """5. Missing candidate answer handling.

    Case lacking both dataset answer and request candidate_answer -> skipped_no_answer.
    Retrieval metrics remain intact and error is None.
    """
    _vc = pytest.importorskip("app.services.verification_client")
    MockVerificationClient = _vc.MockVerificationClient
    dataset = sample_data["dataset"]
    payload = EvaluationRequest(
        dataset_id=dataset.id,
        top_k=2,
        retriever_type="bm25",
        enable_verification=True,
    )

    mock_client = MockVerificationClient(default_verdict=Verdict.SUPPORTED)
    run = await run_unified_evaluation(
        memory_db, dataset, payload, verification_client=mock_client
    )

    c3_res = next(r for r in run.case_results if r["case_id"] == "c3_no_answer")
    assert c3_res["verification"]["status"] == "skipped_no_answer"
    assert c3_res["verification"]["error"] is None
    assert c3_res["integration_metadata"]["skip_reason"] == "No candidate answer supplied in case or request."
    assert "metrics" in c3_res
    assert run.summary["integration"]["status_counts"]["skipped_no_answer"] == 1


@pytest.mark.p02_integration
@pytest.mark.anyio
async def test_06_empty_retrieval_evidence_handling(memory_db: Session):
    """6. Empty retrieval evidence handling.

    When retrieval produces 0 chunks for a query, verification is skipped with
    status skipped_no_evidence. Verifier is never called.
    """
    pytest.importorskip("app.services.verification_client")
    # Create empty dataset with no documents in DB
    ds = Dataset(
        id="ds_empty",
        name="empty-corpus",
        version="1.0.0",
        cases=[
            {
                "case_id": "c_empty",
                "question": "What is the secret passphrase?",
                "answer": "The secret is blue sky.",
                "relevant_chunk_ids": ["non_existent_chunk"],
                "relevant_document_ids": ["non_existent_doc"],
            }
        ],
    )
    memory_db.add(ds)
    memory_db.commit()

    payload = EvaluationRequest(
        dataset_id=ds.id,
        top_k=3,
        retriever_type="bm25",
        enable_verification=True,
    )

    mock_client = MagicMock()
    mock_client.verify.side_effect = RuntimeError("Should not be called on empty evidence!")

    run = await run_unified_evaluation(
        memory_db, ds, payload, verification_client=mock_client
    )

    assert run.status == "completed"
    cr = run.case_results[0]
    assert cr["verification"]["status"] == "skipped_no_evidence"
    assert cr["integration_metadata"]["skip_reason"] == "Retrieval returned zero evidence chunks."
    assert cr["retrieved"] == []
    assert cr["metrics"]["recall_at_k"] == 0.0


@pytest.mark.p02_integration
@pytest.mark.anyio
async def test_07_successful_project_02_response_handling(
    memory_db: Session, sample_data: dict[str, Any]
):
    """7. Successful Project 02 response handling.

    Validates that contract fields from the Project 02 verifier response
    (verifier, threshold_version, thresholds_used, score_semantics, claims, summary)
    are strictly mapped into case_results and integration_metadata.
    """
    _vc = pytest.importorskip("app.services.verification_client")
    VerificationClient = _vc.VerificationClient
    dataset = sample_data["dataset"]
    payload = EvaluationRequest(
        dataset_id=dataset.id,
        top_k=2,
        retriever_type="bm25",
        enable_verification=True,
    )

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode())
        resp_data = _make_p02_response_dict(
            request_id=body["request_id"],
            verdict=Verdict.SUPPORTED,
            chunk_ids=[c["chunk_id"] for c in body["evidence_chunks"]],
        )
        return httpx.Response(200, json=resp_data)

    transport = httpx.MockTransport(handler)
    client = VerificationClient(transport=transport)

    run = await run_unified_evaluation(memory_db, dataset, payload, verification_client=client)

    c1_res = next(r for r in run.case_results if r["case_id"] == "c1")
    assert c1_res["verification"]["status"] == "completed"
    meta = c1_res["integration_metadata"]
    assert meta["contract_version"] == "1.0.0"
    assert "DeBERTa-v3" in meta["verifier"]
    assert meta["threshold_version"] == "v2_empirical_calibrated"
    assert meta["thresholds_used"]["entailment_threshold"] == 0.80
    assert "Not a probability" in meta["score_semantics"]


@pytest.mark.p02_integration
@pytest.mark.anyio
async def test_08_multiple_claims_verification(
    memory_db: Session, sample_data: dict[str, Any]
):
    """8. Multiple claims verification.

    Runtime candidate_claims provides multiple claims (SUPPORTED, CONTRADICTED, INSUFFICIENT).
    Each claim result is preserved with verdict, span, and score.
    """
    _vc = pytest.importorskip("app.services.verification_client")
    MockVerificationClient = _vc.MockVerificationClient
    dataset = sample_data["dataset"]
    cl1_text = "Employees get 20 days PTO."
    cl2_text = "Expense reports are due in 100 days."
    cl3_text = "Cats are allowed."
    candidate_ans = f"{cl1_text} {cl2_text} {cl3_text}"

    s1 = candidate_ans.find(cl1_text)
    e1 = s1 + len(cl1_text)
    s2 = candidate_ans.find(cl2_text)
    e2 = s2 + len(cl2_text)
    s3 = candidate_ans.find(cl3_text)
    e3 = s3 + len(cl3_text)

    payload = EvaluationRequest(
        dataset_id=dataset.id,
        top_k=2,
        retriever_type="bm25",
        enable_verification=True,
        candidate_answers={
            "c1": candidate_ans,
        },
        candidate_claims={
            "c1": [
                SharedClaimIn(claim_id="cl_1", text=cl1_text, answer_start=s1, answer_end=e1),
                SharedClaimIn(claim_id="cl_2", text=cl2_text, answer_start=s2, answer_end=e2),
                SharedClaimIn(claim_id="cl_3", text=cl3_text, answer_start=s3, answer_end=e3),
            ]
        },
    )

    mock_client = MockVerificationClient(
        claim_verdicts={
            "cl_1": Verdict.SUPPORTED,
            "cl_2": Verdict.CONTRADICTED,
            "cl_3": Verdict.INSUFFICIENT,
        }
    )

    run = await run_unified_evaluation(
        memory_db, dataset, payload, verification_client=mock_client
    )

    c1_res = next(r for r in run.case_results if r["case_id"] == "c1")
    claims = c1_res["verification"]["claims"]
    assert len(claims) == 3
    assert claims[0]["verdict"] == "SUPPORTED"
    assert claims[1]["verdict"] == "CONTRADICTED"
    assert claims[2]["verdict"] == "INSUFFICIENT"

    c1_summary = c1_res["verification"]["summary"]
    assert c1_summary["total_claims"] == 3
    assert c1_summary["supported"] == 1
    assert c1_summary["contradicted"] == 1
    assert c1_summary["insufficient"] == 1


@pytest.mark.p02_integration
@pytest.mark.anyio
async def test_09_preservation_of_chunk_ids_and_provenance(
    memory_db: Session, sample_data: dict[str, Any]
):
    """9. Preservation of chunk IDs and provenance.

    Evidence chunk IDs sent to Project 02 match exact retrieval chunk IDs without alteration.
    Claim evidence scores preserve chunk IDs and document IDs.
    """
    _vc = pytest.importorskip("app.services.verification_client")
    MockVerificationClient = _vc.MockVerificationClient
    dataset = sample_data["dataset"]
    payload = EvaluationRequest(
        dataset_id=dataset.id,
        top_k=2,
        retriever_type="bm25",
        enable_verification=True,
    )

    captured_requests: list[SharedEvidenceRequest] = []

    class SpyClient(MockVerificationClient):
        async def verify(self, request: SharedEvidenceRequest):
            captured_requests.append(request)
            return await super().verify(request)

    client = SpyClient(default_verdict=Verdict.SUPPORTED)
    run = await run_unified_evaluation(memory_db, dataset, payload, verification_client=client)

    assert len(captured_requests) >= 1
    req = captured_requests[0]
    # Check evidence chunk models received by verifier
    for chunk in req.evidence_chunks:
        assert chunk.chunk_id in ["chunk_01", "chunk_02"]
        assert chunk.document_id == "doc_hr"
        assert chunk.retrieval_strategy == "bm25"
        assert chunk.retrieval_rank in [1, 2]

    c1_res = next(r for r in run.case_results if r["case_id"] == "c1")
    supporting_chunk_ids = c1_res["verification"]["claims"][0]["supporting_chunk_ids"]
    assert "chunk_01" in supporting_chunk_ids


@pytest.mark.p02_integration
@pytest.mark.anyio
async def test_10_preservation_of_retrieval_metrics_across_verification_failures(
    memory_db: Session, sample_data: dict[str, Any]
):
    """10. Preservation of retrieval metrics across verification failures.

    When verification fails (e.g. 503 Service Unavailable), the retrieval metrics
    must match the baseline retrieval-only run exactly.
    """
    _vc = pytest.importorskip("app.services.verification_client")
    MockVerificationClient = _vc.MockVerificationClient
    dataset = sample_data["dataset"]
    payload_base = EvaluationRequest(
        dataset_id=dataset.id,
        top_k=2,
        retriever_type="bm25",
        enable_verification=False,
    )
    baseline_run = await run_unified_evaluation(memory_db, dataset, payload_base)

    # Now run with failing verification client
    payload_fail = EvaluationRequest(
        dataset_id=dataset.id,
        top_k=2,
        retriever_type="bm25",
        enable_verification=True,
    )
    fail_client = MockVerificationClient(simulate_unavailable=True)
    failing_run = await run_unified_evaluation(
        memory_db, dataset, payload_fail, verification_client=fail_client
    )

    # Retrieval metrics must be exactly identical
    assert failing_run.summary["recall_at_k"] == baseline_run.summary["recall_at_k"]
    assert failing_run.summary["mrr"] == baseline_run.summary["mrr"]
    assert failing_run.summary["ndcg_at_k"] == baseline_run.summary["ndcg_at_k"]
    assert (
        failing_run.summary["reference_context_coverage"]
        == baseline_run.summary["reference_context_coverage"]
    )
    assert failing_run.summary["precision_at_k"] == baseline_run.summary["precision_at_k"]

    # Retrieval section also identical
    assert failing_run.summary["retrieval"] == baseline_run.summary["retrieval"]


@pytest.mark.p02_integration
@pytest.mark.anyio
async def test_11_verifier_service_unavailable(
    memory_db: Session, sample_data: dict[str, Any]
):
    """11. Verifier service unavailable (503).

    Returns failed_service_unavailable status with captured error details.
    """
    _vc = pytest.importorskip("app.services.verification_client")
    VerificationClient = _vc.VerificationClient
    dataset = sample_data["dataset"]
    payload = EvaluationRequest(
        dataset_id=dataset.id,
        top_k=2,
        retriever_type="bm25",
        enable_verification=True,
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            503,
            json={
                "contract_version": "1.0.0",
                "request_id": "req-fail",
                "status": "error",
                "error": {
                    "error_code": "MODEL_UNAVAILABLE",
                    "message": "DeBERTa NLI model failed to initialize.",
                },
            },
        )

    client = VerificationClient(transport=httpx.MockTransport(handler), max_retries=1)
    run = await run_unified_evaluation(memory_db, dataset, payload, verification_client=client)

    c1_res = next(r for r in run.case_results if r["case_id"] == "c1")
    assert c1_res["verification"]["status"] == "failed_service_unavailable"
    assert "MODEL_UNAVAILABLE" in c1_res["verification"]["error"]["error_code"]
    assert run.summary["integration"]["status_counts"]["failed_service_unavailable"] >= 1


@pytest.mark.p02_integration
@pytest.mark.anyio
async def test_12_verifier_timeout(memory_db: Session, sample_data: dict[str, Any]):
    """12. Verifier timeout.

    When requests exceed timeout, status is failed_timeout.
    """
    _vc = pytest.importorskip("app.services.verification_client")
    VerificationClient = _vc.VerificationClient
    dataset = sample_data["dataset"]
    payload = EvaluationRequest(
        dataset_id=dataset.id,
        top_k=2,
        retriever_type="bm25",
        enable_verification=True,
    )

    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("Request read timed out.")

    client = VerificationClient(transport=httpx.MockTransport(timeout_handler), max_retries=1)
    run = await run_unified_evaluation(memory_db, dataset, payload, verification_client=client)

    c1_res = next(r for r in run.case_results if r["case_id"] == "c1")
    assert c1_res["verification"]["status"] == "failed_timeout"
    assert "timed out" in c1_res["verification"]["error"]["message"].lower()


@pytest.mark.p02_integration
@pytest.mark.anyio
async def test_13_verifier_validation_error(
    memory_db: Session, sample_data: dict[str, Any]
):
    """13. Verifier validation error (422).

    Status is failed_validation and error is captured.
    """
    _vc = pytest.importorskip("app.services.verification_client")
    VerificationClient = _vc.VerificationClient
    dataset = sample_data["dataset"]
    payload = EvaluationRequest(
        dataset_id=dataset.id,
        top_k=2,
        retriever_type="bm25",
        enable_verification=True,
    )

    def val_err_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            422,
            json={
                "contract_version": "1.0.0",
                "request_id": "req-val-fail",
                "status": "error",
                "error": {
                    "error_code": "INVALID_REQUEST",
                    "message": "Field 'claims' failed validation.",
                },
            },
        )

    client = VerificationClient(transport=httpx.MockTransport(val_err_handler), max_retries=2)
    run = await run_unified_evaluation(memory_db, dataset, payload, verification_client=client)

    c1_res = next(r for r in run.case_results if r["case_id"] == "c1")
    assert c1_res["verification"]["status"] == "failed_validation"
    assert "INVALID_REQUEST" in c1_res["verification"]["error"]["error_code"]


@pytest.mark.p02_integration
@pytest.mark.anyio
async def test_14_verifier_inference_error(
    memory_db: Session, sample_data: dict[str, Any]
):
    """14. Verifier inference error (500).

    Status is failed_inference and error is captured.
    """
    _vc = pytest.importorskip("app.services.verification_client")
    VerificationClient = _vc.VerificationClient
    dataset = sample_data["dataset"]
    payload = EvaluationRequest(
        dataset_id=dataset.id,
        top_k=2,
        retriever_type="bm25",
        enable_verification=True,
    )

    def inf_err_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            500,
            json={
                "contract_version": "1.0.0",
                "request_id": "req-inf-fail",
                "status": "error",
                "error": {
                    "error_code": "INFERENCE_FAILURE",
                    "message": "CUDA out of memory during forward pass.",
                },
            },
        )

    client = VerificationClient(transport=httpx.MockTransport(inf_err_handler), max_retries=1)
    run = await run_unified_evaluation(memory_db, dataset, payload, verification_client=client)

    c1_res = next(r for r in run.case_results if r["case_id"] == "c1")
    assert c1_res["verification"]["status"] == "failed_inference"
    assert "INFERENCE_FAILURE" in c1_res["verification"]["error"]["error_code"]


@pytest.mark.p02_integration
@pytest.mark.anyio
async def test_15_verifier_malformed_response(
    memory_db: Session, sample_data: dict[str, Any]
):
    """15. Verifier malformed response.

    When verifier returns 200 with invalid schema body, status is failed_invalid_response.
    """
    _vc = pytest.importorskip("app.services.verification_client")
    VerificationClient = _vc.VerificationClient
    dataset = sample_data["dataset"]
    payload = EvaluationRequest(
        dataset_id=dataset.id,
        top_k=2,
        retriever_type="bm25",
        enable_verification=True,
    )

    def bad_json_handler(request: httpx.Request) -> httpx.Response:
        # Missing required contract fields
        return httpx.Response(200, json={"status": "all_good", "result": 123})

    client = VerificationClient(transport=httpx.MockTransport(bad_json_handler), max_retries=1)
    run = await run_unified_evaluation(memory_db, dataset, payload, verification_client=client)

    c1_res = next(r for r in run.case_results if r["case_id"] == "c1")
    assert c1_res["verification"]["status"] == "failed_invalid_response"
    assert c1_res["verification"]["error"]["error_code"] == "INVALID_RESPONSE_SCHEMA"


@pytest.mark.p02_integration
@pytest.mark.anyio
async def test_16_verification_metrics_aggregation(
    memory_db: Session, sample_data: dict[str, Any]
):
    """16. Verification metrics aggregation.

    Summary correctly calculates total_claims, supported, contradicted, insufficient,
    coverage, verified_ratio, conflict_count, and rates.
    """
    _vc = pytest.importorskip("app.services.verification_client")
    MockVerificationClient = _vc.MockVerificationClient
    dataset = sample_data["dataset"]
    payload = EvaluationRequest(
        dataset_id=dataset.id,
        top_k=2,
        retriever_type="bm25",
        enable_verification=True,
        candidate_answers={
            "c1": "PTO is 20 days.",
            "c2": "Expense reports are due never.",
        },
    )

    mock_client = MockVerificationClient(
        claim_verdicts={
            "c_0": Verdict.SUPPORTED,
        }
    )
    # Customize for case 2: CONTRADICTED
    async def custom_verify(request: SharedEvidenceRequest):
        verdict = Verdict.CONTRADICTED if "never" in request.answer else Verdict.SUPPORTED
        res = _make_p02_response_dict(request.request_id, verdict=verdict)
        from app.schemas.shared_contract import SharedVerificationResponse
        return SharedVerificationResponse.model_validate(res)

    mock_client.verify = MagicMock(side_effect=custom_verify)  # type: ignore

    run = await run_unified_evaluation(
        memory_db, dataset, payload, verification_client=mock_client
    )

    v_sum = run.summary["verification"]
    assert v_sum is not None
    assert v_sum["total_claims"] == 2
    assert v_sum["supported_claims"] == 1
    assert v_sum["contradicted_claims"] == 1
    assert v_sum["insufficient_claims"] == 0
    assert v_sum["supported_rate"] == 0.5
    assert v_sum["contradicted_rate"] == 0.5
    assert v_sum["verification_coverage"] == 1.0


@pytest.mark.p02_integration
def test_17_persistence_and_reload_via_api(memory_db: Session, sample_data: dict[str, Any]):
    """17. Persistence and reload via API.

    EvaluationRun is persisted to DB and reloadable via GET /api/v1/evaluations/{id}.
    All verification fields and metadata survive SQLite round-trip.
    """
    _vc = pytest.importorskip("app.services.verification_client")
    MockVerificationClient = _vc.MockVerificationClient
    dataset = sample_data["dataset"]

    # Setup TestClient with DB override and MockVerificationClient
    app.dependency_overrides[get_db] = lambda: memory_db
    mock_client = MockVerificationClient(default_verdict=Verdict.SUPPORTED)
    app.dependency_overrides[get_verification_client] = lambda: mock_client

    try:
        with TestClient(app, headers={"X-EvalForge-Service-Token": settings.service_token}) as client:
            res_create = client.post(
                "/api/v1/evaluations",
                json={
                    "dataset_id": dataset.id,
                    "top_k": 2,
                    "retriever_type": "bm25",
                    "enable_verification": True,
                },
            )
            assert res_create.status_code == 201
            created_data = res_create.json()
            run_id = created_data["run_id"]

            # Reload via GET
            res_get = client.get(f"/api/v1/evaluations/{run_id}")
            assert res_get.status_code == 200
            get_data = res_get.json()

            assert get_data["run_id"] == run_id
            assert get_data["summary"]["retrieval"] is not None
            assert get_data["summary"]["verification"] is not None
            assert get_data["summary"]["verification"]["supported_claims"] == 2

            # Verify case result structure
            c1_result = next(r for r in get_data["case_results"] if r["case_id"] == "c1")
            assert c1_result["verification"]["status"] == "completed"
            assert c1_result["verification"]["claims"][0]["verdict"] == "SUPPORTED"
            assert c1_result["integration_metadata"]["contract_version"] == "1.0.0"
    finally:
        app.dependency_overrides.clear()


def test_18_comparison_across_compatible_runs(memory_db: Session, sample_data: dict[str, Any]):
    """18. Comparison across compatible runs.

    Two runs with identical verifier and threshold_version produce
    verification_comparison and valid verification_relative_deltas.
    """
    ds = sample_data["dataset"]

    run1 = EvaluationRun(
        id="run_comp_1",
        dataset_id=ds.id,
        status="completed",
        config={
            "top_k": 3,
            "retriever": "bm25",
            "enable_verification": True,
            "case_ids": ["case_1"],
            "candidate_answer_mode": "runtime_override",
            "verification": {
                "strategy": "conflict_aware_composite",
                "contract_version": "1.0.0",
                "metric_version": "1.0.0",
                "verifier": "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli@6f5cf0a2b59cabb106aca4c287eed12e357e90eb",
                "threshold_version": "v2_empirical_calibrated",
                "thresholds_used": {"entailment": 0.55, "contradiction": 0.45},
                "candidate_answer_mode": "runtime_override",
                "case_ids": ["case_1"],
            },
        },
        summary={
            "recall_at_k": 0.5,
            "mrr": 0.5,
            "retrieval": {"recall_at_k": 0.5, "mrr": 0.5},
            "verification": {
                "total_claims": 10,
                "supported_rate": 0.50,
                "contradicted_rate": 0.20,
                "insufficient_rate": 0.30,
                "verification_coverage": 1.0,
            },
            "integration": {
                "verifier": "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli@6f5cf0a2b59cabb106aca4c287eed12e357e90eb",
                "threshold_version": "v2_empirical_calibrated",
            },
        },
        case_results=[],
    )

    run2 = EvaluationRun(
        id="run_comp_2",
        dataset_id=ds.id,
        status="completed",
        config={
            "top_k": 3,
            "retriever": "hybrid",
            "enable_verification": True,
            "case_ids": ["case_1"],
            "candidate_answer_mode": "runtime_override",
            "verification": {
                "strategy": "conflict_aware_composite",
                "contract_version": "1.0.0",
                "metric_version": "1.0.0",
                "verifier": "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli@6f5cf0a2b59cabb106aca4c287eed12e357e90eb",
                "threshold_version": "v2_empirical_calibrated",
                "thresholds_used": {"entailment": 0.55, "contradiction": 0.45},
                "candidate_answer_mode": "runtime_override",
                "case_ids": ["case_1"],
            },
        },
        summary={
            "recall_at_k": 0.8,
            "mrr": 0.8,
            "retrieval": {"recall_at_k": 0.8, "mrr": 0.8},
            "verification": {
                "total_claims": 10,
                "supported_rate": 0.75,
                "contradicted_rate": 0.10,
                "insufficient_rate": 0.15,
                "verification_coverage": 1.0,
            },
            "integration": {
                "verifier": "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli@6f5cf0a2b59cabb106aca4c287eed12e357e90eb",
                "threshold_version": "v2_empirical_calibrated",
            },
        },
        case_results=[],
    )

    memory_db.add_all([run1, run2])
    memory_db.commit()

    comparison = compare_evaluation_runs(memory_db, ["run_comp_1", "run_comp_2"])

    assert not any("incompatible" in w.lower() for w in comparison["warnings"])
    assert comparison["verification_comparison"] is not None
    assert "supported_rate" in comparison["verification_comparison"]

    # Deltas
    v_deltas = comparison["verification_relative_deltas"]
    assert v_deltas is not None
    # 0.75 vs 0.50 -> +50.0% relative improvement
    assert v_deltas["supported_rate"] == pytest.approx(50.0)


def test_19_comparison_across_incompatible_verifier_configurations(
    memory_db: Session, sample_data: dict[str, Any]
):
    """19. Comparison across incompatible verifier configurations.

    When verifiers or threshold versions differ across runs, verifier_compatible is False,
    a prominent warning is emitted, and relative deltas are disabled.
    """
    ds = sample_data["dataset"]

    run1 = EvaluationRun(
        id="run_incomp_1",
        dataset_id=ds.id,
        status="completed",
        config={
            "top_k": 3,
            "enable_verification": True,
            "verification": {
                "verifier": "DeBERTa-v3@revision_A",
                "threshold_version": "v1_default",
            },
        },
        summary={
            "recall_at_k": 0.5,
            "verification": {
                "total_claims": 10,
                "supported_rate": 0.50,
                "contradicted_rate": 0.20,
                "insufficient_rate": 0.30,
            },
        },
        case_results=[],
    )

    run2 = EvaluationRun(
        id="run_incomp_2",
        dataset_id=ds.id,
        status="completed",
        config={
            "top_k": 3,
            "enable_verification": True,
            "verification": {
                "verifier": "DeBERTa-v3@revision_B",
                "threshold_version": "v2_empirical",
            },
        },
        summary={
            "recall_at_k": 0.8,
            "verification": {
                "total_claims": 10,
                "supported_rate": 0.75,
                "contradicted_rate": 0.10,
                "insufficient_rate": 0.15,
            },
        },
        case_results=[],
    )

    memory_db.add_all([run1, run2])
    memory_db.commit()

    comparison = compare_evaluation_runs(memory_db, ["run_incomp_1", "run_incomp_2"])

    assert any("incompatible" in w.lower() for w in comparison["warnings"])
    # Relative percentage deltas must be None to prevent misleading conclusions
    assert comparison["verification_relative_deltas"] is None


@pytest.mark.p02_integration
@pytest.mark.anyio
async def test_20_no_fabricated_insufficient_verdicts_on_failure(
    memory_db: Session, sample_data: dict[str, Any]
):
    """20. No fabricated INSUFFICIENT verdicts on failure.

    When verification fails (e.g. 503, 500, timeout), claims list must remain empty
    and summary must remain None. Pipeline must NOT create synthetic INSUFFICIENT verdicts.
    """
    _vc = pytest.importorskip("app.services.verification_client")
    MockVerificationClient = _vc.MockVerificationClient
    dataset = sample_data["dataset"]
    payload = EvaluationRequest(
        dataset_id=dataset.id,
        top_k=2,
        retriever_type="bm25",
        enable_verification=True,
    )

    client = MockVerificationClient(simulate_unavailable=True)
    run = await run_unified_evaluation(memory_db, dataset, payload, verification_client=client)

    c1_res = next(r for r in run.case_results if r["case_id"] == "c1")
    assert c1_res["verification"]["status"] == "failed_service_unavailable"
    assert c1_res["verification"]["claims"] == []
    assert c1_res["verification"]["summary"] is None


@pytest.mark.p02_integration
@pytest.mark.anyio
async def test_21_no_false_support_rate_without_ground_truth(
    memory_db: Session, sample_data: dict[str, Any]
):
    """21. No false-support-rate calculation without ground-truth labels.

    In the absence of ground-truth hallucination annotations in the dataset,
    false_support_rate in summary must strictly remain None.
    """
    _vc = pytest.importorskip("app.services.verification_client")
    MockVerificationClient = _vc.MockVerificationClient
    dataset = sample_data["dataset"]
    payload = EvaluationRequest(
        dataset_id=dataset.id,
        top_k=2,
        retriever_type="bm25",
        enable_verification=True,
    )

    client = MockVerificationClient(default_verdict=Verdict.SUPPORTED)
    run = await run_unified_evaluation(memory_db, dataset, payload, verification_client=client)

    v_sum = run.summary["verification"]
    assert v_sum is not None
    assert v_sum["false_support_rate"] is None
