"""Comprehensive test suite for Phase 4.1: Corrective Hardening.

Covers all Phase 4.1 requirements:
- F-01: Reference Answer vs Candidate Answer Separation & Anti-Leakage
- F-02: Decoupled Verification Coverage & Zero-Claim / Failure Accounting
- F-03: Strict 10-Dimension Comparison Compatibility & Diagnostics
- F-04: Metric Name Harmonization (dual-key access across case and run summaries)
- F-05: Persistence Round-Trip and API Comparison Responses
"""

from __future__ import annotations

from typing import Any
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.db.database import Base
from app.db.models import Chunk, Dataset, Document, EvaluationRun
from app.main import app
from app.schemas.evaluations import EvaluationRequest
from app.schemas.shared_contract import (
    SharedClaimResult,
    SharedEvidenceRequest,
    SharedVerificationResponse,
    SharedVerificationSummary,
    Verdict,
)
from app.services.evaluation_service import (
    compare_evaluation_runs,
    run_unified_evaluation,
)

# ============================================================================
# Fixtures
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
def sample_corpus(memory_db: Session):
    """Seed documents and chunks for evaluation testing."""
    doc = Document(
        id="doc_hr",
        filename="company_policy.txt",
        content_hash="hash_policy_01",
        status="indexed",
    )
    c1 = Chunk(
        id="chunk_01",
        document_id="doc_hr",
        chunk_index=0,
        text="Full-time employees receive 20 days of paid time off each calendar year.",
        token_count=15,
    )
    c2 = Chunk(
        id="chunk_02",
        document_id="doc_hr",
        chunk_index=1,
        text="All business expense reports must be submitted within 30 days of purchase.",
        token_count=15,
    )
    memory_db.add_all([doc, c1, c2])
    memory_db.commit()
    return {"doc": doc, "c1": c1, "c2": c2}


def _create_mock_response(
    request: SharedEvidenceRequest,
    supported: int = 1,
    contradicted: int = 0,
    insufficient: int = 0,
    verifier: str = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli@6f5cf0a2b59cabb106aca4c287eed12e357e90eb",
    threshold_version: str = "v2_empirical_calibrated",
    thresholds_used: dict[str, Any] | None = None,
) -> SharedVerificationResponse:
    if thresholds_used is None:
        thresholds_used = {"entailment": 0.55, "contradiction": 0.45}
    tot = supported + contradicted + insufficient

    claims = []
    if request.claims:
        for idx, cl in enumerate(request.claims):
            claims.append(
                SharedClaimResult(
                    claim_id=cl.claim_id,
                    text=cl.text,
                    answer_start=cl.answer_start,
                    answer_end=cl.answer_end,
                    verdict=Verdict.SUPPORTED if idx == 0 else Verdict.INSUFFICIENT,
                    explanation="Verification completed.",
                    supporting_chunk_ids=["chunk_01"],
                )
            )
    elif tot > 0:
        claims.append(
            SharedClaimResult(
                claim_id="cl_auto_0",
                text=request.answer[: min(10, len(request.answer))],
                answer_start=0,
                answer_end=min(10, len(request.answer)),
                verdict=Verdict.SUPPORTED,
                explanation="Synthesized verification.",
                supporting_chunk_ids=["chunk_01"],
            )
        )

    return SharedVerificationResponse(
        contract_version="1.0.0",
        request_id=request.request_id,
        analysis_id=f"analysis_{uuid4().hex[:8]}",
        status="completed",
        verifier=verifier,
        threshold_version=threshold_version,
        thresholds_used=thresholds_used,
        score_semantics="calibrated_probabilities",
        summary=SharedVerificationSummary(
            total_claims=len(claims),
            supported=supported,
            contradicted=contradicted,
            insufficient=insufficient,
            supported_rate=round(supported / len(claims), 4) if claims else 0.0,
            contradicted_rate=round(contradicted / len(claims), 4) if claims else 0.0,
            insufficient_rate=round(insufficient / len(claims), 4) if claims else 0.0,
        ),
        claims=claims,
    )


# ============================================================================
# F-01: Reference Answer vs Candidate Answer Separation & Anti-Leakage
# ============================================================================


@pytest.mark.p02_integration
@pytest.mark.anyio
async def test_f01_reference_answer_only_never_sent_to_verifier(
    memory_db: Session, sample_corpus: dict[str, Any]
):
    """Case with only reference_answer must NEVER be sent to verifier."""
    _vc = pytest.importorskip("app.services.verification_client")
    MockVerificationClient = _vc.MockVerificationClient
    dataset = Dataset(
        id="ds_ref_only",
        name="reference-only-dataset",
        cases=[
            {
                "case_id": "c1",
                "question": "How many PTO days?",
                "reference_answer": "Ground truth: 20 days PTO.",
                "candidate_answer": None,
                "relevant_chunk_ids": ["chunk_01"],
            }
        ],
    )
    memory_db.add(dataset)
    memory_db.commit()

    called = False

    async def handler(req: SharedEvidenceRequest) -> SharedVerificationResponse:
        nonlocal called
        called = True
        return _create_mock_response(req)

    v_client = MockVerificationClient(custom_handler=handler)

    req = EvaluationRequest(
        dataset_id=dataset.id,
        top_k=2,
        retriever_type="bm25",
        enable_verification=True,
    )
    run = await run_unified_evaluation(memory_db, dataset, req, verification_client=v_client)

    assert not called, "Verifier must NEVER be called when candidate_answer is absent!"
    cr = run.case_results[0]
    assert cr["reference_answer"] == "Ground truth: 20 days PTO."
    assert cr["candidate_answer"] is None
    assert cr["candidate_source"] is None
    assert cr["verification"]["status"] == "skipped_no_answer"
    assert cr["integration_metadata"]["verification_skipped"] is True


@pytest.mark.p02_integration
@pytest.mark.anyio
async def test_f01_candidate_answer_only_verified_successfully(
    memory_db: Session, sample_corpus: dict[str, Any]
):
    """Case with candidate_answer only is verified and tracked as case_candidate."""
    _vc = pytest.importorskip("app.services.verification_client")
    MockVerificationClient = _vc.MockVerificationClient
    dataset = Dataset(
        id="ds_cand_only",
        name="candidate-only-dataset",
        cases=[
            {
                "case_id": "c1",
                "question": "How many PTO days?",
                "reference_answer": None,
                "candidate_answer": "Employees receive 20 days PTO.",
                "relevant_chunk_ids": ["chunk_01"],
            }
        ],
    )
    memory_db.add(dataset)
    memory_db.commit()

    received_answer = None

    async def handler(req: SharedEvidenceRequest) -> SharedVerificationResponse:
        nonlocal received_answer
        received_answer = req.answer
        return _create_mock_response(req)

    v_client = MockVerificationClient(custom_handler=handler)

    req = EvaluationRequest(
        dataset_id=dataset.id,
        top_k=2,
        retriever_type="bm25",
        enable_verification=True,
    )
    run = await run_unified_evaluation(memory_db, dataset, req, verification_client=v_client)

    assert received_answer == "Employees receive 20 days PTO."
    cr = run.case_results[0]
    assert cr["reference_answer"] is None
    assert cr["candidate_answer"] == "Employees receive 20 days PTO."
    assert cr["candidate_source"] == "case_candidate"
    assert cr["verification"]["status"] == "completed"


@pytest.mark.p02_integration
@pytest.mark.anyio
async def test_f01_both_answers_present_only_candidate_sent_to_verifier(
    memory_db: Session, sample_corpus: dict[str, Any]
):
    """When both answers exist, reference is preserved and ONLY candidate is sent."""
    _vc = pytest.importorskip("app.services.verification_client")
    MockVerificationClient = _vc.MockVerificationClient
    dataset = Dataset(
        id="ds_both",
        name="both-answers-dataset",
        cases=[
            {
                "case_id": "c1",
                "question": "How many PTO days?",
                "reference_answer": "REF_SECRET_GOLDEN_GROUND_TRUTH",
                "candidate_answer": "CANDIDATE_MODEL_GENERATED_ANSWER",
                "relevant_chunk_ids": ["chunk_01"],
            }
        ],
    )
    memory_db.add(dataset)
    memory_db.commit()

    sent_to_verifier = None

    async def handler(req: SharedEvidenceRequest) -> SharedVerificationResponse:
        nonlocal sent_to_verifier
        sent_to_verifier = req.answer
        return _create_mock_response(req)

    v_client = MockVerificationClient(custom_handler=handler)

    req = EvaluationRequest(
        dataset_id=dataset.id,
        top_k=2,
        retriever_type="bm25",
        enable_verification=True,
    )
    run = await run_unified_evaluation(memory_db, dataset, req, verification_client=v_client)

    # Anti-leakage checks
    assert sent_to_verifier == "CANDIDATE_MODEL_GENERATED_ANSWER"
    assert "REF_SECRET_GOLDEN_GROUND_TRUTH" not in sent_to_verifier

    cr = run.case_results[0]
    assert cr["reference_answer"] == "REF_SECRET_GOLDEN_GROUND_TRUTH"
    assert cr["candidate_answer"] == "CANDIDATE_MODEL_GENERATED_ANSWER"
    assert cr["candidate_source"] == "case_candidate"
    assert cr["verification"]["status"] == "completed"


@pytest.mark.p02_integration
@pytest.mark.anyio
async def test_f01_runtime_override_preempts_case_candidate(
    memory_db: Session, sample_corpus: dict[str, Any]
):
    """Runtime candidate_answers override preempts stored case candidate_answer."""
    _vc = pytest.importorskip("app.services.verification_client")
    MockVerificationClient = _vc.MockVerificationClient
    dataset = Dataset(
        id="ds_override",
        name="override-dataset",
        cases=[
            {
                "case_id": "c1",
                "question": "How many PTO days?",
                "reference_answer": "Reference answer",
                "candidate_answer": "Stored case candidate answer",
                "relevant_chunk_ids": ["chunk_01"],
            }
        ],
    )
    memory_db.add(dataset)
    memory_db.commit()

    sent_answer = None

    async def handler(req: SharedEvidenceRequest) -> SharedVerificationResponse:
        nonlocal sent_answer
        sent_answer = req.answer
        return _create_mock_response(req)

    v_client = MockVerificationClient(custom_handler=handler)

    req = EvaluationRequest(
        dataset_id=dataset.id,
        top_k=2,
        retriever_type="bm25",
        enable_verification=True,
        candidate_answers={"c1": "Runtime injected candidate answer"},
    )
    run = await run_unified_evaluation(memory_db, dataset, req, verification_client=v_client)

    assert sent_answer == "Runtime injected candidate answer"
    cr = run.case_results[0]
    assert cr["candidate_answer"] == "Runtime injected candidate answer"
    assert cr["candidate_source"] == "runtime_override"
    assert cr["reference_answer"] == "Reference answer"


@pytest.mark.p02_integration
@pytest.mark.anyio
async def test_f01_legacy_answer_fallback_when_reference_absent(
    memory_db: Session, sample_corpus: dict[str, Any]
):
    """Deprecated 'answer' field falls back to candidate_answer only when reference_answer is absent."""
    _vc = pytest.importorskip("app.services.verification_client")
    MockVerificationClient = _vc.MockVerificationClient
    dataset = Dataset(
        id="ds_legacy",
        name="legacy-dataset",
        cases=[
            {
                "case_id": "c1",
                "question": "How many PTO days?",
                "answer": "Legacy answer text",
                "relevant_chunk_ids": ["chunk_01"],
            }
        ],
    )
    memory_db.add(dataset)
    memory_db.commit()

    sent_answer = None

    async def handler(req: SharedEvidenceRequest) -> SharedVerificationResponse:
        nonlocal sent_answer
        sent_answer = req.answer
        return _create_mock_response(req)

    v_client = MockVerificationClient(custom_handler=handler)

    req = EvaluationRequest(
        dataset_id=dataset.id,
        top_k=2,
        retriever_type="bm25",
        enable_verification=True,
    )
    run = await run_unified_evaluation(memory_db, dataset, req, verification_client=v_client)

    assert sent_answer == "Legacy answer text"
    cr = run.case_results[0]
    assert cr["candidate_source"] == "legacy_fallback"
    assert "legacy 'answer' field" in cr["integration_metadata"]["legacy_answer_warning"]


# ============================================================================
# F-02: Decoupled Verification Coverage & Zero-Claim / Failure Accounting
# ============================================================================


@pytest.mark.p02_integration
@pytest.mark.anyio
async def test_f02_decoupled_coverage_metrics_partial_answers(
    memory_db: Session, sample_corpus: dict[str, Any]
):
    """10 cases total, but only 1 case has candidate answer:
    - answerable_verification_coverage must be 1.0 (1/1)
    - dataset_verification_ratio must be 0.1 (1/10)
    """
    _vc = pytest.importorskip("app.services.verification_client")
    MockVerificationClient = _vc.MockVerificationClient
    cases = []
    # 1 answerable case
    cases.append({
        "case_id": "c_ans",
        "question": "How many PTO days?",
        "candidate_answer": "20 days PTO.",
        "relevant_chunk_ids": ["chunk_01"],
    })
    # 9 unanswerable cases (reference answer only)
    for i in range(9):
        cases.append({
            "case_id": f"c_no_ans_{i}",
            "question": f"Question {i}?",
            "reference_answer": f"Ref {i}",
            "candidate_answer": None,
            "relevant_chunk_ids": ["chunk_01"],
        })

    dataset = Dataset(id="ds_partial_10", name="partial-10", cases=cases)
    memory_db.add(dataset)
    memory_db.commit()

    v_client = MockVerificationClient(
        custom_handler=lambda req: _create_mock_response(req, supported=1)
    )

    req = EvaluationRequest(
        dataset_id=dataset.id,
        top_k=2,
        retriever_type="bm25",
        enable_verification=True,
    )
    run = await run_unified_evaluation(memory_db, dataset, req, verification_client=v_client)

    v_summary = run.summary["verification"]
    assert v_summary["total_requested_cases"] == 10
    assert v_summary["total_answerable_cases"] == 1
    assert v_summary["completed_cases"] == 1
    assert v_summary["completed_answerable_cases"] == 1
    assert v_summary["answerable_verification_coverage"] == 1.0
    assert v_summary["dataset_verification_ratio"] == 0.1
    assert v_summary["verification_coverage"] == 1.0

    # Ensure decoupled
    assert v_summary["dataset_verification_ratio"] != v_summary["answerable_verification_coverage"]


@pytest.mark.p02_integration
@pytest.mark.anyio
async def test_f02_zero_answerable_cases_returns_none_coverage(
    memory_db: Session, sample_corpus: dict[str, Any]
):
    """When dataset has 0 answerable cases, answerable_verification_coverage is None."""
    pytest.importorskip("app.services.verification_client")
    cases = [
        {
            "case_id": f"c_{i}",
            "question": f"Question {i}?",
            "reference_answer": f"Ref {i}",
            "candidate_answer": None,
            "relevant_chunk_ids": ["chunk_01"],
        }
        for i in range(3)
    ]
    dataset = Dataset(id="ds_zero_ans", name="zero-ans", cases=cases)
    memory_db.add(dataset)
    memory_db.commit()

    req = EvaluationRequest(
        dataset_id=dataset.id,
        top_k=2,
        retriever_type="bm25",
        enable_verification=True,
    )
    run = await run_unified_evaluation(memory_db, dataset, req)

    v_summary = run.summary["verification"]
    assert v_summary["total_answerable_cases"] == 0
    assert v_summary["answerable_verification_coverage"] is None
    assert v_summary["verification_coverage"] is None
    assert v_summary["dataset_verification_ratio"] == 0.0


@pytest.mark.p02_integration
@pytest.mark.anyio
async def test_f02_zero_claim_completed_case_vs_failure_accounting(
    memory_db: Session, sample_corpus: dict[str, Any]
):
    """Zero-claim completed case completes cleanly and increments zero_claim_completed_cases,
    while a service error does NOT count as completed."""
    _vc = pytest.importorskip("app.services.verification_client")
    MockVerificationClient = _vc.MockVerificationClient
    VerificationServiceUnavailableError = _vc.VerificationServiceUnavailableError
    cases = [
        {
            "case_id": "c_zero_claim",
            "question": "How many days?",
            "candidate_answer": "Candidate with no claims",
            "relevant_chunk_ids": ["chunk_01"],
        },
        {
            "case_id": "c_failing",
            "question": "When are reports due?",
            "candidate_answer": "Candidate that triggers error",
            "relevant_chunk_ids": ["chunk_02"],
        },
    ]
    dataset = Dataset(id="ds_zero_and_fail", name="zero-and-fail", cases=cases)
    memory_db.add(dataset)
    memory_db.commit()

    async def handler(req: SharedEvidenceRequest) -> SharedVerificationResponse:
        if "zero_claim" in req.request_id:
            # 0 claims, but completed successfully
            return SharedVerificationResponse(
                contract_version="1.0.0",
                request_id=req.request_id,
                analysis_id=f"analysis_{uuid4().hex[:8]}",
                status="completed",
                verifier="test-verifier@rev_1",
                threshold_version="v1",
                thresholds_used={"entailment": 0.5},
                score_semantics="calibrated_probabilities",
                summary=SharedVerificationSummary(
                    total_claims=0,
                    supported=0,
                    contradicted=0,
                    insufficient=0,
                ),
                claims=[],
            )
        # Service unavailable for the second case
        raise VerificationServiceUnavailableError("Project 02 offline", status_code=503)

    v_client = MockVerificationClient(custom_handler=handler)

    req = EvaluationRequest(
        dataset_id=dataset.id,
        top_k=2,
        retriever_type="bm25",
        enable_verification=True,
    )
    run = await run_unified_evaluation(memory_db, dataset, req, verification_client=v_client)

    v_summary = run.summary["verification"]
    status_counts = run.summary["integration"]["status_counts"]

    assert status_counts["completed"] == 1
    assert status_counts["failed_service_unavailable"] == 1
    assert v_summary["completed_cases"] == 1
    assert v_summary["zero_claim_completed_cases"] == 1


# ============================================================================
# F-03: Strict 10-Dimension Comparison Compatibility & Diagnostics
# ============================================================================


def _create_standard_run(
    run_id: str,
    dataset_id: str,
    verifier_model: str = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
    model_revision: str = "6f5cf0a2b59cabb106aca4c287eed12e357e90eb",
    threshold_version: str = "v2_empirical_calibrated",
    thresholds_used: dict[str, Any] | None = None,
    strategy: str = "conflict_aware_composite",
    contract_version: str = "1.0.0",
    metric_version: str = "1.0.0",
    case_ids: list[str] | None = None,
    candidate_answer_mode: str = "runtime_override",
    supported_rate: float = 0.60,
    recall_at_k: float = 0.70,
) -> EvaluationRun:
    if thresholds_used is None:
        thresholds_used = {"entailment": 0.55, "contradiction": 0.45}
    if case_ids is None:
        case_ids = ["c1", "c2"]

    verifier_str = f"{verifier_model}@{model_revision}"
    return EvaluationRun(
        id=run_id,
        dataset_id=dataset_id,
        status="completed",
        config={
            "top_k": 3,
            "retriever": "bm25",
            "dataset_id": dataset_id,
            "case_ids": case_ids,
            "candidate_answer_mode": candidate_answer_mode,
            "metrics_version": metric_version,
            "verification": {
                "enabled": True,
                "strategy": strategy,
                "verification_strategy": strategy,
                "contract_version": contract_version,
                "metric_version": metric_version,
                "metrics_version": metric_version,
                "verifier": verifier_str,
                "verifier_model": verifier_model,
                "model_revision": model_revision,
                "threshold_version": threshold_version,
                "thresholds_used": thresholds_used,
                "candidate_answer_mode": candidate_answer_mode,
                "case_ids": case_ids,
            },
        },
        summary={
            "recall_at_k": recall_at_k,
            "retrieval": {"recall_at_k": recall_at_k},
            "verification": {
                "total_claims": 10,
                "supported": int(supported_rate * 10),
                "supported_claims": int(supported_rate * 10),
                "supported_rate": supported_rate,
                "contradicted_rate": 0.10,
                "insufficient_rate": 0.30,
                "dataset_verification_ratio": 1.0,
            },
        },
        case_results=[],
    )


def test_f03_compatible_comparison_produces_deltas_and_all_checks_true(memory_db: Session):
    """Two identical-configuration runs pass all 10 checks and compute deltas."""
    r1 = _create_standard_run("r1", "ds_std", supported_rate=0.50, recall_at_k=0.50)
    r2 = _create_standard_run("r2", "ds_std", supported_rate=0.75, recall_at_k=0.75)
    memory_db.add_all([r1, r2])
    memory_db.commit()

    comparison = compare_evaluation_runs(memory_db, ["r1", "r2"])

    diag = comparison["config_comparison"]
    assert diag is not None
    assert diag["compatible"] is True
    assert diag["reasons"] == []

    expected_checks = [
        "verifier_model",
        "model_revision",
        "threshold_version",
        "numerical_thresholds",
        "verification_strategy",
        "contract_version",
        "metric_version",
        "dataset_identity",
        "case_identity",
        "candidate_answer_mode",
    ]
    for chk in expected_checks:
        assert diag["checks"][chk] is True, f"Check '{chk}' must be True"

    # Deltas
    assert comparison["verification_relative_deltas"] is not None
    assert comparison["verification_relative_deltas"]["supported_rate"] == pytest.approx(50.0)
    assert comparison["relative_deltas"]["recall_at_k"] == pytest.approx(50.0)


def test_f03_incompatibility_dimension_1_verifier_model(memory_db: Session):
    r1 = _create_standard_run("r_vm1", "ds_std", verifier_model="ModelA")
    r2 = _create_standard_run("r_vm2", "ds_std", verifier_model="ModelB")
    memory_db.add_all([r1, r2])
    memory_db.commit()

    comparison = compare_evaluation_runs(memory_db, ["r_vm1", "r_vm2"])
    diag = comparison["config_comparison"]
    assert diag["compatible"] is False
    assert diag["checks"]["verifier_model"] is False
    assert any("verifier_model" in r for r in diag["reasons"])
    assert comparison["verification_relative_deltas"] is None
    # Retrieval delta preserved!
    assert comparison["relative_deltas"] is not None


def test_f03_incompatibility_dimension_2_model_revision(memory_db: Session):
    r1 = _create_standard_run("r_rev1", "ds_std", model_revision="rev_A")
    r2 = _create_standard_run("r_rev2", "ds_std", model_revision="rev_B")
    memory_db.add_all([r1, r2])
    memory_db.commit()

    comparison = compare_evaluation_runs(memory_db, ["r_rev1", "r_rev2"])
    diag = comparison["config_comparison"]
    assert diag["compatible"] is False
    assert diag["checks"]["model_revision"] is False
    assert any("model_revision" in r for r in diag["reasons"])
    assert comparison["verification_relative_deltas"] is None


def test_f03_incompatibility_dimension_3_threshold_version(memory_db: Session):
    r1 = _create_standard_run("r_tv1", "ds_std", threshold_version="v1")
    r2 = _create_standard_run("r_tv2", "ds_std", threshold_version="v2")
    memory_db.add_all([r1, r2])
    memory_db.commit()

    comparison = compare_evaluation_runs(memory_db, ["r_tv1", "r_tv2"])
    diag = comparison["config_comparison"]
    assert diag["compatible"] is False
    assert diag["checks"]["threshold_version"] is False
    assert comparison["verification_relative_deltas"] is None


def test_f03_incompatibility_dimension_4_numerical_thresholds(memory_db: Session):
    """Even if threshold_version string matches, differing float values suppress deltas."""
    r1 = _create_standard_run(
        "r_num1", "ds_std", threshold_version="v1", thresholds_used={"entailment": 0.50}
    )
    r2 = _create_standard_run(
        "r_num2", "ds_std", threshold_version="v1", thresholds_used={"entailment": 0.55}
    )
    memory_db.add_all([r1, r2])
    memory_db.commit()

    comparison = compare_evaluation_runs(memory_db, ["r_num1", "r_num2"])
    diag = comparison["config_comparison"]
    assert diag["compatible"] is False
    assert diag["checks"]["numerical_thresholds"] is False
    assert any("numerical_thresholds" in r for r in diag["reasons"])
    assert comparison["verification_relative_deltas"] is None


def test_f03_incompatibility_dimension_5_verification_strategy(memory_db: Session):
    r1 = _create_standard_run("r_st1", "ds_std", strategy="conflict_aware_composite")
    r2 = _create_standard_run("r_st2", "ds_std", strategy="pairwise_direct")
    memory_db.add_all([r1, r2])
    memory_db.commit()

    comparison = compare_evaluation_runs(memory_db, ["r_st1", "r_st2"])
    diag = comparison["config_comparison"]
    assert diag["compatible"] is False
    assert diag["checks"]["verification_strategy"] is False
    assert comparison["verification_relative_deltas"] is None


def test_f03_incompatibility_dimension_6_contract_version(memory_db: Session):
    r1 = _create_standard_run("r_cv1", "ds_std", contract_version="1.0.0")
    r2 = _create_standard_run("r_cv2", "ds_std", contract_version="2.0.0")
    memory_db.add_all([r1, r2])
    memory_db.commit()

    comparison = compare_evaluation_runs(memory_db, ["r_cv1", "r_cv2"])
    diag = comparison["config_comparison"]
    assert diag["compatible"] is False
    assert diag["checks"]["contract_version"] is False
    assert comparison["verification_relative_deltas"] is None


def test_f03_incompatibility_dimension_7_metric_version(memory_db: Session):
    r1 = _create_standard_run("r_mv1", "ds_std", metric_version="1.0.0")
    r2 = _create_standard_run("r_mv2", "ds_std", metric_version="1.1.0")
    memory_db.add_all([r1, r2])
    memory_db.commit()

    comparison = compare_evaluation_runs(memory_db, ["r_mv1", "r_mv2"])
    diag = comparison["config_comparison"]
    assert diag["compatible"] is False
    assert diag["checks"]["metric_version"] is False
    assert comparison["verification_relative_deltas"] is None


def test_f03_incompatibility_dimension_8_dataset_identity(memory_db: Session):
    r1 = _create_standard_run("r_ds1", "ds_alpha")
    r2 = _create_standard_run("r_ds2", "ds_beta")
    memory_db.add_all([r1, r2])
    memory_db.commit()

    comparison = compare_evaluation_runs(memory_db, ["r_ds1", "r_ds2"])
    diag = comparison["config_comparison"]
    assert diag["compatible"] is False
    assert diag["checks"]["dataset_identity"] is False
    assert comparison["verification_relative_deltas"] is None
    # Dataset mismatch also suppresses retrieval deltas
    assert comparison["relative_deltas"] is None


def test_f03_incompatibility_dimension_9_case_identity(memory_db: Session):
    """Same dataset, but different case IDs evaluated suppresses verification deltas."""
    r1 = _create_standard_run("r_case1", "ds_std", case_ids=["c1", "c2"])
    r2 = _create_standard_run("r_case2", "ds_std", case_ids=["c1", "c3"])
    memory_db.add_all([r1, r2])
    memory_db.commit()

    comparison = compare_evaluation_runs(memory_db, ["r_case1", "r_case2"])
    diag = comparison["config_comparison"]
    assert diag["compatible"] is False
    assert diag["checks"]["case_identity"] is False
    assert any("case_identity" in r for r in diag["reasons"])
    assert comparison["verification_relative_deltas"] is None
    # Retrieval delta preserved since dataset_id matched!
    assert comparison["relative_deltas"] is not None


def test_f03_incompatibility_dimension_10_candidate_answer_mode(memory_db: Session):
    r1 = _create_standard_run("r_cam1", "ds_std", candidate_answer_mode="runtime_override")
    r2 = _create_standard_run("r_cam2", "ds_std", candidate_answer_mode="case_candidate")
    memory_db.add_all([r1, r2])
    memory_db.commit()

    comparison = compare_evaluation_runs(memory_db, ["r_cam1", "r_cam2"])
    diag = comparison["config_comparison"]
    assert diag["compatible"] is False
    assert diag["checks"]["candidate_answer_mode"] is False
    assert any("candidate_answer_mode" in r for r in diag["reasons"])
    assert comparison["verification_relative_deltas"] is None


def test_f03_missing_provenance_treated_as_incompatible(memory_db: Session):
    """Missing provenance in either run is treated as unknown/incompatible."""
    r1 = _create_standard_run("r_prov1", "ds_std", thresholds_used={"entailment": 0.5})
    r2 = _create_standard_run("r_prov2", "ds_std")
    # Strip thresholds_used from r2
    r2.config["verification"]["thresholds_used"] = None
    memory_db.add_all([r1, r2])
    memory_db.commit()

    comparison = compare_evaluation_runs(memory_db, ["r_prov1", "r_prov2"])
    diag = comparison["config_comparison"]
    assert diag["compatible"] is False
    assert diag["checks"]["numerical_thresholds"] is False
    assert any("missing provenance" in r for r in diag["reasons"])


# ============================================================================
# F-04: Metric Harmonization (Dual-Key Access)
# ============================================================================


@pytest.mark.p02_integration
@pytest.mark.anyio
async def test_f04_metric_harmonization_dual_keys_case_and_run(
    memory_db: Session, sample_corpus: dict[str, Any]
):
    """Case-level and run-level summaries provide both supported and supported_claims, etc."""
    _vc = pytest.importorskip("app.services.verification_client")
    MockVerificationClient = _vc.MockVerificationClient
    dataset = Dataset(
        id="ds_harm",
        name="harmonization-dataset",
        cases=[
            {
                "case_id": "c1",
                "question": "How many PTO days?",
                "candidate_answer": "Employees receive 20 days PTO.",
                "relevant_chunk_ids": ["chunk_01"],
            }
        ],
    )
    memory_db.add(dataset)
    memory_db.commit()

    v_client = MockVerificationClient(
        custom_handler=lambda req: _create_mock_response(
            req, supported=2, contradicted=1, insufficient=0
        )
    )

    req = EvaluationRequest(
        dataset_id=dataset.id,
        top_k=2,
        retriever_type="bm25",
        enable_verification=True,
    )
    run = await run_unified_evaluation(memory_db, dataset, req, verification_client=v_client)

    # 1. Run-level summary check
    run_v = run.summary["verification"]
    assert run_v["supported"] == run_v["supported_claims"] == 2
    assert run_v["contradicted"] == run_v["contradicted_claims"] == 1
    assert run_v["insufficient"] == run_v["insufficient_claims"] == 0

    # 2. Case-level summary check
    case_v = run.case_results[0]["verification"]["summary"]
    assert case_v["supported"] == case_v["supported_claims"] == 2
    assert case_v["contradicted"] == case_v["contradicted_claims"] == 1
    assert case_v["insufficient"] == case_v["insufficient_claims"] == 0


# ============================================================================
# F-05: Persistence Round-Trip and API Responses
# ============================================================================


@pytest.mark.p02_integration
@pytest.mark.anyio
async def test_f05_persistence_and_reload_api_round_trip(
    memory_db: Session, sample_corpus: dict[str, Any]
):
    """Run persists all F-01 to F-04 fields to SQLite and reloads losslessly via API."""
    _vc = pytest.importorskip("app.services.verification_client")
    MockVerificationClient = _vc.MockVerificationClient
    dataset = Dataset(
        id="ds_api_rt",
        name="api-roundtrip-dataset",
        cases=[
            {
                "case_id": "c1",
                "question": "How many PTO days?",
                "reference_answer": "Ref: 20 days PTO.",
                "candidate_answer": "Cand: 20 days PTO.",
                "relevant_chunk_ids": ["chunk_01"],
            }
        ],
    )
    memory_db.add(dataset)
    memory_db.commit()

    v_client = MockVerificationClient(
        custom_handler=lambda req: _create_mock_response(req, supported=1)
    )

    req = EvaluationRequest(
        dataset_id=dataset.id,
        top_k=2,
        retriever_type="bm25",
        enable_verification=True,
    )
    run = await run_unified_evaluation(memory_db, dataset, req, verification_client=v_client)

    # API endpoint fetch
    from app.core.config import settings
    from app.db.database import get_db

    app.dependency_overrides[get_db] = lambda: memory_db
    client = TestClient(app, headers={"X-EvalForge-Service-Token": settings.service_token})

    try:
        resp = client.get(f"/api/v1/evaluations/{run.id}")
        assert resp.status_code == 200
        data = resp.json()

        # Check case results
        c_res = data["case_results"][0]
        assert c_res["reference_answer"] == "Ref: 20 days PTO."
        assert c_res["candidate_answer"] == "Cand: 20 days PTO."
        assert c_res["candidate_source"] == "case_candidate"

        # Check coverage fields
        v_sum = data["summary"]["verification"]
        assert v_sum["answerable_verification_coverage"] == 1.0
        assert v_sum["dataset_verification_ratio"] == 1.0
        assert v_sum["supported_claims"] == 1
        assert v_sum["supported"] == 1

        # Check compare endpoint roundtrip
        r2 = _create_standard_run(
            "run_api_comp_2",
            dataset.id,
            case_ids=["c1"],
            candidate_answer_mode="case_candidate",
        )
        memory_db.add(r2)
        memory_db.commit()

        comp_resp = client.post(
            "/api/v1/evaluations/compare",
            json={"run_ids": [run.id, r2.id]},
        )
        assert comp_resp.status_code == 200
        comp_data = comp_resp.json()
        assert "config_comparison" in comp_data
        assert "verification_compatibility" in comp_data
        assert comp_data["config_comparison"]["compatible"] is True
    finally:
        app.dependency_overrides.clear()
