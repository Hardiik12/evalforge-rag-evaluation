"""Tests for Shared Evidence Contract v1.0.0 (Project 01).

Validates all 14 contract requirements from Project 01 perspective:
1. Valid shared request.
2. Empty evidence text rejection.
3. Missing identifiers rejection.
4. Invalid retrieval rank rejection.
5. Non-finite retrieval score rejection.
6. Invalid answer offsets rejection.
7. Claim text/span mismatch rejection.
8. Duplicate claim IDs rejection.
9. Duplicate chunk IDs rejection.
10. Missing optional effective date and ISO-8601 validation.
11. Contract version validation.
12. Serialization and deserialization round trip.
13. Project 01 retrieval-only compatibility with optional answer.
14. Seamless mapping of retrieved chunks to EvidenceChunkIn.
"""

from typing import Any

import pytest
from pydantic import ValidationError

from app.schemas.datasets import DatasetCreate, EvaluationCase
from app.schemas.shared_contract import (
    EvidenceChunkIn,
    SharedClaimIn,
    SharedClaimResult,
    SharedEvidenceRequest,
    SharedVerificationErrorDetail,
    SharedVerificationErrorResponse,
    SharedVerificationResponse,
    SharedVerificationSummary,
    Verdict,
)


def _make_valid_chunk(
    chunk_id: str = "doc_hr_c0000",
    document_id: str = "doc_hr",
    text: str = "Full-time employees receive 20 days paid time off annually.",
    retrieval_score: float = 0.88,
    retrieval_rank: int = 1,
    effective_date: str | None = "2026-01-01",
    source_metadata: dict[str, Any] | None = None,
) -> EvidenceChunkIn:
    return EvidenceChunkIn(
        chunk_id=chunk_id,
        document_id=document_id,
        title="Leave Policy",
        text=text,
        retrieval_score=retrieval_score,
        retrieval_rank=retrieval_rank,
        retrieval_strategy="hybrid",
        effective_date=effective_date,
        source_metadata=source_metadata or {"version": "2.0"},
    )


def _make_valid_request(
    query: str = "How many days of PTO do employees receive?",
    answer: str = "Full-time employees receive 20 days PTO.",
    claims: list[SharedClaimIn] | None = None,
    evidence_chunks: list[EvidenceChunkIn] | None = None,
) -> SharedEvidenceRequest:
    chunks = evidence_chunks or [_make_valid_chunk()]
    return SharedEvidenceRequest(
        contract_version="1.0.0",
        request_id="req-12345",
        query=query,
        answer=answer,
        claims=claims,
        evidence_chunks=chunks,
        verification_strategy="conflict_aware_composite",
    )


def test_1_valid_shared_request() -> None:
    answer = "Employees receive 20 days PTO. The policy is effective immediately."
    claim1 = SharedClaimIn(
        claim_id="c1",
        text="Employees receive 20 days PTO.",
        answer_start=0,
        answer_end=30,
    )
    claim2 = SharedClaimIn(
        claim_id="c2",
        text="The policy is effective immediately.",
        answer_start=31,
        answer_end=67,
    )
    req = SharedEvidenceRequest(
        contract_version="1.0.0",
        request_id="req-test-01",
        query="What is the leave policy?",
        answer=answer,
        claims=[claim1, claim2],
        evidence_chunks=[_make_valid_chunk()],
        verification_strategy="conflict_aware_composite",
    )
    assert req.contract_version == "1.0.0"
    assert req.request_id == "req-test-01"
    assert len(req.claims) == 2
    assert req.claims[0].claim_id == "c1"
    assert req.claims[1].claim_id == "c2"


def test_2_empty_evidence_text() -> None:
    with pytest.raises(ValidationError) as exc:
        EvidenceChunkIn(
            chunk_id="c1",
            document_id="d1",
            text="   ",
            retrieval_score=0.5,
            retrieval_rank=1,
        )
    assert "evidence text must not be blank" in str(exc.value)


def test_3_missing_identifiers() -> None:
    with pytest.raises(ValidationError) as exc:
        EvidenceChunkIn(
            chunk_id="  ",
            document_id="doc1",
            text="Valid text.",
            retrieval_score=0.5,
            retrieval_rank=1,
        )
    assert "chunk_id must not be blank" in str(exc.value)

    with pytest.raises(ValidationError) as exc2:
        EvidenceChunkIn(
            chunk_id="c1",
            document_id="  ",
            text="Valid text.",
            retrieval_score=0.5,
            retrieval_rank=1,
        )
    assert "document_id must not be blank" in str(exc2.value)


def test_4_invalid_retrieval_rank() -> None:
    with pytest.raises(ValidationError) as exc:
        EvidenceChunkIn(
            chunk_id="c1",
            document_id="d1",
            text="Valid text.",
            retrieval_score=0.5,
            retrieval_rank=0,
        )
    assert "greater than 0" in str(exc.value).lower()

    with pytest.raises(ValidationError):
        EvidenceChunkIn(
            chunk_id="c1",
            document_id="d1",
            text="Valid text.",
            retrieval_score=0.5,
            retrieval_rank=-2,
        )


def test_5_non_finite_retrieval_score() -> None:
    with pytest.raises(ValidationError) as exc:
        EvidenceChunkIn(
            chunk_id="c1",
            document_id="d1",
            text="Valid text.",
            retrieval_score=float("nan"),
            retrieval_rank=1,
        )
    assert "finite float" in str(exc.value)

    with pytest.raises(ValidationError):
        EvidenceChunkIn(
            chunk_id="c1",
            document_id="d1",
            text="Valid text.",
            retrieval_score=float("inf"),
            retrieval_rank=1,
        )

    with pytest.raises(ValidationError):
        EvidenceChunkIn(
            chunk_id="c1",
            document_id="d1",
            text="Valid text.",
            retrieval_score=float("-inf"),
            retrieval_rank=1,
        )


def test_6_invalid_answer_offsets() -> None:
    with pytest.raises(ValidationError) as exc:
        SharedClaimIn(
            claim_id="c1",
            text="Text",
            answer_start=10,
            answer_end=10,
        )
    assert "answer_end (10) must be strictly greater than answer_start (10)" in str(exc.value)

    claim = SharedClaimIn(
        claim_id="c1",
        text="Text",
        answer_start=0,
        answer_end=50,
    )
    with pytest.raises(ValidationError) as exc2:
        _make_valid_request(answer="Short.", claims=[claim])
    assert "exceeds answer length" in str(exc2.value)


def test_7_claim_text_span_mismatch() -> None:
    answer = "Employees receive 20 days PTO annually."
    claim = SharedClaimIn(
        claim_id="c1",
        text="Employees get 20 days",
        answer_start=0,
        answer_end=17,
    )
    with pytest.raises(ValidationError) as exc:
        _make_valid_request(answer=answer, claims=[claim])
    assert "does not match answer span" in str(exc.value)


def test_8_duplicate_claim_ids() -> None:
    answer = "Employees receive 20 days PTO. Employees receive 20 days PTO."
    claim1 = SharedClaimIn(
        claim_id="duplicate_id",
        text="Employees receive 20 days PTO.",
        answer_start=0,
        answer_end=30,
    )
    claim2 = SharedClaimIn(
        claim_id="duplicate_id",
        text="Employees receive 20 days PTO.",
        answer_start=31,
        answer_end=61,
    )
    with pytest.raises(ValidationError) as exc:
        _make_valid_request(answer=answer, claims=[claim1, claim2])
    assert "Duplicate claim_id 'duplicate_id'" in str(exc.value)


def test_9_duplicate_chunk_ids() -> None:
    chunk1 = _make_valid_chunk(chunk_id="same_chunk")
    chunk2 = _make_valid_chunk(chunk_id="same_chunk")
    with pytest.raises(ValidationError) as exc:
        _make_valid_request(evidence_chunks=[chunk1, chunk2])
    assert "Duplicate chunk_id 'same_chunk'" in str(exc.value)


def test_10_missing_optional_effective_date() -> None:
    chunk_no_date = _make_valid_chunk(effective_date=None)
    assert chunk_no_date.effective_date is None

    chunk_valid_date = _make_valid_chunk(effective_date="2026-11-06")
    assert chunk_valid_date.effective_date == "2026-11-06"

    chunk_valid_dt = _make_valid_chunk(effective_date="2026-11-06T12:00:00Z")
    assert chunk_valid_dt.effective_date == "2026-11-06T12:00:00Z"

    with pytest.raises(ValidationError) as exc:
        _make_valid_chunk(effective_date="invalid-date-string")
    assert "is not a valid ISO-8601 date" in str(exc.value)


def test_11_contract_version_validation() -> None:
    with pytest.raises(ValidationError) as exc:
        SharedEvidenceRequest(
            contract_version="2.0.0",  # type: ignore[arg-type]
            request_id="req-1",
            query="Query",
            answer="Answer",
            evidence_chunks=[_make_valid_chunk()],
            verification_strategy="conflict_aware_composite",
        )
    assert "contract_version" in str(exc.value)


def test_12_serialization_deserialization_round_trip() -> None:
    answer = "Employees receive 20 days PTO."
    claim = SharedClaimIn(
        claim_id="c1",
        text="Employees receive 20 days PTO.",
        answer_start=0,
        answer_end=30,
    )
    req = _make_valid_request(answer=answer, claims=[claim])
    req_json = req.model_dump_json()
    req_restored = SharedEvidenceRequest.model_validate_json(req_json)
    assert req == req_restored

    summary = SharedVerificationSummary(
        total_claims=1,
        supported=1,
        contradicted=0,
        insufficient=0,
        supported_rate=1.0,
        contradicted_rate=0.0,
        insufficient_rate=0.0,
        conflict_count=0,
        entity_mismatch_count=0,
    )
    claim_res = SharedClaimResult(
        claim_id="c1",
        text="Employees receive 20 days PTO.",
        answer_start=0,
        answer_end=30,
        verdict=Verdict.SUPPORTED,
        explanation="Claim is supported by leave policy.",
        heuristic_score=0.95,
        conflict_detected=False,
        conflict_categories=[],
        entity_resolution={"status": "exact_match"},
        supporting_chunk_ids=["doc_hr_c0000"],
        contradicting_chunk_ids=[],
        forward_passes=1,
        evidence_scores=[{"chunk_id": "doc_hr_c0000", "entailment": 0.95}],
    )
    resp = SharedVerificationResponse(
        contract_version="1.0.0",
        request_id="req-12345",
        analysis_id="eval-99999",
        status="completed",
        verifier="MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli@6f5cf0a2b59cabb106aca4c287eed12e357e90eb",
        threshold_version="v2_empirical_calibrated",
        thresholds_used={"entailment_threshold": 0.80, "contradiction_threshold": 0.70},
        score_semantics="heuristic_decision_score_uncalibrated: Not a probability.",
        summary=summary,
        claims=[claim_res],
    )
    resp_json = resp.model_dump_json()
    resp_restored = SharedVerificationResponse.model_validate_json(resp_json)
    assert resp == resp_restored

    err_resp = SharedVerificationErrorResponse(
        contract_version="1.0.0",
        request_id="req-12345",
        status="failed",
        error=SharedVerificationErrorDetail(
            error_code="VERIFICATION_SERVICE_UNAVAILABLE",
            message="DeBERTa NLI backend is currently unready.",
            details={"retry_after_seconds": 5},
        ),
    )
    err_json = err_resp.model_dump_json()
    err_restored = SharedVerificationErrorResponse.model_validate_json(err_json)
    assert err_resp == err_restored


def test_13_project01_evaluation_case_optional_answer() -> None:
    # 1. Backward compatibility: case without answer
    case_no_ans = EvaluationCase(
        case_id="case-001",
        question="What is the stipend?",
        reference_context="Stipend is $750/week.",
        relevant_document_ids=["doc_eng"],
        relevant_chunk_ids=["doc_eng_c0000"],
    )
    assert case_no_ans.answer is None

    # 2. Case with answer populated
    case_with_ans = EvaluationCase(
        case_id="case-002",
        question="What is the stipend?",
        reference_context="Stipend is $750/week.",
        relevant_document_ids=["doc_eng"],
        relevant_chunk_ids=["doc_eng_c0000"],
        answer="Primary on-call engineers receive $750 per week.",
    )
    assert case_with_ans.answer == "Primary on-call engineers receive $750 per week."

    # 3. DatasetCreate accepts cases with answer
    dataset = DatasetCreate(
        name="test-dataset-with-answers",
        version="1.0.0",
        description="Dataset testing optional answer field",
        cases=[case_no_ans, case_with_ans],
    )
    assert len(dataset.cases) == 2
    assert dataset.cases[0].answer is None
    assert dataset.cases[1].answer is not None


def test_14_retrieved_chunk_to_evidence_chunk_in_mapping() -> None:
    # Simulates mapping from Project 01 evaluation_service.py retrieved chunk dict
    retrieved_chunk = {
        "id": "doc_engineering_c0001",
        "document_id": "doc_engineering",
        "score": 0.8542,
        "text": "Engineers on primary rotation receive $750 weekly stipend.",
        "fusion_meta": {"bm25_rank": 1, "dense_rank": 2},
    }

    evidence_chunk = EvidenceChunkIn(
        chunk_id=retrieved_chunk["id"],
        document_id=retrieved_chunk["document_id"],
        title="Engineering Operations Manual",
        text=retrieved_chunk["text"],
        retrieval_score=retrieved_chunk["score"],
        retrieval_rank=1,
        retrieval_strategy="hybrid",
        effective_date="2026-01-01",
        source_metadata=retrieved_chunk.get("fusion_meta", {}),
    )

    assert evidence_chunk.chunk_id == "doc_engineering_c0001"
    assert evidence_chunk.document_id == "doc_engineering"
    assert evidence_chunk.retrieval_score == 0.8542
    assert evidence_chunk.retrieval_rank == 1
    assert evidence_chunk.source_metadata["bm25_rank"] == 1
