import pytest

from app.schemas.benchmark_v2 import (
    BenchmarkCaseV2,
    BenchmarkEvidenceChunk,
    CalibrationCaseScore,
    CalibrationDatasetBundle,
    CalibrationScoreProvenance,
    DomainEnum,
    EvidenceDependencyType,
    GoldVerdict,
    SourceProvenance,
    SplitAssignment,
)


def test_p01_benchmark_v2_schema_validation():
    candidate_answer = "The employee handbook states employees accrue 20 vacation days annually."
    start = candidate_answer.index("employees accrue 20 vacation days annually")
    end = start + len("employees accrue 20 vacation days annually")

    chunks = [
        BenchmarkEvidenceChunk(
            chunk_id="chunk_hr_001",
            document_id="doc_hr_handbook",
            title="HR Handbook",
            text="All full-time employees accrue 20 vacation days annually.",
            token_count=12,
            is_supporting=True,
            is_contradicting=False,
        )
    ]

    case = BenchmarkCaseV2(
        example_id="p01_case_001",
        document_id="doc_hr_handbook",
        domain=DomainEnum.HR_POLICY,
        claim_family_id="fam_vacation_accrual",
        query="How many vacation days do employees get?",
        candidate_answer=candidate_answer,
        reference_answer="Employees get 20 vacation days annually.",
        claim_id="claim_001",
        claim_text="employees accrue 20 vacation days annually",
        start_offset=start,
        end_offset=end,
        evidence_chunks=chunks,
        expected_verdict=GoldVerdict.SUPPORTED,
        primary_challenge_category="clearly_supported",
        additional_challenge_tags=["hr_policy", "exact_support"],
        evidence_dependency_type=EvidenceDependencyType.SINGLE_CHUNK,
        source_provenance=SourceProvenance(
            source_path="/corpus/hr_handbook.txt",
            sha256="c" * 64,
        ),
        split_assignment=SplitAssignment.CALIBRATION,
    )

    assert case.expected_verdict == GoldVerdict.SUPPORTED
    assert case.split_assignment == SplitAssignment.CALIBRATION
    assert len(case.evidence_chunks) == 1


def test_p01_benchmark_v2_invalid_contradiction_guard():
    """Verify that Project 01 schema enforces explicit contradiction chunk."""
    candidate_answer = "Employees get 5 days of vacation."
    start = 0
    end = len(candidate_answer)

    with pytest.raises(ValueError, match="Ground-truth quality policy requires explicit contradictory evidence"):
        BenchmarkCaseV2(
            example_id="err_p01_contra",
            document_id="doc_hr_handbook",
            domain=DomainEnum.HR_POLICY,
            claim_family_id="fam_vacation_accrual",
            query="How many vacation days do employees get?",
            candidate_answer=candidate_answer,
            claim_id="claim_002",
            claim_text=candidate_answer,
            start_offset=start,
            end_offset=end,
            evidence_chunks=[
                BenchmarkEvidenceChunk(
                    chunk_id="c1",
                    document_id="doc_hr",
                    text="Some unrelated text here.",
                    is_supporting=False,
                    is_contradicting=False,  # NO contradiction flagged!
                )
            ],
            expected_verdict=GoldVerdict.CONTRADICTED,
            primary_challenge_category="clearly_contradicted",
            source_provenance=SourceProvenance(source_path="/path"),
            split_assignment=SplitAssignment.LOCKED_TEST,
        )


def test_p01_calibration_bundle_schema():
    """Verify that Project 01 shares compatible CalibrationDatasetBundle schemas."""
    prov = CalibrationScoreProvenance(
        model_name="MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
        model_revision="6f5cf0a2b59cabb106aca4c287eed12e357e90eb",
        verification_strategy="conflict_aware_composite",
        dataset_fingerprint="f" * 64,
        generated_at_utc="2026-11-08T00:00:00Z",
        case_count=1,
    )
    score = CalibrationCaseScore(
        example_id="p01_case_001",
        max_e=0.95,
        max_c=0.01,
        gold_verdict=GoldVerdict.SUPPORTED,
        probabilities={"SUPPORTED": 0.95, "CONTRADICTED": 0.01, "INSUFFICIENT": 0.04},
        case_sha256="a" * 64,
    )
    case = BenchmarkCaseV2(
        example_id="p01_case_001",
        document_id="doc_hr_handbook",
        domain=DomainEnum.HR_POLICY,
        claim_family_id="fam_vacation_accrual",
        query="How many vacation days do employees get?",
        candidate_answer="Text with employees accrue 20 vacation days annually here.",
        claim_id="claim_001",
        claim_text="employees accrue 20 vacation days annually",
        start_offset=10,
        end_offset=52,
        evidence_chunks=[
            BenchmarkEvidenceChunk(
                chunk_id="c1",
                document_id="doc_hr_handbook",
                text="Employees accrue 20 vacation days annually.",
                is_supporting=True,
                is_contradicting=False,
            )
        ],
        expected_verdict=GoldVerdict.SUPPORTED,
        primary_challenge_category="clearly_supported",
        source_provenance=SourceProvenance(source_path="/corpus/hr.txt"),
        split_assignment=SplitAssignment.CALIBRATION,
    )
    bundle = CalibrationDatasetBundle(
        provenance=prov,
        cases=[case],
        scores=[score],
    )
    assert bundle.provenance.model_revision == "6f5cf0a2b59cabb106aca4c287eed12e357e90eb"
    assert bundle.scores[0].example_id == "p01_case_001"
    assert bundle.scores[0].case_sha256 == "a" * 64
