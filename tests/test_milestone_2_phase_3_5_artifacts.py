"""Tests for EvalForge Milestone 2 Phase 3.5: Artifacts & Cross-Repo Sync in Project 01.

Verifies:
1. Presence and integrity of all Phase 3.5 machine-readable artifacts in P01.
2. Cross-repository equivalence with P02.
3. Legacy dataset immutability in P01.
4. Corpus_v2 composite SHA-256 integrity.
5. BenchmarkCaseV2 schema invariants (offsets, claim text, ground-truth quality).
"""

import hashlib
import json
from pathlib import Path

import pytest

from app.schemas.benchmark_v2 import (
    BenchmarkCaseV2,
    BenchmarkEvidenceChunk,
    DomainEnum,
    EvidenceDependencyType,
    GoldVerdict,
    SourceProvenance,
    SplitAssignment,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = REPO_ROOT.parent
P02_ROOT = WORKSPACE_ROOT / "evalforge-hallucination-detector"


@pytest.mark.p02_integration
def test_p01_phase_3_5_artifacts_exist_and_match_p02():
    """Verifies that all 4 Phase 3.5 artifacts are present in P01 and match P02."""
    artifacts = [
        "benchmark/annotation/phase_3_5_submission_audit.json",
        "benchmark/annotation/phase_3_5_agreement_results.json",
        "benchmark/annotation/phase_3_5_adjudication_records.json",
        "benchmark/v2/phase_3_5_certification_manifest.json",
    ]

    for rel_path in artifacts:
        p01_file = REPO_ROOT / rel_path
        assert p01_file.exists(), f"Missing artifact in P01: {p01_file}"

    if not P02_ROOT.exists():
        pytest.skip("Sibling repository evalforge-hallucination-detector not present in standalone checkout.")

    for rel_path in artifacts:
        p01_file = REPO_ROOT / rel_path
        p02_file = P02_ROOT / rel_path
        assert p02_file.exists(), f"Missing artifact in P02: {p02_file}"

        with open(p01_file, encoding="utf-8") as f1, open(p02_file, encoding="utf-8") as f2:
            data_p01 = json.load(f1)
            data_p02 = json.load(f2)
            assert data_p01 == data_p02, f"Discrepancy in {rel_path} between P01 and P02"


def test_p01_certification_manifest_census():
    """Verifies the exact audit census numbers in P01 certification manifest."""
    manifest_path = REPO_ROOT / "benchmark" / "v2" / "phase_3_5_certification_manifest.json"
    with open(manifest_path, encoding="utf-8") as f:
        data = json.load(f)

    assert data["manifest_version"] == "2.2.0"
    assert data["phase"] == "milestone_2_phase_3_5"
    assert data["campaign_status"] == "BLOCKED_ON_HUMAN_PARTICIPATION"
    assert data["total_staged_cases"] == 168
    assert data["pilot_cases_count"] == 18
    assert data["pilot_tasks_count"] == 36
    assert data["authentic_submissions_received"] == 0
    assert data["cases_with_two_independent_reviews"] == 0
    assert data["cases_requiring_adjudication"] == 0
    assert data["cases_adjudicated"] == 0
    assert data["certified_cases_count"] == 0
    assert data["pending_cases_count"] == 168
    assert data["quarantined_rejections_count"] == 79
    assert len(data["certified_case_ids"]) == 0
    assert len(data["pending_pilot_case_ids"]) == 18
    assert len(data["quarantined_case_ids"]) == 79


def test_p01_legacy_datasets_immutable_hashes():
    """Verifies that P01 legacy benchmark dataset files remain intact and unmodified."""
    expected_hashes = {
        "benchmark/benchmark_dataset_v1.json": "0ed797266e1a4e0a83809aa78bfea8318a6f088220589dd0ead1a1bb3c46397e",
        "benchmark/benchmark_dataset_v1_1.json": "d6a9cae084da7b765f1c3333ee9e5c593260de6eda0c39e347d6e3023b7ce7ad",
    }
    for rel_path, exp_hash in expected_hashes.items():
        p = REPO_ROOT / rel_path
        assert p.exists(), f"Legacy dataset missing in P01: {p}"
        with open(p, "rb") as f:
            actual_hash = hashlib.sha256(f.read()).hexdigest()
        assert actual_hash == exp_hash, f"Hash mismatch for {rel_path} in P01"


def test_p01_corpus_v2_composite_integrity():
    """Verifies that P01 corpus_v2 matches the composite SHA-256 fingerprint."""
    corpus_dir = REPO_ROOT / "benchmark" / "corpus_v2"
    files = sorted(corpus_dir.glob("*.txt"))
    assert len(files) == 206

    hasher = hashlib.sha256()
    for f in files:
        hasher.update(f.name.encode("utf-8"))
        with open(f, "rb") as fp:
            hasher.update(fp.read())

    expected_composite = "10e65a0000731146696ed4593a698120157f6686e06ae2871f2e4055aa518409"
    assert hasher.hexdigest() == expected_composite


def test_p01_benchmark_case_v2_invariants():
    """Verifies BenchmarkCaseV2 schema offset and ground-truth quality enforcement in P01."""
    chunk = BenchmarkEvidenceChunk(
        chunk_id="chunk_test_01",
        document_id="doc_test_01",
        text="All full-time employees accrue 20 vacation days annually.",
        is_supporting=True,
    )
    prov = SourceProvenance(
        source_path="benchmark/corpus_v2/doc_test_01.txt",
        sha256="a" * 64,
    )
    cand_ans = "The employee handbook states employees accrue 20 vacation days annually."

    # A: start >= end
    with pytest.raises(ValueError, match="start_offset .* strictly less than end_offset"):
        BenchmarkCaseV2(
            example_id="case_inv_01",
            document_id="doc_test_01",
            domain=DomainEnum.HR_POLICY,
            claim_family_id="fam_01",
            query="Days?",
            candidate_answer=cand_ans,
            claim_id="c_01",
            claim_text="accrue",
            start_offset=30,
            end_offset=20,
            evidence_chunks=[chunk],
            expected_verdict=GoldVerdict.SUPPORTED,
            primary_challenge_category="CAT-01",
            evidence_dependency_type=EvidenceDependencyType.SINGLE_CHUNK,
            source_provenance=prov,
            split_assignment=SplitAssignment.DEV,
        )

    # B: end > len
    with pytest.raises(ValueError, match="end_offset .* exceeds candidate_answer length"):
        BenchmarkCaseV2(
            example_id="case_inv_02",
            document_id="doc_test_01",
            domain=DomainEnum.HR_POLICY,
            claim_family_id="fam_01",
            query="Days?",
            candidate_answer=cand_ans,
            claim_id="c_01",
            claim_text="accrue",
            start_offset=0,
            end_offset=len(cand_ans) + 10,
            evidence_chunks=[chunk],
            expected_verdict=GoldVerdict.SUPPORTED,
            primary_challenge_category="CAT-01",
            evidence_dependency_type=EvidenceDependencyType.SINGLE_CHUNK,
            source_provenance=prov,
            split_assignment=SplitAssignment.DEV,
        )
