from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field, model_validator


class GoldVerdict(StrEnum):
    SUPPORTED = "SUPPORTED"
    CONTRADICTED = "CONTRADICTED"
    INSUFFICIENT = "INSUFFICIENT"


class SplitAssignment(StrEnum):
    TRAIN = "train"
    DEV = "dev"
    CALIBRATION = "calibration"
    LOCKED_TEST = "locked_test"


class DomainEnum(StrEnum):
    FINANCE_EXPENSE = "finance_expense"
    HEALTHCARE_INFO = "healthcare_info"
    HR_POLICY = "hr_policy"
    INFOSEC_CLOUD = "infosec_cloud"
    PRODUCT_SPECS = "product_specs"
    TECHNICAL_DOCS = "technical_docs"


class EvidenceDependencyType(StrEnum):
    SINGLE_CHUNK = "single_chunk"
    MULTI_CHUNK_COMPLEMENTARY = "multi_chunk_complementary"
    CONFLICTING_PRECEDENCE = "conflicting_precedence"
    UNRELATED_DISTRACTOR = "unrelated_distractor"
    NONE = "none"


class BenchmarkEvidenceChunk(BaseModel):
    chunk_id: str = Field(..., description="Unique chunk identifier, e.g. doc_1_c0001")
    document_id: str = Field(..., description="Parent document identifier")
    title: str | None = Field(default=None, description="Document or section title")
    text: str = Field(..., min_length=5, description="Chunk text content")
    token_count: int = Field(default=0, ge=0, description="Approximate token count")
    effective_date: str | None = Field(default=None, description="ISO-8601 date (YYYY-MM-DD)")
    jurisdiction: str | None = Field(default=None, description="Legal/operational jurisdiction")
    version: str | None = Field(default=None, description="Document version")
    is_supporting: bool = Field(default=False, description="Flag indicating positive entailment")
    is_contradicting: bool = Field(default=False, description="Flag indicating explicit contradiction")
    source_metadata: dict[str, Any] = Field(default_factory=dict)


class AnnotatorRecord(BaseModel):
    annotator_id: str = Field(..., min_length=1)
    verdict: GoldVerdict
    timestamp: str = Field(
        default_factory=lambda: datetime.now(UTC).isoformat()
    )
    rationale: str = Field(default="", description="Annotation justification")
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class AdjudicationMetadata(BaseModel):
    is_adjudicated: bool = Field(default=False)
    adjudicator_id: str | None = None
    consensus_rationale: str | None = None
    resolution_method: str | None = Field(
        default=None,
        description="e.g. unanimous, majority_rule, expert_adjudication, consensus_panel",
    )


class SourceProvenance(BaseModel):
    source_path: str = Field(..., description="File path or URL of originating document")
    document_version: str = "1.0"
    publication_date: str | None = None
    sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    license: str | None = None


class BenchmarkCaseV2(BaseModel):
    """Canonical versioned schema for Benchmark v2 evaluation cases in Project 01."""

    example_id: str = Field(..., min_length=1, description="Unique case identifier")
    document_id: str = Field(..., min_length=1, description="Primary source document identifier")
    domain: DomainEnum = Field(..., description="Business domain category")
    claim_family_id: str = Field(..., min_length=1, description="Claim family clustering key")

    # Query and Answer
    query: str = Field(..., min_length=3, description="User prompt or evaluation question")
    candidate_answer: str = Field(..., min_length=1, description="Generated answer under test")
    reference_answer: str | None = Field(
        default=None,
        description="Optional gold reference answer for RAG evaluation",
    )

    # Claim Details and Offsets
    claim_id: str = Field(..., min_length=1, description="Unique claim identifier")
    claim_text: str = Field(..., min_length=3, description="Exact claim text extracted from answer")
    start_offset: int = Field(..., ge=0, description="0-based start character offset in candidate_answer")
    end_offset: int = Field(..., ge=0, description="0-based end character offset in candidate_answer")

    # Evidence Chunks
    evidence_chunks: list[BenchmarkEvidenceChunk] = Field(
        default_factory=list,
        description="Retrieved or candidate evidence chunks",
    )

    # Ground Truth and Categorization
    expected_verdict: GoldVerdict = Field(..., description="Gold label: SUPPORTED, CONTRADICTED, INSUFFICIENT")
    primary_challenge_category: str = Field(
        ...,
        min_length=1,
        description=(
            "Primary challenge category (e.g. clearly_supported, entity_mismatch, "
            "temporal_conflict)"
        ),
    )
    additional_challenge_tags: list[str] = Field(
        default_factory=list,
        description="Secondary tags (e.g. ['paraphrased_semantic', 'multi_document'])",
    )
    evidence_dependency_type: EvidenceDependencyType = Field(
        default=EvidenceDependencyType.SINGLE_CHUNK,
        description="Structural dependency across evidence chunks",
    )

    # Metadata and Provenance
    source_provenance: SourceProvenance
    effective_date: str | None = Field(default=None, description="ISO-8601 date (YYYY-MM-DD)")
    annotator_records: list[AnnotatorRecord] = Field(
        default_factory=list,
        description="Independent annotator judgments",
    )
    adjudication_metadata: AdjudicationMetadata = Field(
        default_factory=AdjudicationMetadata,
        description="Adjudication details if annotators disagreed",
    )
    split_assignment: SplitAssignment = Field(
        ...,
        description="Partition: train, dev, calibration, or locked_test",
    )

    @model_validator(mode="after")
    def validate_case_integrity(self) -> "BenchmarkCaseV2":
        if self.start_offset >= self.end_offset:
            raise ValueError(
                f"start_offset ({self.start_offset}) must be strictly less than "
                f"end_offset ({self.end_offset})"
            )
        if self.end_offset > len(self.candidate_answer):
            raise ValueError(
                f"end_offset ({self.end_offset}) exceeds candidate_answer length "
                f"({len(self.candidate_answer)})"
            )

        sliced = self.candidate_answer[self.start_offset : self.end_offset].strip()
        expected = self.claim_text.strip()
        if sliced != expected and " ".join(sliced.split()) != " ".join(expected.split()):
            raise ValueError(
                f"claim_text '{expected}' does not match slice '{sliced}' at "
                f"[{self.start_offset}:{self.end_offset}]"
            )

        supporting_chunks = [c for c in self.evidence_chunks if c.is_supporting]
        contradicting_chunks = [c for c in self.evidence_chunks if c.is_contradicting]

        if self.expected_verdict == GoldVerdict.CONTRADICTED and not contradicting_chunks:
            raise ValueError(
                f"Case '{self.example_id}' is marked CONTRADICTED but has zero "
                f"evidence chunks flagged with is_contradicting=True. "
                f"Ground-truth quality policy requires explicit contradictory evidence; "
                f"mere absence of support must be labeled INSUFFICIENT."
            )

        if self.expected_verdict == GoldVerdict.SUPPORTED and not supporting_chunks:
            raise ValueError(
                f"Case '{self.example_id}' is marked SUPPORTED but has zero "
                f"evidence chunks flagged with is_supporting=True."
            )

        return self


class CalibrationScoreProvenance(BaseModel):
    dataset_fingerprint: str = Field(
        ...,
        min_length=1,
        description="SHA-256 digest of calibration split cases",
    )
    model_name: str = Field(
        default="MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
        description="Pinned cross-encoder model name",
    )
    model_revision: str = Field(
        default="6f5cf0a2b59cabb106aca4c287eed12e357e90eb",
        description="Immutable 40-char git commit SHA of model weights",
    )
    verifier_strategy: str = Field(
        default="conflict_aware_composite",
        description="Verification strategy employed to produce candidate scores",
    )
    score_generation_config: dict[str, Any] = Field(
        default_factory=dict,
        description="Runtime hyperparameters (e.g. max_length, precision, device)",
    )


class CalibrationCaseScore(BaseModel):
    example_id: str = Field(
        ...,
        min_length=1,
        description="Originating BenchmarkCaseV2 example_id",
    )
    max_e: float = Field(..., ge=0.0, le=1.0, description="Maximum entailment score across chunks")
    max_c: float = Field(
        ..., ge=0.0, le=1.0, description="Maximum contradiction score across chunks"
    )
    probabilities: dict[str, float] | None = Field(
        default=None,
        description="Categorical probability distribution {SUPPORTED, CONTRADICTED, INSUFFICIENT}",
    )
    logits: list[float] | None = Field(
        default=None,
        description="Raw cross-encoder logits [entailment, contradiction, neutral]",
    )
    case_sha256: str | None = Field(
        default=None,
        description="Cryptographic SHA-256 of the BenchmarkCaseV2 record to prevent substitution",
    )


class CalibrationDatasetBundle(BaseModel):
    provenance: CalibrationScoreProvenance
    cases: list[BenchmarkCaseV2] = Field(..., min_length=1)
    scores: list[CalibrationCaseScore] = Field(..., min_length=1)
