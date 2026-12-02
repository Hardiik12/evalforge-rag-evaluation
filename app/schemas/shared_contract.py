"""Shared Evidence Contract v1.0.0.

Defines the explicit, versioned Pydantic schemas for cross-service communication
between Project 01 (rag-evaluation-system) and Project 02 (evalforge-hallucination-detector).
"""

from __future__ import annotations

import math
from datetime import datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class Verdict(StrEnum):
    """Categorical verification verdict."""

    SUPPORTED = "SUPPORTED"
    CONTRADICTED = "CONTRADICTED"
    INSUFFICIENT = "INSUFFICIENT"


class EvidenceChunkIn(BaseModel):
    """Retrieved evidence chunk passed from Project 01 to Project 02."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str = Field(description="Unique, immutable identifier of the evidence chunk.")
    document_id: str = Field(description="Parent document identifier.")
    title: str | None = Field(
        default=None,
        description="Optional title or section header of source document.",
    )
    text: str = Field(description="Verbatim text content of the retrieved chunk.")
    retrieval_score: float = Field(
        description="Retrieval score (BM25 score, cosine similarity, or RRF score)."
    )
    retrieval_rank: int = Field(gt=0, description="1-based retrieval rank position.")
    retrieval_strategy: str = Field(
        default="bm25",
        description="Retrieval method (e.g. 'bm25', 'dense', 'hybrid').",
    )
    effective_date: str | None = Field(
        default=None,
        description="Optional ISO-8601 date or datetime of chunk policy/validity.",
    )
    source_metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Arbitrary source metadata preserved without alteration.",
    )

    @field_validator("chunk_id")
    @classmethod
    def validate_chunk_id(cls, v: str) -> str:
        s = v.strip()
        if not s:
            raise ValueError("chunk_id must not be blank")
        return s

    @field_validator("document_id")
    @classmethod
    def validate_document_id(cls, v: str) -> str:
        s = v.strip()
        if not s:
            raise ValueError("document_id must not be blank")
        return s

    @field_validator("text")
    @classmethod
    def validate_text(cls, v: str) -> str:
        s = v.strip()
        if not s:
            raise ValueError("evidence text must not be blank")
        return s

    @field_validator("retrieval_score")
    @classmethod
    def validate_retrieval_score(cls, v: float) -> float:
        if not math.isfinite(v):
            raise ValueError(
                "retrieval_score must be a finite float (NaN and Inf are not permitted)"
            )
        return v

    @field_validator("retrieval_strategy")
    @classmethod
    def validate_retrieval_strategy(cls, v: str) -> str:
        s = v.strip()
        if not s:
            raise ValueError("retrieval_strategy must not be blank")
        return s

    @field_validator("effective_date")
    @classmethod
    def validate_effective_date(cls, v: str | None) -> str | None:
        if v is None:
            return None
        s = v.strip()
        if not s:
            return None
        try:
            datetime.fromisoformat(s)
        except ValueError as exc:
            raise ValueError(
                f"effective_date '{v}' is not a valid ISO-8601 date or datetime string "
                f"(expected format: 'YYYY-MM-DD' or 'YYYY-MM-DDTHH:MM:SSZ')"
            ) from exc
        return s


class SharedClaimIn(BaseModel):
    """Candidate factual claim with character span offsets into the answer text."""

    model_config = ConfigDict(extra="forbid")

    claim_id: str = Field(description="Unique claim identifier within the request.")
    text: str = Field(
        description="Verbatim extracted claim text corresponding to the answer span."
    )
    answer_start: int = Field(
        ge=0,
        description="0-based start character offset in the answer string.",
    )
    answer_end: int = Field(
        gt=0,
        description="0-based end character offset (exclusive) in the answer string.",
    )

    @field_validator("claim_id")
    @classmethod
    def validate_claim_id(cls, v: str) -> str:
        s = v.strip()
        if not s:
            raise ValueError("claim_id must not be blank")
        return s

    @field_validator("text")
    @classmethod
    def validate_text(cls, v: str) -> str:
        s = v.strip()
        if not s:
            raise ValueError("claim text must not be blank")
        return s

    @model_validator(mode="after")
    def validate_offsets(self) -> SharedClaimIn:
        if self.answer_end <= self.answer_start:
            raise ValueError(
                f"answer_end ({self.answer_end}) must be strictly greater than "
                f"answer_start ({self.answer_start})"
            )
        return self


class SharedEvidenceRequest(BaseModel):
    """Request payload from Project 01 to Project 02 for evidence-grounded verification."""

    model_config = ConfigDict(extra="forbid")

    contract_version: Literal["1.0.0"] = Field(
        default="1.0.0",
        description="Version of the Shared Evidence Contract.",
    )
    request_id: str = Field(description="Unique request / correlation identifier.")
    query: str = Field(description="The user's original query or evaluation question.")
    answer: str = Field(description="The generated answer text to segment and/or verify.")
    claims: list[SharedClaimIn] | None = Field(
        default=None,
        description="Optional pre-extracted claims. If omitted, Project 02 extracts claims.",
    )
    evidence_chunks: list[EvidenceChunkIn] = Field(
        min_length=1,
        description="Non-empty list of retrieved evidence chunks to verify against.",
    )
    verification_strategy: Literal["conflict_aware_composite"] = Field(
        default="conflict_aware_composite",
        description="Mandatory verification strategy. Defaults to 'conflict_aware_composite'.",
    )

    @field_validator("contract_version")
    @classmethod
    def validate_contract_version(cls, v: str) -> str:
        if v != "1.0.0":
            raise ValueError(f"Unsupported contract_version '{v}'. Expected '1.0.0'")
        return v

    @field_validator("request_id")
    @classmethod
    def validate_request_id(cls, v: str) -> str:
        s = v.strip()
        if not s:
            raise ValueError("request_id must not be blank")
        return s

    @field_validator("query")
    @classmethod
    def validate_query(cls, v: str) -> str:
        s = v.strip()
        if not s:
            raise ValueError("query must not be blank")
        return s

    @field_validator("answer")
    @classmethod
    def validate_answer(cls, v: str) -> str:
        s = v.strip()
        if not s:
            raise ValueError("answer must not be blank")
        return s

    @field_validator("evidence_chunks")
    @classmethod
    def validate_unique_chunks(cls, chunks: list[EvidenceChunkIn]) -> list[EvidenceChunkIn]:
        if not chunks:
            raise ValueError("evidence_chunks must not be empty")
        seen_ids: set[str] = set()
        for chunk in chunks:
            if chunk.chunk_id in seen_ids:
                raise ValueError(
                    f"Duplicate chunk_id '{chunk.chunk_id}' detected in evidence_chunks"
                )
            seen_ids.add(chunk.chunk_id)
        return chunks

    @field_validator("claims")
    @classmethod
    def validate_unique_claims(
        cls, claims: list[SharedClaimIn] | None
    ) -> list[SharedClaimIn] | None:
        if claims is None:
            return None
        if not claims:
            raise ValueError("claims list, if provided, must not be empty")
        seen_ids: set[str] = set()
        for claim in claims:
            if claim.claim_id in seen_ids:
                raise ValueError(f"Duplicate claim_id '{claim.claim_id}' detected in claims")
            seen_ids.add(claim.claim_id)
        return claims

    @model_validator(mode="after")
    def validate_claim_spans_in_answer(self) -> SharedEvidenceRequest:
        if self.claims is None:
            return self
        answer_len = len(self.answer)
        for claim in self.claims:
            if claim.answer_end > answer_len:
                raise ValueError(
                    f"Claim '{claim.claim_id}' span [{claim.answer_start}:{claim.answer_end}] "
                    f"exceeds answer length ({answer_len})"
                )
            span_text = self.answer[claim.answer_start:claim.answer_end]
            if claim.text != span_text:
                raise ValueError(
                    f"Claim '{claim.claim_id}' text '{claim.text}' does not match "
                    f"answer span [{claim.answer_start}:{claim.answer_end}] ('{span_text}')"
                )
        return self


class SharedClaimResult(BaseModel):
    """Granular verification result for a single claim with comprehensive provenance."""

    model_config = ConfigDict(extra="forbid")

    claim_id: str
    text: str
    answer_start: int
    answer_end: int
    verdict: Verdict
    explanation: str
    heuristic_score: float | None = None
    conflict_detected: bool = False
    conflict_categories: list[str] = Field(default_factory=list)
    entity_resolution: dict[str, Any] = Field(default_factory=dict)
    supporting_chunk_ids: list[str] = Field(default_factory=list)
    contradicting_chunk_ids: list[str] = Field(default_factory=list)
    forward_passes: int = 0
    evidence_scores: list[dict[str, Any]] = Field(default_factory=list)


class SharedVerificationSummary(BaseModel):
    """Aggregate statistics for a verification run."""

    model_config = ConfigDict(extra="forbid")

    total_claims: int
    supported: int
    contradicted: int
    insufficient: int
    supported_claims: int | None = None
    contradicted_claims: int | None = None
    insufficient_claims: int | None = None
    supported_rate: float | None = None
    contradicted_rate: float | None = None
    insufficient_rate: float | None = None
    conflict_count: int = 0
    entity_mismatch_count: int = 0

    @model_validator(mode="after")
    def harmonize_claim_counts(self) -> SharedVerificationSummary:
        if self.supported_claims is None:
            self.supported_claims = self.supported
        if self.contradicted_claims is None:
            self.contradicted_claims = self.contradicted
        if self.insufficient_claims is None:
            self.insufficient_claims = self.insufficient
        return self


class SharedVerificationResponse(BaseModel):
    """Standardized response payload emitted by Project 02 to Project 01."""

    model_config = ConfigDict(extra="forbid")

    contract_version: Literal["1.0.0"] = "1.0.0"
    request_id: str
    analysis_id: str
    status: Literal["completed", "failed"] = "completed"
    verifier: str
    threshold_version: str
    thresholds_used: dict[str, Any]
    score_semantics: str
    summary: SharedVerificationSummary
    claims: list[SharedClaimResult]


class SharedVerificationErrorDetail(BaseModel):
    """Structured error payload distinguishing operational failures from model abstentions."""

    model_config = ConfigDict(extra="forbid")

    error_code: str
    message: str
    details: dict[str, Any] = Field(default_factory=dict)


class SharedVerificationErrorResponse(BaseModel):
    """Standard error response format emitted on validation or service failure."""

    model_config = ConfigDict(extra="forbid")

    contract_version: Literal["1.0.0"] = "1.0.0"
    request_id: str | None = None
    status: Literal["failed"] = "failed"
    error: SharedVerificationErrorDetail
