from typing import Any, Literal

from pydantic import BaseModel, Field

from app.schemas.shared_contract import SharedClaimIn


class HybridConfig(BaseModel):
    bm25_weight: float = Field(
        default=1.0,
        ge=0.0,
        description="Weight multiplier for BM25 reciprocal rank scores",
    )
    dense_weight: float = Field(
        default=1.0,
        ge=0.0,
        description="Weight multiplier for dense reciprocal rank scores",
    )
    rrf_k: int = Field(
        default=60,
        ge=1,
        description="Smoothing constant k in Reciprocal Rank Fusion (standard default: 60)",
    )


class EvaluationRequest(BaseModel):
    dataset_id: str
    top_k: int = Field(default=5, ge=1, le=50)
    retriever_type: Literal["bm25", "dense", "hybrid"] = "bm25"
    embedding_model: str = Field(
        default="all-MiniLM-L6-v2",
        description="Embedding model identifier for dense or hybrid retrieval",
    )
    hybrid_config: HybridConfig = Field(default_factory=HybridConfig)
    enable_verification: bool | None = Field(
        default=None,
        description="Enable downstream NLI hallucination verification via Project 02. "
        "Defaults to settings.verification_enabled if omitted.",
    )
    candidate_answers: dict[str, str] | None = Field(
        default=None,
        description="Optional runtime candidate answer overrides mapped by case_id.",
    )
    candidate_claims: dict[str, list[SharedClaimIn]] | None = Field(
        default=None,
        description="Optional pre-extracted claims mapped by case_id.",
    )
    candidate_answer_mode: str | None = Field(
        default=None,
        description="Optional label or model identifier for the candidate answer source.",
    )


class EvaluationRunOut(BaseModel):
    run_id: str
    dataset_id: str
    status: str
    config: dict[str, Any]
    summary: dict[str, Any]
    case_results: list[dict[str, Any]]


class EvaluationComparisonRequest(BaseModel):
    run_ids: list[str] = Field(
        min_length=2,
        description="List of at least two evaluation run IDs to compare side-by-side",
    )


class EvaluationComparisonOut(BaseModel):
    runs: list[dict[str, Any]]
    metrics_comparison: dict[str, dict[str, float | None]]
    relative_deltas: dict[str, float | None] | None = None
    verification_comparison: dict[str, dict[str, float | None]] | None = None
    verification_relative_deltas: dict[str, float | None] | None = None
    config_comparison: dict[str, Any] | None = None
    verification_compatibility: dict[str, Any] | None = None
    dataset_ids: list[str]
    all_same_dataset: bool
    all_same_top_k: bool = True
    warnings: list[str] = Field(default_factory=list)
