from pydantic import BaseModel, Field


class EvaluationCase(BaseModel):
    case_id: str
    question: str = Field(min_length=1)
    reference_context: str | None = None
    relevant_document_ids: list[str] = []
    relevant_chunk_ids: list[str] = []

    # Explicit Additive Fields (Phase 4.1)
    reference_answer: str | None = Field(
        default=None,
        description="Gold-standard ground-truth answer for QA accuracy / semantic similarity evaluation.",
    )
    candidate_answer: str | None = Field(
        default=None,
        description="Candidate answer under test for downstream hallucination verification.",
    )
    answer: str | None = Field(
        default=None,
        description="Deprecated legacy answer field. Maintained for backward compatibility.",
    )


class DatasetCreate(BaseModel):
    name: str = Field(min_length=1, max_length=255)
    version: str = Field(default="1.0.0", max_length=50)
    description: str = ""
    cases: list[EvaluationCase] = Field(min_length=1)


class DatasetOut(BaseModel):
    id: str
    name: str
    version: str = "1.0.0"
    case_count: int
