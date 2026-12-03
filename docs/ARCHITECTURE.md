# P01 Architecture

## System Overview

Project 01 (`rag-evaluation-system`) is a standalone FastAPI service backed by SQLAlchemy (SQLite by default, PostgreSQL supported) that evaluates retrieval pipelines across lexical, dense semantic, and hybrid paradigms.

```mermaid
flowchart TB
    subgraph HTTP["FastAPI Layer (app/main.py, app/api/)"]
        Health["GET /health (public)"]
        Auth["verify_service_token (app/api/deps.py)"]
        DocsRoute["/api/v1/documents"]
        DsRoute["/api/v1/datasets"]
        EvalRoute["/api/v1/evaluations"]
        Auth --> DocsRoute
        Auth --> DsRoute
        Auth --> EvalRoute
    end

    subgraph Core["Core Domain & Services"]
        Ingest["app/ingestion/ (extract.py, chunking.py)"]
        EvalSvc["app/services/evaluation_service.py"]
        Ret["app/retrieval/ (bm25.py, dense.py, hybrid.py, embeddings.py)"]
        Metrics["app/evaluation/ (metrics.py, no_match.py)"]
    end

    subgraph Storage["Persistence (app/db/)"]
        Models["Document, Chunk, Dataset, EvaluationRun"]
        DB[("SQLite / PostgreSQL")]
        Models --> DB
    end

    DocsRoute --> Ingest --> Models
    DsRoute --> Models
    EvalRoute --> EvalSvc
    EvalSvc --> Ret
    EvalSvc --> Metrics
    EvalSvc --> Models
```

## Module Responsibilities

| Module | Responsibility |
|---|---|
| `app/main.py` | FastAPI app initialization, lifespan DB setup (`init_db()`), `/health` endpoint |
| `app/core/config.py` | `pydantic-settings` configuration with production token validation |
| `app/api/deps.py` | Constant-time `X-EvalForge-Service-Token` / `Authorization: Bearer` validation |
| `app/api/v1/routes/documents.py` | Streaming multipart upload, SHA-256 deduplication, text extraction, chunking |
| `app/api/v1/routes/datasets.py` | Evaluation dataset CRUD (`Dataset` JSON cases) |
| `app/api/v1/routes/evaluations.py` | Evaluation execution, run retrieval, and multi-run comparison |
| `app/db/models.py` | `Document` (1:N `Chunk` with `ON DELETE CASCADE`), `Dataset`, `EvaluationRun` |
| `app/services/evaluation_service.py` | Orchestrates retrieval, metric aggregation, run persistence, and optional lazy P02 hook |

## Database Model

- `documents`: `id`, `filename`, `content_hash` (SHA-256 deduplication), `status`, `created_at`
- `chunks`: `id` (`{doc_id}_c{index:04d}`), `document_id` (FK → `documents.id` `ON DELETE CASCADE`), `chunk_index`, `text`, `token_count`, `embedding` (optional JSON)
- `datasets`: `id`, `name`, `version`, `description`, `cases` (JSON list), `created_at`
- `evaluation_runs`: `id`, `dataset_id` (FK → `datasets.id` `ON DELETE CASCADE`), `status`, `config` (JSON), `summary` (JSON), `case_results` (JSON), `created_at`
