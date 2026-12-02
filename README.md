# EvalForge Project 01 — RAG Evaluation System

**Service Identifier:** `PROJECT_01_RAG`  
**Canonical Network Port:** `8000`  
**Quality Dimension:** Retrieval Quality (`retrieval_quality`)  
**Ecosystem Role:** Specialist Context Retrieval & Ranking Evaluation Engine  

---

## 1. Project Purpose
The RAG Evaluation System provides deterministic, mathematically rigorous evaluation of retrieval pipelines in Retrieval-Augmented Generation (RAG) architectures. It evaluates how effectively retrieval engines locate relevant context chunks from document corpora to support downstream LLM generation.

## 2. Problem Statement
Evaluating RAG systems requires distinguishing retrieval failures from generation failures. If an LLM hallucinates because the retriever failed to return ground-truth context, penalizing the generator misdiagnoses the root cause. This service isolates the information retrieval stage, computing standardized Information Retrieval (IR) ranking metrics over frozen query-document evaluation datasets.

## 3. Key Features
- **Deterministic Lexical Retrieval:** Native BM25 term frequency-inverse document frequency scoring over tokenized corpora.
- **Standardized IR Metrics:** Precise computation of NDCG@k (Normalized Discounted Cumulative Gain), MRR (Mean Reciprocal Rank), Precision@k, and Recall@k.
- **Configurable Chunking:** Sliding-window chunking with configurable chunk sizes (default: 800 characters) and chunk overlap (default: 120 characters).
- **Evidence Provenance Tracking:** Extracts and indexes cryptographic SHA-256 digests and chunk identifiers for downstream consumption.
- **Downstream Claim Verification Integration:** Directly integrates with Project 02 (Hallucination Detector) via `verification_client` to verify retrieved chunk relevance.
- **Zero-Trust HTTP Authentication:** Constant-time service token verification via `X-EvalForge-Service-Token` or `Authorization: Bearer <token>`.

## 4. Architecture
```
                  ┌─────────────────────────────────────────┐
                  │          FastAPI HTTP Interface         │
                  │   (Port 8000 / deps: verify_service_token)│
                  └────────────────────┬────────────────────┘
                                       │
                  ┌────────────────────┴────────────────────┐
                  │             RAG Engine                  │
                  │  ┌───────────────┐   ┌────────────────┐ │
                  │  │ BM25 Retriever│   │ IR Evaluator   │ │
                  │  │ (Rank/Scores) │   │ (NDCG@k, MRR)  │ │
                  │  └───────────────┘   └────────────────┘ │
                  └────────────────────┬────────────────────┘
                                       │
                        ┌──────────────┴──────────────┐
                        │    SQLite (rag_eval.db)     │
                        │ Documents, Chunks, Datasets │
                        └─────────────────────────────┘
```

## 5. Technology Stack
- **Framework:** FastAPI / Uvicorn (ASGI)
- **Language:** Python 3.11+
- **Data Layer:** SQLAlchemy ORM / SQLite
- **Validation:** Pydantic v2 & Pydantic-Settings
- **Testing:** Pytest / AnyIO / TestClient

## 6. Repository Structure
```
rag-evaluation-system/
├── app/
│   ├── api/
│   │   ├── deps.py              # Service token authentication dependency
│   │   └── v1/                  # API routers (documents, datasets, evaluations)
│   ├── core/
│   │   └── config.py            # Settings with boot-time production validators
│   ├── evaluation/              # NDCG@k, MRR, Precision/Recall computation
│   ├── models/                  # SQLAlchemy ORM models (Document, Chunk, Dataset)
│   ├── retrieval/               # BM25 lexical retriever implementation
│   └── services/                # Evidence mapper and P02 verification client
├── tests/                       # 142 unit & integration tests (100% pass)
├── Dockerfile                   # Production container definition
├── pyproject.toml               # Poetry/pip build specification
└── README.md                    # Service documentation
```

## 7. Prerequisites
- Python 3.11 or 3.12
- SQLite 3.35+
- (Optional) Docker 24.0+

## 8. Installation Instructions
```bash
cd rag-evaluation-system
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

## 9. Environment Configuration
Configure via `.env` file or environment variables:
| Variable | Default | Purpose |
|---|---|---|
| `APP_ENV` | `development` | Setting to `production` enforces fail-closed token validation |
| `DATABASE_URL` | `sqlite:///./rag_eval.db` | Database connection string |
| `SERVICE_TOKEN` | `dev_secret_token_123` | Inbound service authentication secret |
| `VERIFICATION_SERVICE_URL` | `http://localhost:8001` | Downstream P02 service URL |
| `VERIFICATION_SERVICE_TOKEN`| `None` (falls back to `SERVICE_TOKEN`) | Outbound token when calling P02 |

## 10. Local Startup Instructions
```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```
Public health probe: `curl http://localhost:8000/health`

## 11. API Documentation Links
- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`

## 12. Test Commands
```bash
# Run complete test suite (142 tests)
pytest tests/ -v

# Run authentication and credential isolation tests specifically
pytest tests/test_service_auth.py -v
```

## 13. Example Request and Response
### Request (`POST /api/v1/evaluations/`)
```bash
curl -X POST http://localhost:8000/api/v1/evaluations/ \
  -H "Content-Type: application/json" \
  -H "X-EvalForge-Service-Token: dev_secret_token_123" \
  -d '{
    "dataset_id": "ds_policy_v1",
    "top_k": 5,
    "retriever_type": "bm25"
  }'
```
### Response (HTTP 200 OK)
```json
{
  "evaluation_id": "eval_rag_7f8a9b",
  "dataset_id": "ds_policy_v1",
  "mean_reciprocal_rank": 1.0,
  "ndcg_at_k": 1.0,
  "precision_at_k": 0.2,
  "recall_at_k": 1.0,
  "total_queries_evaluated": 6,
  "retrieved_evidence_chunks": 30
}
```

## 14. Known Limitations
- Current native retriever uses BM25 lexical term frequency; dense vector embeddings (e.g. pgvector, Chroma) require external indexing plugins.
- Test fixture datasets are designed for rank-fidelity validation and should not be construed as universal open-domain benchmarks.

## 15. Relationship to the Broader EvalForge Ecosystem
In the unified evaluation model, P01 outputs map directly to `retrieval_quality` on a normalized `0.0 - 1.0` scale. When executing `TOPOLOGY_FULL`, the Orchestrator extracts P01's retrieved evidence chunks and feeds them into Project 02 for factual groundedness verification.
