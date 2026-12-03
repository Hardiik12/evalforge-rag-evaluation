# EvalForge Project 01 — RAG Evaluation System

**Service Identifier:** `rag-evaluation-system` (`P01`)
**Default Port:** `8000`
**Scope:** Standalone Retrieval-Augmented Generation (RAG) context retrieval and ranking evaluation engine.

---

## 1. Project Purpose & Scope

The **RAG Evaluation System** provides deterministic, reproducible evaluation of retrieval pipelines for RAG applications. It isolates retrieval quality from downstream generation by indexing source documents into overlapping text chunks, executing **BM25+**, **Dense Semantic**, or **Hybrid Reciprocal Rank Fusion (RRF)** retrieval, and computing standardized Information Retrieval (IR) metrics over structured evaluation datasets.

P01 is designed to run **100% independently** with its own FastAPI service, SQLite/PostgreSQL persistence, retrieval engines, benchmark runner, and standalone demonstration workflow.

---

## 2. Architecture Overview

```mermaid
flowchart LR
    Client["Client / Demo / CLI"] -->|"X-EvalForge-Service-Token"| API["FastAPI /api/v1"]
    API --> Ingestion["Ingestion & Chunking (extract.py, chunking.py)"]
    API --> DB["SQLAlchemy ORM (SQLite / PostgreSQL)"]
    API --> Service["Evaluation Service (evaluation_service.py)"]
    Service --> BM25["BM25PlusRetriever"]
    Service --> Dense["DenseEmbeddingRetriever"]
    Service --> Hybrid["HybridRetriever (RRF k=60)"]
    Service --> Metrics["IR Metrics & No-Match (metrics.py, no_match.py)"]
```

- **API Layer (`app/main.py`, `app/api/`):** FastAPI application with constant-time `X-EvalForge-Service-Token` / `Authorization: Bearer` authentication (`app/api/deps.py`).
- **Ingestion (`app/ingestion/`):** Text extraction for `.txt`, `.md`, `.pdf` (`extract.py`) and sliding-window character chunking (`chunking.py`, default `chunk_size=800`, `chunk_overlap=120`).
- **Retrieval (`app/retrieval/`):**
  - `BM25PlusRetriever` (`bm25.py`): Pure Python BM25+ (Lv & Zhai, 2011; $k_1=1.5, b=0.75, \delta=1.0$).
  - `DenseEmbeddingRetriever` (`dense.py`): Cosine similarity with model/dimension compatibility guards; supports `SentenceTransformersEmbeddingAdapter` (default `all-MiniLM-L6-v2`, lazy-loaded), `DeterministicEmbeddingAdapter` (384-dim feature-hashing test adapter), and `ControlledSemanticEmbeddingAdapter` (64-dim offline benchmark adapter).
  - `HybridRetriever` (`hybrid.py`): Reciprocal Rank Fusion (Cormack et al., 2009; default `rrf_k=60`, `bm25_weight=1.0`, `dense_weight=1.0`).
- **Evaluation & Persistence (`app/evaluation/`, `app/db/`):** Recall@K, Precision@K, MRR, nDCG@K, lexical context coverage, held-out no-match threshold calibration, and SQLAlchemy 2.0 models (`Document`, `Chunk`, `Dataset`, `EvaluationRun`).

Detailed docs:
- [Architecture](docs/ARCHITECTURE.md)
- [Retrieval Pipeline](docs/retrieval-pipeline.md)
- [Evaluation & Metrics](docs/evaluation-and-metrics.md)
- [Benchmark Methodology](docs/benchmark-methodology.md)
- [API Reference](docs/api-reference.md)

---

## 3. Prerequisites & Installation

- **Python:** `>=3.11` (verified on Python `3.11.15`)
- **Database:** SQLite (default: `sqlite:///./rag_eval.db`) or PostgreSQL (verified with `psycopg` 3.3.9)

```bash
cd rag-evaluation-system
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
# Optional: install sentence-transformers for live dense/hybrid embeddings
pip install -e ".[ml]"
```

---

## 4. Environment Configuration

Copy `.env.example` to `.env` or set environment variables directly (`app/core/config.py`):

| Variable | Default | Purpose |
|---|---|---|
| `APP_NAME` | `RAG Evaluation System` | FastAPI application title |
| `APP_ENV` | `development` | `production` rejects insecure default `SERVICE_TOKEN` values |
| `API_V1_PREFIX` | `/api/v1` | API router prefix |
| `DATABASE_URL` | `sqlite:///./rag_eval.db` | SQLAlchemy database URL (SQLite or PostgreSQL) |
| `UPLOAD_DIR` | `./storage/uploads` | Uploaded document storage directory |
| `MAX_UPLOAD_MB` | `20` | Maximum upload size in MiB |
| `CHUNK_SIZE` | `800` | Chunk window size in characters |
| `CHUNK_OVERLAP` | `120` | Overlap between consecutive chunks |
| `DEFAULT_TOP_K` | `5` | Default retrieval depth |
| `SERVICE_TOKEN` | `dev_secret_token_123` | Inbound auth secret (`X-EvalForge-Service-Token` or Bearer) |
| `VERIFICATION_ENABLED` | `false` | Optional downstream P02 verification toggle (disabled by default) |

---

## 5. Running the API

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

- Health check (public): `curl http://127.0.0.1:8000/health`
- Interactive OpenAPI docs: `http://127.0.0.1:8000/docs` and `http://127.0.0.1:8000/redoc`

### Example API Usage

```bash
curl -X POST http://127.0.0.1:8000/api/v1/evaluations \
  -H "Content-Type: application/json" \
  -H "X-EvalForge-Service-Token: dev_secret_token_123" \
  -d '{
    "dataset_id": "<dataset-uuid>",
    "top_k": 3,
    "retriever_type": "bm25",
    "enable_verification": false
  }'
```

Response (`HTTP 201 Created`):
```json
{
  "run_id": "<run-uuid>",
  "dataset_id": "<dataset-uuid>",
  "status": "completed",
  "config": {"top_k": 3, "retriever_type": "bm25", "...": "..."},
  "summary": {
    "recall_at_k": 1.0,
    "precision_at_k": 0.3333333333333333,
    "mrr": 1.0,
    "ndcg_at_k": 1.0,
    "reference_context_coverage": 1.0,
    "evaluated_cases": 2,
    "labelled_cases": 2
  },
  "case_results": ["..."]
}
```

---

## 6. Standalone Demonstration

Execute the self-contained demonstration (boots P01 on an isolated temporary SQLite DB, ingests `sample_data/demo_policy.txt`, runs **BM25+**, **Dense (`all-MiniLM-L6-v2`)**, and **Hybrid RRF**, verifies `GET /api/v1/evaluations/{run_id}` persistence, and shuts down cleanly):

```bash
./scripts/run_standalone_demo.sh
```

Offline fixture mode (explicitly labeled `SIMULATED`, never silently substituted for live execution):
```bash
P01_DEMO_MODE=simulated ./scripts/run_standalone_demo.sh
```

---

## 7. Benchmark Execution & Controlled Results

Run the reproducible benchmark over `benchmark/benchmark_dataset_v1_1.json` (5 policy documents, 20 chunks, 52 queries: 44 positive + 8 no-match):

```bash
python benchmarks/run_retrieval_benchmark.py \
  --db-path :memory: \
  --dataset benchmark/benchmark_dataset_v1_1.json \
  --top-k 3 \
  --embedding-type controlled
```

Controlled benchmark results (`controlled-semantic-benchmark-v1.1`, 64-dim offline adapter, Top-K = 3):

| Retriever | Recall@3 | Precision@3 | MRR | nDCG@3 |
|---|---:|---:|---:|---:|
| BM25+ | 0.8068 | 0.2879 | 0.7576 | 0.7659 |
| Dense (Controlled 64-dim) | 0.9886 | 0.3485 | 0.7841 | 0.8351 |
| Hybrid (RRF $k=60$) | 0.9773 | 0.3485 | 0.7955 | 0.8445 |

> **Important Qualification:** These are controlled benchmark results on a small 5-document / 52-query synthetic policy corpus using a 64-dimensional offline adapter (`controlled-semantic-benchmark-v1.1`), **not** proof of general real-world retriever superiority. Furthermore, `benchmark/v2/benchmark_dataset_v2.json` is **`UNCERTIFIED_PENDING_HUMAN_ANNOTATION`** (`0` authentic human submissions, `168` pending cases). See [Benchmark Methodology](docs/benchmark-methodology.md).

---

## 8. Running Tests & Quality Checks

```bash
# Run P01 standalone suite (112 tests, zero external dependencies)
pytest -m "not p02_integration and not downstream_integration" -q

# Run Ruff static checks
ruff check app/ benchmarks/ tests/ scripts/standalone_demo.py
```

---

## 9. Docker Usage

`Dockerfile`, `Dockerfile.benchmark`, and `docker-compose.yml` are provided for containerized API and Linux benchmark execution (`scripts/run_linux_benchmark.sh`). Note that Docker runtime execution was **not** validated on the current verification host because the local Docker daemon was unavailable.

---

## 10. Known Limitations

- **Small-Corpus & Synthetic Benchmark Scope:** Benchmark v1.1 contains 5 documents (20 chunks) and 52 queries; Benchmark v2 remains uncertified (`UNCERTIFIED_PENDING_HUMAN_ANNOTATION`).
- **Model Weights for Dense/Hybrid:** Live dense/hybrid retrieval requires downloading/caching `sentence-transformers` weights (`all-MiniLM-L6-v2`, ~90 MB); BM25+ requires no model downloads.
- **No Built-in Vector Index:** Dense vectors are stored per chunk and scored via in-memory cosine similarity; large-scale vector indexing (`pgvector` / ANN) is future work.
- **Optional Downstream Verification:** Integration with Project 02 (`VERIFICATION_ENABLED=true`) is deferred to a separate integration checkpoint (`app/services/verification_client.py` is not part of standalone P01).
