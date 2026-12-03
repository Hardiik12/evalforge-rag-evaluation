# API Reference

All `/api/v1/*` endpoints require authentication via either `X-EvalForge-Service-Token: <token>` or `Authorization: Bearer <token>`. Missing, malformed, or invalid credentials return `HTTP 401 Unauthorized`. If `SERVICE_TOKEN` is unset/empty on the server, requests fail closed with `HTTP 500`.

## Endpoints (Verified Against OpenAPI Schema)

| Method | Path | Auth | Success Status | Description |
|---|---|---|---|---|
| `GET` | `/health` | Public | `200 OK` | Service readiness probe (`{"status": "ok", "service": "rag-evaluation-system"}`) |
| `POST` | `/api/v1/documents` | Required | `201 Created` (`200` if duplicate) | Upload `.txt`, `.md`, or `.pdf` multipart file; extracts text and indexes chunks |
| `GET` | `/api/v1/documents` | Required | `200 OK` | List indexed documents and chunk counts |
| `POST` | `/api/v1/datasets` | Required | `201 Created` | Create an evaluation dataset (`DatasetCreate`) |
| `GET` | `/api/v1/datasets` | Required | `200 OK` | List evaluation datasets |
| `GET` | `/api/v1/datasets/{dataset_id}` | Required | `200 OK` | Retrieve dataset metadata and cases (`404` if missing) |
| `POST` | `/api/v1/evaluations` | Required | `201 Created` | Execute retrieval evaluation (`EvaluationRequest`) and persist `EvaluationRun` |
| `GET` | `/api/v1/evaluations` | Required | `200 OK` | List persisted evaluation runs |
| `GET` | `/api/v1/evaluations/{run_id}` | Required | `200 OK` | Retrieve persisted evaluation run (`404` if missing) |
| `POST` | `/api/v1/evaluations/compare` | Required | `200 OK` | Compare runs (`EvaluationComparisonRequest`) |
| `GET` | `/api/v1/evaluations/compare` | Required | `200 OK` | Compare runs via `?run_ids=id1,id2` (`400` if `< 2` IDs) |

## Representative Requests & Responses

### `POST /api/v1/datasets`
Request:
```json
{
  "name": "Policy Demo Dataset",
  "version": "1.0.0",
  "description": "Standalone retrieval test cases",
  "cases": [
    {
      "case_id": "leave-001",
      "question": "How many annual leave days do employees receive?",
      "relevant_document_ids": ["demo_doc_policy_001"],
      "relevant_chunk_ids": ["demo_doc_policy_001_c0000"],
      "reference_context": "Employees receive 18 days of annual leave per calendar year."
    }
  ]
}
```
Response (`201 Created`):
```json
{
  "id": "<dataset-uuid>",
  "name": "Policy Demo Dataset",
  "version": "1.0.0",
  "case_count": 1
}
```

### `POST /api/v1/evaluations`
Request (`EvaluationRequest`):
```json
{
  "dataset_id": "<dataset-uuid>",
  "top_k": 3,
  "retriever_type": "hybrid",
  "embedding_model": "all-MiniLM-L6-v2",
  "hybrid_config": {"bm25_weight": 1.0, "dense_weight": 1.0, "rrf_k": 60},
  "enable_verification": false
}
```
Error responses:
- `400 Bad Request`: Unsupported retriever/configuration or `< 2` comparison IDs.
- `401 Unauthorized`: Missing, malformed, or invalid service token.
- `404 Not Found`: Unknown `dataset_id` or `run_id`.
- `413 Content Too Large`: Upload exceeds `MAX_UPLOAD_MB`.
- `422 Unprocessable Content`: Schema validation failure or unextractable document text.
- `500 Internal Server Error`: Server misconfiguration or optional P02 module unavailable when `enable_verification=true`.
