import io
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.core.config import settings
from app.db.database import Base, get_db
from app.main import app


@pytest.fixture
def test_client(tmp_path: Path):
    # Setup temporary SQLite database and upload storage
    test_db_file = tmp_path / "test_api.db"
    test_engine = create_engine(
        f"sqlite:///{test_db_file}",
        connect_args={"check_same_thread": False},
    )
    TestingSessionLocal = sessionmaker(bind=test_engine, autoflush=False, autocommit=False)
    Base.metadata.create_all(bind=test_engine)

    original_upload_dir = settings.upload_dir
    settings.upload_dir = str(tmp_path / "uploads")

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db

    with TestClient(app, headers={"X-EvalForge-Service-Token": settings.service_token}) as client:
        yield client

    app.dependency_overrides.clear()
    settings.upload_dir = original_upload_dir


def test_health(test_client):
    response = test_client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_document_upload_success_and_duplicate(test_client):
    content = b"Employee leave policy: 18 days of annual leave."
    file_obj = ("policy.txt", io.BytesIO(content), "text/plain")

    # 1. Initial upload -> 201 Created
    res1 = test_client.post("/api/v1/documents", files={"file": file_obj})
    assert res1.status_code == 201
    data1 = res1.json()
    assert data1["status"] == "indexed"
    assert data1["chunk_count"] == 1
    doc_id = data1["id"]

    # 2. Duplicate upload of identical content -> 200 OK with already_exists
    file_obj2 = ("policy_duplicate.txt", io.BytesIO(content), "text/plain")
    res2 = test_client.post("/api/v1/documents", files={"file": file_obj2})
    assert res2.status_code == 200
    data2 = res2.json()
    assert data2["id"] == doc_id
    assert data2["status"] == "already_exists"

    # 3. List documents
    res_list = test_client.get("/api/v1/documents")
    assert res_list.status_code == 200
    assert len(res_list.json()) == 1


def test_document_upload_unsupported_format(test_client):
    file_obj = ("archive.zip", io.BytesIO(b"binary data"), "application/zip")
    res = test_client.post("/api/v1/documents", files={"file": file_obj})
    assert res.status_code == 400
    assert "Supported formats" in res.json()["detail"]


def test_document_upload_size_limit_and_cleanup(test_client, monkeypatch):
    # Set MAX_UPLOAD_MB to a tiny threshold (e.g. 1 MB) for testing
    monkeypatch.setattr(settings, "max_upload_mb", 1)

    # 2 MB payload to exceed limit
    oversized = b"A" * (2 * 1024 * 1024)
    file_obj = ("large.txt", io.BytesIO(oversized), "text/plain")

    res = test_client.post("/api/v1/documents", files={"file": file_obj})
    assert res.status_code == 413
    assert "upload limit" in res.json()["detail"]

    # Verify no temporary or final files remain in upload directory
    upload_files = list(Path(settings.upload_dir).glob("*"))
    assert len(upload_files) == 0


def test_document_upload_empty_text_cleanup(test_client):
    file_obj = ("empty.txt", io.BytesIO(b"   \n\n  \t  "), "text/plain")
    res = test_client.post("/api/v1/documents", files={"file": file_obj})
    assert res.status_code == 422
    assert "No extractable text" in res.json()["detail"]

    # Verify clean up on failure
    upload_files = list(Path(settings.upload_dir).glob("*"))
    assert len(upload_files) == 0


def test_dataset_crud_and_evaluations_end_to_end(test_client):
    # 1. Upload sample doc
    content = b"Annual leave is 18 days per calendar year. Remote work is 2 days per week."
    file_obj = ("handbook.txt", io.BytesIO(content), "text/plain")
    res_doc = test_client.post("/api/v1/documents", files={"file": file_obj})
    assert res_doc.status_code == 201
    doc_id = res_doc.json()["id"]

    # 2. Create dataset
    ds_payload = {
        "name": "handbook-eval-dataset",
        "description": "Evaluation of employee handbook",
        "cases": [
            {
                "case_id": "c-leave",
                "question": "How many annual leave days are provided?",
                "reference_context": "Annual leave is 18 days per calendar year.",
                "relevant_document_ids": [doc_id],
            },
            {
                "case_id": "c-unlabelled",
                "question": "What is the policy for general questions?",
                "reference_context": None,
                "relevant_document_ids": [],
            },
        ],
    }
    res_ds = test_client.post("/api/v1/datasets", json=ds_payload)
    assert res_ds.status_code == 201
    ds_id = res_ds.json()["id"]

    # Get dataset
    res_get_ds = test_client.get(f"/api/v1/datasets/{ds_id}")
    assert res_get_ds.status_code == 200
    assert res_get_ds.json()["name"] == "handbook-eval-dataset"

    # 3. Run BM25 evaluation
    res_bm25 = test_client.post(
        "/api/v1/evaluations",
        json={"dataset_id": ds_id, "top_k": 3, "retriever_type": "bm25"},
    )
    assert res_bm25.status_code == 201
    run_bm25 = res_bm25.json()
    run_id_bm25 = run_bm25["run_id"]
    assert run_bm25["config"]["retriever"] == "bm25"
    assert run_bm25["summary"]["recall_at_k"] == 1.0

    # Verify unlabelled case metrics are None
    unlabelled_case = next(c for c in run_bm25["case_results"] if c["case_id"] == "c-unlabelled")
    assert unlabelled_case["metrics"]["recall_at_k"] is None
    assert unlabelled_case["labeling"] == "unlabelled"

    # 4. Run Dense evaluation (using deterministic offline embedding adapter)
    res_dense = test_client.post(
        "/api/v1/evaluations",
        json={
            "dataset_id": ds_id,
            "top_k": 3,
            "retriever_type": "dense",
            "embedding_model": "deterministic-hash-384",
        },
    )
    assert res_dense.status_code == 201
    run_dense = res_dense.json()
    run_id_dense = run_dense["run_id"]
    assert run_dense["config"]["retriever"] == "dense"
    assert run_dense["config"]["embedding_model"] == "deterministic-hash-384"
    assert run_dense["summary"]["recall_at_k"] == 1.0

    # 5. Run Hybrid evaluation (RRF)
    res_hybrid = test_client.post(
        "/api/v1/evaluations",
        json={
            "dataset_id": ds_id,
            "top_k": 3,
            "retriever_type": "hybrid",
            "embedding_model": "deterministic-hash-384",
            "hybrid_config": {"bm25_weight": 1.5, "dense_weight": 1.0, "rrf_k": 60},
        },
    )
    assert res_hybrid.status_code == 201
    run_hybrid = res_hybrid.json()
    run_id_hybrid = run_hybrid["run_id"]
    assert run_hybrid["config"]["retriever"] == "hybrid"
    assert run_hybrid["config"]["hybrid_config"]["bm25_weight"] == 1.5

    # 6. Compare evaluation runs (POST and GET)
    res_compare = test_client.post(
        "/api/v1/evaluations/compare",
        json={"run_ids": [run_id_bm25, run_id_dense]},
    )
    assert res_compare.status_code == 200
    compare_data = res_compare.json()
    assert len(compare_data["runs"]) == 2
    assert "recall_at_k" in compare_data["metrics_comparison"]
    assert compare_data["all_same_dataset"] is True

    # GET comparison endpoint
    res_compare_get = test_client.get(
        f"/api/v1/evaluations/compare?run_ids={run_id_bm25},{run_id_hybrid}"
    )
    assert res_compare_get.status_code == 200
    assert len(res_compare_get.json()["runs"]) == 2


def test_empty_corpus_evaluation(test_client):
    # Create dataset with no documents in DB
    ds_payload = {
        "name": "empty-corpus-dataset",
        "cases": [
            {
                "case_id": "c1",
                "question": "What is the revenue?",
                "reference_context": "Revenue was 10M",
                "relevant_document_ids": ["non-existent-doc-id"],
            }
        ],
    }
    res_ds = test_client.post("/api/v1/datasets", json=ds_payload)
    ds_id = res_ds.json()["id"]

    res_eval = test_client.post(
        "/api/v1/evaluations",
        json={"dataset_id": ds_id, "top_k": 5, "retriever_type": "bm25"},
    )
    assert res_eval.status_code == 201
    run = res_eval.json()
    assert run["summary"]["recall_at_k"] == 0.0
    assert run["case_results"][0]["retrieved"] == []
