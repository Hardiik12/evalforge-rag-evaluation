"""G4 QA, security, database, ingestion, and benchmark regression tests for P01."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from pypdf.errors import PdfReadError
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker

from app.core.config import Settings
from app.db.database import Base, get_db
from app.db.models import Chunk, Dataset, Document, EvaluationRun
from app.ingestion.chunking import chunk_text
from app.ingestion.extract import extract_text
from app.main import app

AUTH_HEADERS = {"X-EvalForge-Service-Token": "dev_secret_token_123"}


# ---------------------------------------------------------------------------
# 1. Ingestion & Configuration Unit Tests
# ---------------------------------------------------------------------------


def test_extract_text_formats_and_errors(tmp_path: Path):
    txt_file = tmp_path / "note.txt"
    txt_file.write_text("Hello RAG", encoding="utf-8")
    assert extract_text(txt_file) == "Hello RAG"

    md_file = tmp_path / "guide.md"
    md_file.write_text("# Title\nBody", encoding="utf-8")
    assert extract_text(md_file) == "# Title\nBody"

    bad_ext = tmp_path / "script.exe"
    bad_ext.write_text("binary", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported file type"):
        extract_text(bad_ext)

    corrupt_pdf = tmp_path / "corrupt.pdf"
    corrupt_pdf.write_bytes(b"not a valid pdf header")
    with pytest.raises(PdfReadError):
        extract_text(corrupt_pdf)


def test_chunk_text_large_input():
    text = " ".join(f"word{i}" for i in range(1000))
    chunks = chunk_text(text, chunk_size=200, overlap=40)
    assert len(chunks) > 5
    assert all(len(c) <= 200 for c in chunks)


def test_production_config_rejects_insecure_default_token():
    with pytest.raises(ValidationError):
        Settings(app_env="production", service_token="dev_secret_token_123")

    prod = Settings(app_env="production", service_token="a_strong_unique_prod_token_999")
    assert prod.service_token == "a_strong_unique_prod_token_999"


# ---------------------------------------------------------------------------
# 2. API Robustness, Path Traversal & Missing Optional Integration
# ---------------------------------------------------------------------------


def test_api_missing_resources_and_path_traversal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db_file = tmp_path / "g4_api.db"
    engine = create_engine(f"sqlite:///{db_file}", connect_args={"check_same_thread": False})
    TestingSession = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)

    def override_get_db():
        db = TestingSession()
        try:
            yield db
        finally:
            db.close()

    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()
    monkeypatch.setattr("app.core.config.settings.upload_dir", str(upload_dir))
    app.dependency_overrides[get_db] = override_get_db

    try:
        with TestClient(app) as client:
            # Missing resources -> 404
            assert client.get("/api/v1/datasets/nonexistent", headers=AUTH_HEADERS).status_code == 404
            assert client.get("/api/v1/evaluations/nonexistent", headers=AUTH_HEADERS).status_code == 404
            r_missing_ds = client.post(
                "/api/v1/evaluations",
                headers=AUTH_HEADERS,
                json={"dataset_id": "nonexistent", "top_k": 3, "retriever_type": "bm25"},
            )
            assert r_missing_ds.status_code == 404

            # Invalid payload -> 422
            r_bad = client.post("/api/v1/datasets", headers=AUTH_HEADERS, json={"name": ""})
            assert r_bad.status_code == 422

            # Path traversal filename sanitized to basename inside upload_dir
            r_up = client.post(
                "/api/v1/documents",
                headers=AUTH_HEADERS,
                files={"file": ("../../etc/passwd_test.txt", b"Safe policy content", "text/plain")},
            )
            assert r_up.status_code == 201
            body = r_up.json()
            assert body["filename"] == "passwd_test.txt"
            saved_files = list(upload_dir.iterdir())
            assert len(saved_files) == 1
            assert saved_files[0].parent == upload_dir
    finally:
        app.dependency_overrides.clear()
        engine.dispose()


def test_missing_optional_verification_module_returns_clear_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    db_file = tmp_path / "g4_missing_vc.db"
    engine = create_engine(f"sqlite:///{db_file}", connect_args={"check_same_thread": False})
    TestingSession = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)

    def override_get_db():
        db = TestingSession()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    monkeypatch.setattr(
        "app.services.evaluation_service._load_verification_integration",
        lambda: (_ for _ in ()).throw(
            RuntimeError(
                "Optional Project 02 verification integration is enabled, "
                "but 'app.services.verification_client' is not available."
            )
        ),
    )

    try:
        with TestClient(app) as client:
            ds_resp = client.post(
                "/api/v1/datasets",
                headers=AUTH_HEADERS,
                json={
                    "name": "Missing VC Test",
                    "version": "1.0.0",
                    "cases": [{"case_id": "c1", "question": "Q?", "relevant_chunk_ids": ["x"]}],
                },
            )
            assert ds_resp.status_code == 201
            ds_id = ds_resp.json()["id"]

            ev_resp = client.post(
                "/api/v1/evaluations",
                headers=AUTH_HEADERS,
                json={
                    "dataset_id": ds_id,
                    "top_k": 3,
                    "retriever_type": "bm25",
                    "enable_verification": True,
                },
            )
            assert ev_resp.status_code == 500
            assert "verification_client" in ev_resp.json()["detail"]
    finally:
        app.dependency_overrides.clear()
        engine.dispose()


# ---------------------------------------------------------------------------
# 3. Database Validation (SQLite + Optional Live PostgreSQL)
# ---------------------------------------------------------------------------


def test_sqlite_crud_fk_cascade_and_rollback(tmp_path: Path):
    db_file = tmp_path / "g4_sqlite.db"
    engine = create_engine(f"sqlite:///{db_file}", connect_args={"check_same_thread": False})

    @event.listens_for(engine, "connect")
    def _enable_fk(dbapi_conn, _):
        cursor = dbapi_conn.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    Base.metadata.create_all(bind=engine)
    SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

    with SessionLocal() as db:
        rb_doc = Document(id="rb_1", filename="rb.txt", content_hash="h_rb", status="indexed")
        db.add(rb_doc)
        db.flush()
        db.rollback()
        assert db.get(Document, "rb_1") is None

        doc = Document(id="d_1", filename="f.txt", content_hash="h_1", status="indexed")
        chunk = Chunk(id="d_1_c0000", document_id="d_1", chunk_index=0, text="hello", token_count=1)
        ds = Dataset(id="ds_1", name="DS", version="1.0.0", description="", cases=[{"case_id": "c1"}])
        run = EvaluationRun(
            id="run_1",
            dataset_id="ds_1",
            status="completed",
            config={"retriever_type": "bm25"},
            summary={"recall_at_k": 1.0},
            case_results=[{"case_id": "c1"}],
        )
        db.add_all([doc, chunk, ds, run])
        db.commit()

        assert db.get(EvaluationRun, "run_1").summary["recall_at_k"] == 1.0
        db.delete(doc)
        db.commit()
        assert db.get(Chunk, "d_1_c0000") is None

    engine.dispose()


def test_postgresql_runtime_crud_cascade_and_rollback():
    psycopg = pytest.importorskip("psycopg")
    admin_dsn = "postgresql://postgres@localhost:5432/postgres"
    db_name = f"evalforge_p01_g4_{uuid4().hex[:8]}"

    try:
        with (
            psycopg.connect(admin_dsn, autocommit=True, connect_timeout=2) as conn,
            conn.cursor() as cur,
        ):
            cur.execute(f"CREATE DATABASE {db_name};")
    except Exception as exc:
        pytest.skip(f"Local PostgreSQL unavailable on localhost:5432: {exc}")

    pg_dsn = f"postgresql+psycopg://postgres@localhost:5432/{db_name}"
    engine = create_engine(pg_dsn)
    try:
        Base.metadata.create_all(bind=engine)
        SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
        with SessionLocal() as db:
            rb_doc = Document(id="pg_rb", filename="rb.txt", content_hash="h_rb", status="indexed")
            db.add(rb_doc)
            db.flush()
            db.rollback()
            assert db.get(Document, "pg_rb") is None

            doc = Document(id="pg_d1", filename="pg.txt", content_hash="h_pg", status="indexed")
            chunk = Chunk(id="pg_d1_c0000", document_id="pg_d1", chunk_index=0, text="hi", token_count=1)
            db.add_all([doc, chunk])
            db.commit()

            db.delete(doc)
            db.commit()
            assert db.get(Chunk, "pg_d1_c0000") is None
    finally:
        engine.dispose()
        with psycopg.connect(admin_dsn, autocommit=True) as conn, conn.cursor() as cur:
            cur.execute(f"DROP DATABASE IF EXISTS {db_name} WITH (FORCE);")


# ---------------------------------------------------------------------------
# 4. Benchmark Runner Regression Test (Isolated Output)
# ---------------------------------------------------------------------------


def test_benchmark_runner_isolated_execution_and_missing_dataset(tmp_path: Path):
    repo_root = Path(__file__).resolve().parent.parent
    out_dir = tmp_path / "bench_artifacts"

    proc = subprocess.run(
        [
            sys.executable,
            str(repo_root / "benchmarks" / "run_retrieval_benchmark.py"),
            "--db-path",
            ":memory:",
            "--dataset",
            str(repo_root / "benchmark" / "benchmark_dataset_v1_1.json"),
            "--top-k",
            "3",
            "--embedding-type",
            "controlled",
            "--artifacts-dir",
            str(out_dir),
        ],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    for fname in (
        "results.json",
        "aggregate_metrics.json",
        "benchmark_report.md",
        "benchmark_diversity_report.md",
        "split_config.json",
    ):
        assert (out_dir / fname).is_file()

    agg = json.loads((out_dir / "aggregate_metrics.json").read_text(encoding="utf-8"))
    assert agg["benchmark_metadata"]["version"] == "1.1.0"
    assert agg["benchmark_metadata"]["top_k"] == 3

    bad_proc = subprocess.run(
        [
            sys.executable,
            str(repo_root / "benchmarks" / "run_retrieval_benchmark.py"),
            "--db-path",
            ":memory:",
            "--dataset",
            str(tmp_path / "does_not_exist.json"),
            "--artifacts-dir",
            str(out_dir),
        ],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_proc.returncode != 0
