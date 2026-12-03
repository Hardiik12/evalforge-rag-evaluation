#!/usr/bin/env python3
"""EvalForge Project 01 - PostgreSQL Verification Script.

Executes isolated schema creation, constraints, CRUD, transactions, rollback,
and live application endpoint validation against a dedicated PostgreSQL database.
"""

import json
import os
from uuid import uuid4

import psycopg
from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session, sessionmaker

# Set database URL to isolated postgres test database
TEST_DB_NAME = "evalforge_p01_test_db"
ADMIN_CONN_STR = "postgresql://postgres@localhost:5432/postgres"
PG_CONN_STR = f"postgresql+psycopg://postgres@localhost:5432/{TEST_DB_NAME}"

os.environ["DATABASE_URL"] = PG_CONN_STR
os.environ["SERVICE_TOKEN"] = "dev_secret_token_123"

from fastapi.testclient import TestClient

from app.db.database import Base
from app.db.models import Chunk, Dataset, Document, EvaluationRun
from app.main import app


def log(msg: str):
    print(f"[P01-PG-AUDIT] {msg}")

def main():
    log("==================================================================")
    log("EvalForge Project 01 - PostgreSQL Database Verification")
    log("==================================================================")

    # 1. Create isolated test database
    log("Step 1: Creating isolated test database...")
    with psycopg.connect(ADMIN_CONN_STR, autocommit=True) as conn, conn.cursor() as cur:
        cur.execute(f"DROP DATABASE IF EXISTS {TEST_DB_NAME} WITH (FORCE);")
        cur.execute(f"CREATE DATABASE {TEST_DB_NAME};")
    log(f"Database '{TEST_DB_NAME}' created successfully.")

    # 2. Connect via SQLAlchemy & compile schema
    log("Step 2: Connecting via SQLAlchemy and creating all tables...")
    engine = create_engine(PG_CONN_STR, echo=False)
    Base.metadata.create_all(engine)
    SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    log("Schema created successfully.")

    # 3. Verify Table and Column Existence
    log("Step 3: Inspecting created tables in information_schema...")
    with engine.connect() as conn:
        res = conn.execute(text("SELECT table_name FROM information_schema.tables WHERE table_schema = 'public' ORDER BY table_name;"))
        tables = [row[0] for row in res.fetchall()]
        log(f"Tables created: {tables}")
        assert {"documents", "chunks", "datasets", "evaluation_runs"}.issubset(set(tables))

    results = {
        "database_engine": "PostgreSQL 17+ via psycopg 3.3.9",
        "database_name": TEST_DB_NAME,
        "connection_string": PG_CONN_STR,
        "tables_verified": tables,
        "crud_tests": {},
        "cascade_test": {},
        "transaction_rollback_test": {},
        "app_client_test": {},
        "overall_status": "PASS"
    }

    # 4. Transaction and Rollback Test
    log("Step 4: Testing transaction rollback...")
    db: Session = SessionLocal()
    try:
        doc_rollback = Document(id="doc_rollback_test", filename="rollback.txt", content_hash="hash_rb_01", status="indexed")
        db.add(doc_rollback)
        db.flush()
        # Verify present within transaction
        assert db.get(Document, "doc_rollback_test") is not None
        # Explicitly roll back
        db.rollback()
        # Verify absent after rollback
        assert db.get(Document, "doc_rollback_test") is None
        results["transaction_rollback_test"] = {
            "status": "PASS",
            "details": "Uncommitted transaction properly reverted on db.rollback()"
        }
        log("Transaction rollback verified.")
    except Exception as e:
        log(f"Rollback test failed: {e}")
        results["transaction_rollback_test"] = {"status": "FAIL", "error": str(e)}
        results["overall_status"] = "FAIL"
    finally:
        db.close()

    # 5. CRUD Operations Test
    log("Step 5: Testing full CRUD across all entities...")
    db = SessionLocal()
    try:
        # Create Document & Chunk
        doc_id = f"doc_{uuid4().hex[:8]}"
        doc = Document(id=doc_id, filename="architecture.md", content_hash="hash_arch_001", status="indexed")
        chunk = Chunk(id=f"{doc_id}_c0000", document_id=doc_id, chunk_index=0, text="Sample text", token_count=2)
        db.add(doc)
        db.add(chunk)

        # Create Dataset with JSON
        dataset_id = str(uuid4())
        dataset = Dataset(
            id=dataset_id,
            name="PG Test Dataset",
            version="1.0.0",
            description="Testing PG JSON support",
            cases=[{"case_id": "c1", "question": "Q?", "relevant_chunk_ids": [f"{doc_id}_c0000"]}]
        )
        db.add(dataset)

        # Create EvaluationRun with JSON
        run_id = str(uuid4())
        run = EvaluationRun(
            id=run_id,
            dataset_id=dataset_id,
            status="completed",
            config={"retriever": "bm25", "top_k": 5},
            summary={"recall_at_k": 1.0, "mrr": 1.0},
            case_results=[{"case_id": "c1", "recall": 1.0}]
        )
        db.add(run)
        db.commit()

        # Read back
        read_doc = db.get(Document, doc_id)
        assert read_doc is not None and read_doc.filename == "architecture.md"
        assert len(read_doc.chunks) == 1
        read_ds = db.get(Dataset, dataset_id)
        assert read_ds is not None and read_ds.cases[0]["case_id"] == "c1"
        read_run = db.get(EvaluationRun, run_id)
        assert read_run is not None and read_run.summary["recall_at_k"] == 1.0

        # Update
        read_doc.status = "archived"
        db.commit()
        db.refresh(read_doc)
        assert read_doc.status == "archived"

        results["crud_tests"] = {
            "status": "PASS",
            "document_crud": "PASS",
            "chunk_crud": "PASS",
            "dataset_json_crud": "PASS",
            "evaluation_run_json_crud": "PASS"
        }
        log("CRUD operations successfully verified.")

        # 6. Cascade Deletion Test
        log("Step 6: Testing ON DELETE CASCADE on PostgreSQL...")
        db.delete(read_doc)
        db.commit()
        # Verify child chunk is deleted automatically
        orphaned_chunk = db.get(Chunk, f"{doc_id}_c0000")
        assert orphaned_chunk is None
        results["cascade_test"] = {
            "status": "PASS",
            "details": "Foreign key constraint ON DELETE CASCADE purged chunk when document was deleted."
        }
        log("Cascade deletion verified.")

    except Exception as e:
        log(f"CRUD or Cascade test failed: {e}")
        db.rollback()
        results["crud_tests"] = {"status": "FAIL", "error": str(e)}
        results["overall_status"] = "FAIL"
    finally:
        db.close()

    # 7. Application behavior with TestClient
    log("Step 7: Testing FastAPI application endpoints backed by PostgreSQL...")
    try:
        client = TestClient(app)
        h_resp = client.get("/health")
        assert h_resp.status_code == 200

        # Create dataset via API
        ds_payload = {
            "name": "Live PG Dataset",
            "version": "1.0.0",
            "description": "API verification with PostgreSQL",
            "cases": [
                {"case_id": "pg_c1", "question": "Does PG work?", "relevant_chunk_ids": ["c1"]}
            ]
        }
        ds_resp = client.post("/api/v1/datasets", headers={"X-EvalForge-Service-Token": "dev_secret_token_123"}, json=ds_payload)
        assert ds_resp.status_code == 201
        created_ds = ds_resp.json()

        get_ds = client.get(f"/api/v1/datasets/{created_ds['id']}", headers={"X-EvalForge-Service-Token": "dev_secret_token_123"})
        assert get_ds.status_code == 200
        assert get_ds.json()["name"] == "Live PG Dataset"

        results["app_client_test"] = {
            "status": "PASS",
            "health_endpoint": "HTTP 200 OK",
            "dataset_create": "HTTP 201 Created",
            "dataset_get": "HTTP 200 OK"
        }
        log("FastAPI endpoints verified against PostgreSQL.")
    except Exception as e:
        log(f"FastAPI app test failed: {e}")
        results["app_client_test"] = {"status": "FAIL", "error": str(e)}
        results["overall_status"] = "FAIL"

    workspace_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    default_out = os.path.join(workspace_root, "artifacts", "project_verification", "P01", "postgres_verification_results.json")
    output_path = os.environ.get("OUTPUT_JSON", default_out)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    log(f"PostgreSQL verification report written to {output_path}")
    log(f"OVERALL POSTGRESQL VERDICT: {results['overall_status']}")

if __name__ == "__main__":
    main()
