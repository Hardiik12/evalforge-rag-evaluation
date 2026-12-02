from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from app.db.database import get_db
from app.db.models import Dataset, EvaluationRun
from app.schemas.evaluations import (
    EvaluationComparisonOut,
    EvaluationComparisonRequest,
    EvaluationRequest,
)
from app.services.evaluation_service import (
    compare_evaluation_runs,
    run_unified_evaluation,
)


def get_verification_client() -> Any:
    """Dependency provider for optional VerificationClient.

    Returns None by default, allowing run_unified_evaluation to lazily load
    VerificationClient only when verification is enabled. Can be overridden in tests.
    """
    return None


router = APIRouter()


@router.post("", status_code=status.HTTP_201_CREATED)
async def create_evaluation(
    payload: EvaluationRequest,
    db: Session = Depends(get_db),
    verification_client: Any = Depends(get_verification_client),
):
    dataset = db.get(Dataset, payload.dataset_id)
    if not dataset:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Dataset not found")
    try:
        run = await run_unified_evaluation(
            db, dataset, payload, verification_client=verification_client
        )
    except ValueError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status.HTTP_500_INTERNAL_SERVER_ERROR, f"Evaluation execution failed: {exc}"
        ) from exc

    return {
        "run_id": run.id,
        "dataset_id": run.dataset_id,
        "status": run.status,
        "config": run.config,
        "summary": run.summary,
        "case_results": run.case_results,
    }


@router.post("/compare", response_model=EvaluationComparisonOut)
def compare_evaluations_post(payload: EvaluationComparisonRequest, db: Session = Depends(get_db)):
    try:
        return compare_evaluation_runs(db, payload.run_ids)
    except ValueError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc)) from exc


@router.get("/compare", response_model=EvaluationComparisonOut)
def compare_evaluations_get(
    run_ids: str = Query(..., description="Comma-separated list of run IDs to compare"),
    db: Session = Depends(get_db),
):
    ids = [rid.strip() for rid in run_ids.split(",") if rid.strip()]
    if len(ids) < 2:
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST, "Must provide at least two run IDs to compare"
        )
    try:
        return compare_evaluation_runs(db, ids)
    except ValueError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc)) from exc


@router.get("/{run_id}")
def get_evaluation(run_id: str, db: Session = Depends(get_db)):
    run = db.get(EvaluationRun, run_id)
    if not run:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Evaluation run not found")
    return {
        "run_id": run.id,
        "dataset_id": run.dataset_id,
        "status": run.status,
        "config": run.config,
        "summary": run.summary,
        "case_results": run.case_results,
    }


@router.get("")
def list_evaluations(db: Session = Depends(get_db)):
    runs = db.query(EvaluationRun).order_by(EvaluationRun.created_at.desc()).all()
    return [
        {
            "run_id": r.id,
            "dataset_id": r.dataset_id,
            "status": r.status,
            "config": r.config,
            "summary": r.summary,
        }
        for r in runs
    ]
