from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.db.database import get_db
from app.db.models import Dataset
from app.schemas.datasets import DatasetCreate

router = APIRouter()


@router.post("", status_code=201)
def create_dataset(payload: DatasetCreate, db: Session = Depends(get_db)):
    dataset = Dataset(
        id=str(uuid4()),
        name=payload.name,
        version=payload.version,
        description=payload.description,
        cases=[case.model_dump() for case in payload.cases],
    )
    db.add(dataset)
    db.commit()
    db.refresh(dataset)
    return {
        "id": dataset.id,
        "name": dataset.name,
        "version": dataset.version,
        "case_count": len(dataset.cases),
    }


@router.get("")
def list_datasets(db: Session = Depends(get_db)):
    datasets = db.query(Dataset).order_by(Dataset.created_at.desc()).all()
    return [
        {
            "id": d.id,
            "name": d.name,
            "version": getattr(d, "version", "1.0.0"),
            "case_count": len(d.cases),
        }
        for d in datasets
    ]


@router.get("/{dataset_id}")
def get_dataset(dataset_id: str, db: Session = Depends(get_db)):
    dataset = db.get(Dataset, dataset_id)
    if not dataset:
        raise HTTPException(404, "Dataset not found")
    return {
        "id": dataset.id,
        "name": dataset.name,
        "version": getattr(dataset, "version", "1.0.0"),
        "description": dataset.description,
        "cases": dataset.cases,
    }
