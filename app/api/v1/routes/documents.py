import hashlib
from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, Depends, File, Form, HTTPException, Response, UploadFile, status
from sqlalchemy.orm import Session

from app.core.config import settings
from app.db.database import get_db
from app.db.models import Chunk, Document
from app.ingestion.chunking import chunk_text
from app.ingestion.extract import SUPPORTED_SUFFIXES, extract_text

router = APIRouter()


@router.post("", status_code=status.HTTP_201_CREATED)
async def upload_document(
    response: Response,
    file: UploadFile = File(...),
    document_id: str | None = Form(None),
    db: Session = Depends(get_db),
):
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Supported formats: .txt, .md, .pdf")

    max_bytes = settings.max_upload_mb * 1024 * 1024
    chunk_size_bytes = 64 * 1024
    doc_id = document_id.strip() if document_id and document_id.strip() else str(uuid4())
    safe_name = Path(file.filename or "upload").name
    temp_destination = settings.upload_path / f"tmp_{doc_id}_{safe_name}"
    final_destination = settings.upload_path / f"{doc_id}_{safe_name}"

    total_bytes = 0
    hasher = hashlib.sha256()

    try:
        with open(temp_destination, "wb") as f_out:
            while True:
                chunk = await file.read(chunk_size_bytes)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > max_bytes:
                    raise HTTPException(
                        status.HTTP_413_CONTENT_TOO_LARGE,
                        "File exceeds configured upload limit",
                    )
                hasher.update(chunk)
                f_out.write(chunk)
    except HTTPException:
        temp_destination.unlink(missing_ok=True)
        raise
    except Exception:
        temp_destination.unlink(missing_ok=True)
        raise HTTPException(
            status.HTTP_500_INTERNAL_SERVER_ERROR,
            "Failed to save uploaded file",
        )

    digest = hasher.hexdigest()

    existing = db.query(Document).filter_by(content_hash=digest).first()
    if existing:
        temp_destination.unlink(missing_ok=True)
        response.status_code = status.HTTP_200_OK
        return {
            "id": existing.id,
            "filename": existing.filename,
            "chunk_count": len(existing.chunks),
            "status": "already_exists",
        }

    temp_destination.rename(final_destination)

    try:
        text = extract_text(final_destination)
    except Exception:
        final_destination.unlink(missing_ok=True)
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            "Could not extract document text",
        )

    pieces = chunk_text(text, settings.chunk_size, settings.chunk_overlap)
    if not pieces:
        final_destination.unlink(missing_ok=True)
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            "No extractable text found in document",
        )

    try:
        doc = Document(id=doc_id, filename=safe_name, content_hash=digest, status="indexed")
        db.add(doc)
        for index, piece in enumerate(pieces):
            db.add(
                Chunk(
                    id=f"{doc_id}_c{index:04d}",
                    document_id=doc_id,
                    chunk_index=index,
                    text=piece,
                    token_count=len(piece.split()),
                )
            )
        db.commit()
    except Exception:
        db.rollback()
        final_destination.unlink(missing_ok=True)
        raise HTTPException(
            status.HTTP_500_INTERNAL_SERVER_ERROR,
            "Failed to persist document and chunks",
        )

    return {"id": doc_id, "filename": safe_name, "chunk_count": len(pieces), "status": "indexed"}


@router.get("")
def list_documents(db: Session = Depends(get_db)):
    docs = db.query(Document).order_by(Document.created_at.desc()).all()
    return [
        {"id": d.id, "filename": d.filename, "chunk_count": len(d.chunks), "status": d.status}
        for d in docs
    ]
