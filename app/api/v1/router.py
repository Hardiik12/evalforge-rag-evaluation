from fastapi import APIRouter, Depends

from app.api.deps import verify_service_token
from app.api.v1.routes import datasets, documents, evaluations

api_router = APIRouter(dependencies=[Depends(verify_service_token)])
api_router.include_router(documents.router, prefix="/documents", tags=["documents"])
api_router.include_router(datasets.router, prefix="/datasets", tags=["datasets"])
api_router.include_router(evaluations.router, prefix="/evaluations", tags=["evaluations"])
