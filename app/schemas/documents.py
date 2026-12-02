from pydantic import BaseModel


class DocumentOut(BaseModel):
    id: str
    filename: str
    chunk_count: int
    status: str
