from pydantic import BaseModel
from typing import List, Optional
from datetime import datetime


class DocumentBase(BaseModel):
    filename: str


class DocumentResponse(DocumentBase):
    id: str
    uploaded_at: datetime
    num_chunks: int
    status: str


class UploadResponse(BaseModel):
    message: str
    document_id: str
    filename: str


class QuestionRequest(BaseModel):
    question: str
    top_k: Optional[int] = 4


class SourceChunk(BaseModel):
    chunk_text: str
    score: float


class AnswerResponse(BaseModel):
    answer: str
    sources: List[SourceChunk]
    question: str