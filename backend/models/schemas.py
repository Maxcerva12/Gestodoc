from pydantic import BaseModel
from typing import Optional, List, Dict, Any
from datetime import datetime

class UploadResponse(BaseModel):
    doc_id: str
    filename: str
    doc_type: str
    record_count: int
    detected_columns: List[str]
    annex_labels: List[str]
    units: List[str]
    message: str

class ChatRequest(BaseModel):
    session_id: str
    query: str
    doc_ids: Optional[List[str]] = None  # Filter to specific docs

class ChatResponse(BaseModel):
    session_id: str
    query: str
    response: str
    query_type: str
    sources: List[str]
    error: Optional[str] = None

class DocumentInfo(BaseModel):
    doc_id: str
    filename: str
    doc_type: str
    uploaded_at: str
    record_count: int
    detected_columns: List[str]
    annex_labels: List[str]
    units: List[str]

class DocumentListResponse(BaseModel):
    documents: List[DocumentInfo]
    total: int
