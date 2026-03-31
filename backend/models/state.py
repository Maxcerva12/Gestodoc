from typing import TypedDict, List, Optional, Dict, Any, Annotated
import operator

class DocumentChunk(TypedDict):
    chunk_id: str
    doc_id: str
    doc_name: str
    doc_type: str  # "pdf", "xlsx", "docx"
    annex: Optional[str]  # "A", "B", etc.
    unit: Optional[str]
    content: str
    chunk_type: str  # "text", "table", "row"
    metadata: Dict[str, Any]
    embedding: Optional[List[float]]

class StructuredRecord(TypedDict):
    doc_id: str
    doc_name: str
    annex: Optional[str]
    row_index: int
    data: Dict[str, Any]
    detected_columns: List[str]
    military_class: Optional[str]

class DocumentSchema(TypedDict):
    doc_id: str
    doc_name: str
    doc_type: str
    detected_columns: List[str]
    annex_labels: List[str]
    units: List[str]
    record_count: int
    has_grades: bool
    has_military_ranks: bool

class AgentState(TypedDict):
    # Input
    session_id: str
    query: str
    uploaded_doc_ids: List[str]

    # Processing
    query_type: str  # "rag", "structured", "analytics", "hybrid"
    query_intent: str
    filters: Dict[str, Any]

    # Retrieved data
    retrieved_chunks: List[DocumentChunk]
    structured_records: List[StructuredRecord]
    analytics_result: Optional[Dict[str, Any]]

    # Schema knowledge
    known_schemas: List[DocumentSchema]

    # Output
    response: str
    error: Optional[str]
    sources: List[str]
