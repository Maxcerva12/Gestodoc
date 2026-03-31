"""
Indexing Agent: chunks documents and stores in ChromaDB + SQLite.
"""

import json
from typing import Dict, Any, List
from datetime import datetime

from sqlalchemy import create_engine, Column, String, Integer, Text, DateTime, JSON
from sqlalchemy.orm import declarative_base, sessionmaker
from sqlalchemy.pool import StaticPool

from backend.config import get_settings
from backend.rag.vector_store import index_chunks

Base = declarative_base()

class DocumentMeta(Base):
    __tablename__ = "documents"
    doc_id = Column(String, primary_key=True)
    filename = Column(String)
    doc_type = Column(String)
    uploaded_at = Column(DateTime, default=datetime.utcnow)
    schema_json = Column(Text)  # JSON string of schema
    record_count = Column(Integer, default=0)

class StructuredRecord(Base):
    __tablename__ = "records"
    chunk_id = Column(String, primary_key=True)
    doc_id = Column(String, index=True)
    doc_name = Column(String)
    doc_type = Column(String)
    annex = Column(String, index=True)
    unit = Column(String, index=True)
    military_class = Column(String, index=True)
    data_json = Column(Text)  # JSON string of row data
    content = Column(Text)


_engine = None
_Session = None

def _get_session():
    global _engine, _Session
    if _engine is None:
        settings = get_settings()
        _engine = create_engine(
            f"sqlite:///{settings.sqlite_db_path}",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )
        Base.metadata.create_all(_engine)
        _Session = sessionmaker(bind=_engine)
    return _Session()


def index_document(parsed_result: Dict[str, Any], enhanced_schema: Dict[str, Any]) -> Dict[str, Any]:
    """
    Store document metadata in SQLite and chunks in ChromaDB.
    Returns indexing stats.
    """
    doc_id = parsed_result["doc_id"]
    filename = parsed_result["filename"]
    text_chunks = parsed_result.get("text_chunks", [])
    table_records = parsed_result.get("table_records", [])

    # Index all chunks into ChromaDB
    all_chunks = text_chunks + table_records
    indexed_count = index_chunks(all_chunks)

    # Store structured records in SQLite
    session = _get_session()
    try:
        # Save doc metadata
        existing = session.query(DocumentMeta).filter_by(doc_id=doc_id).first()
        if existing:
            session.delete(existing)

        doc_meta = DocumentMeta(
            doc_id=doc_id,
            filename=filename,
            doc_type=parsed_result.get("file_type", "unknown"),
            schema_json=json.dumps(enhanced_schema, ensure_ascii=False),
            record_count=len(table_records),
        )
        session.add(doc_meta)

        # Save records
        session.query(StructuredRecord).filter_by(doc_id=doc_id).delete()
        for rec in table_records:
            sr = StructuredRecord(
                chunk_id=rec["chunk_id"],
                doc_id=doc_id,
                doc_name=filename,
                doc_type=rec.get("doc_type", ""),
                annex=rec.get("annex") or "",
                unit=rec.get("unit") or "",
                military_class=rec.get("metadata", {}).get("military_class") or "",
                data_json=json.dumps(rec.get("data", {}), ensure_ascii=False),
                content=rec.get("content", ""),
            )
            session.add(sr)

        session.commit()
    except Exception as e:
        session.rollback()
        raise e
    finally:
        session.close()

    return {
        "doc_id": doc_id,
        "chunks_indexed": indexed_count,
        "records_stored": len(table_records),
    }


def get_all_documents() -> List[Dict[str, Any]]:
    session = _get_session()
    try:
        docs = session.query(DocumentMeta).all()
        result = []
        for d in docs:
            schema = json.loads(d.schema_json) if d.schema_json else {}
            result.append({
                "doc_id": d.doc_id,
                "filename": d.filename,
                "doc_type": d.doc_type,
                "uploaded_at": d.uploaded_at.isoformat() if d.uploaded_at else "",
                "record_count": d.record_count,
                "detected_columns": schema.get("detected_columns", []),
                "annex_labels": schema.get("annex_labels", []),
                "units": schema.get("units", []),
            })
        return result
    finally:
        session.close()


def get_structured_records(
    doc_ids: List[str] = None,
    annexes: List[str] = None,
    exclude_annexes: List[str] = None,
    military_classes: List[str] = None,
    units: List[str] = None,
) -> List[Dict[str, Any]]:
    """Query structured records with filters."""
    session = _get_session()
    try:
        q = session.query(StructuredRecord)
        if doc_ids:
            q = q.filter(StructuredRecord.doc_id.in_(doc_ids))
        if annexes:
            q = q.filter(StructuredRecord.annex.in_(annexes))
        if exclude_annexes:
            q = q.filter(~StructuredRecord.annex.in_(exclude_annexes))
        if military_classes:
            q = q.filter(StructuredRecord.military_class.in_(military_classes))
        if units:
            q = q.filter(StructuredRecord.unit.in_(units))

        records = q.all()
        result = []
        for r in records:
            data = json.loads(r.data_json) if r.data_json else {}
            result.append({
                "doc_id": r.doc_id,
                "doc_name": r.doc_name,
                "annex": r.annex,
                "unit": r.unit,
                "military_class": r.military_class,
                "data": data,
                "content": r.content,
            })
        return result
    finally:
        session.close()


def get_document_schema(doc_id: str) -> Dict[str, Any]:
    session = _get_session()
    try:
        doc = session.query(DocumentMeta).filter_by(doc_id=doc_id).first()
        if doc and doc.schema_json:
            return json.loads(doc.schema_json)
        return {}
    finally:
        session.close()
