"""
Ingestion Agent: detects file type, routes to appropriate parser,
returns unified parsed result.
"""

import os
import uuid
import shutil
from pathlib import Path
from typing import Dict, Any

from backend.config import get_settings
from backend.parsers.pdf_parser import parse_pdf
from backend.parsers.excel_parser import parse_excel


SUPPORTED_TYPES = {
    ".pdf": "pdf",
    ".xlsx": "xlsx",
    ".xls": "xls",
    ".docx": "docx",
    ".csv": "csv",
}


def detect_file_type(filename: str) -> str:
    ext = Path(filename).suffix.lower()
    return SUPPORTED_TYPES.get(ext, "unknown")


def ingest_document(file_bytes: bytes, filename: str) -> Dict[str, Any]:
    """
    Save file, detect type, parse, and return structured result.
    Returns dict with: doc_id, schema, text_chunks, table_records, raw_text
    """
    settings = get_settings()
    doc_id = str(uuid.uuid4())
    file_type = detect_file_type(filename)

    if file_type == "unknown":
        raise ValueError(f"Unsupported file type: {Path(filename).suffix}")

    # Save to disk
    save_path = Path(settings.upload_dir) / f"{doc_id}_{filename}"
    with open(save_path, "wb") as f:
        f.write(file_bytes)

    # Parse
    if file_type == "pdf":
        result = parse_pdf(str(save_path), doc_id, filename)
    elif file_type in ("xlsx", "xls"):
        result = parse_excel(str(save_path), doc_id, filename)
    elif file_type == "docx":
        result = _parse_docx(str(save_path), doc_id, filename)
    elif file_type == "csv":
        result = _parse_csv(str(save_path), doc_id, filename)
    else:
        raise ValueError(f"Parser not implemented for: {file_type}")

    result["doc_id"] = doc_id
    result["filename"] = filename
    result["file_type"] = file_type
    result["save_path"] = str(save_path)

    return result


def _parse_docx(filepath: str, doc_id: str, filename: str) -> Dict[str, Any]:
    """Basic DOCX parser using python-docx."""
    try:
        import docx
        document = docx.Document(filepath)
        text = "\n".join(p.text for p in document.paragraphs if p.text.strip())
        chunks = [{
            "chunk_id": str(uuid.uuid4()),
            "doc_id": doc_id,
            "doc_name": filename,
            "doc_type": "docx",
            "annex": None,
            "unit": None,
            "content": text[:2000],
            "chunk_type": "text",
            "metadata": {},
        }]
        return {
            "text_chunks": chunks,
            "table_records": [],
            "schema": {
                "doc_id": doc_id,
                "doc_name": filename,
                "doc_type": "docx",
                "detected_columns": [],
                "annex_labels": [],
                "units": [],
                "record_count": 0,
                "has_grades": False,
                "has_military_ranks": False,
            },
            "raw_text": text,
        }
    except ImportError:
        raise ValueError("python-docx not installed")


def _parse_csv(filepath: str, doc_id: str, filename: str) -> Dict[str, Any]:
    import pandas as pd
    from backend.utils.military import normalize_column_name, classify_military_grade

    df = pd.read_csv(filepath)
    normalized_cols = [normalize_column_name(c) for c in df.columns]
    df.columns = normalized_cols

    records = []
    for idx, row in df.iterrows():
        row_data = {k: str(v) for k, v in row.to_dict().items() if pd.notna(v)}
        grado = row_data.get("grado", "")
        mil_class = classify_military_grade(grado) if grado else None
        records.append({
            "chunk_id": str(uuid.uuid4()),
            "doc_id": doc_id,
            "doc_name": filename,
            "doc_type": "csv",
            "annex": None,
            "unit": row_data.get("unidad"),
            "content": " | ".join(f"{k}: {v}" for k, v in row_data.items()),
            "chunk_type": "row",
            "metadata": {"row_idx": idx, "military_class": mil_class},
            "data": row_data,
        })

    return {
        "text_chunks": [],
        "table_records": records,
        "schema": {
            "doc_id": doc_id,
            "doc_name": filename,
            "doc_type": "csv",
            "detected_columns": normalized_cols,
            "annex_labels": [],
            "units": list(df["unidad"].dropna().unique()) if "unidad" in df.columns else [],
            "record_count": len(records),
            "has_grades": "calificacion_final" in normalized_cols,
            "has_military_ranks": "grado" in normalized_cols,
        },
        "raw_text": df.to_string(),
    }
