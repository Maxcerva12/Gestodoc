"""
PDF Parser using PyMuPDF + pdfplumber.
Extracts both text content and table data, preserving structure.
Detects annexes, units, and column headers from real military documents.
"""

import re
import uuid
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import pdfplumber
import fitz  # PyMuPDF

from backend.utils.military import detect_annex_label, detect_unit_from_text, normalize_column_name, classify_military_grade


def parse_pdf(filepath: str, doc_id: str, filename: str) -> Dict[str, Any]:
    """
    Parse a PDF file and return structured data:
    - text_chunks: list of text passages with metadata
    - table_records: list of row dicts with metadata
    - schema: detected schema info
    """
    filepath = Path(filepath)
    text_chunks: List[Dict[str, Any]] = []
    table_records: List[Dict[str, Any]] = []
    all_text = ""
    detected_annexes: List[str] = []
    detected_units: List[str] = []
    detected_columns: List[str] = []
    has_grades = False
    has_military_ranks = False

    with pdfplumber.open(filepath) as pdf:
        for page_num, page in enumerate(pdf.pages):
            # Extract raw text for annex/unit detection
            page_text = page.extract_text() or ""
            all_text += page_text + "\n"

            # Detect annex label from page text
            annex = detect_annex_label(page_text)
            if annex and annex not in detected_annexes:
                detected_annexes.append(annex)

            # Detect unit from page text
            unit = detect_unit_from_text(page_text)
            if unit and unit not in detected_units:
                detected_units.append(unit)

            # Extract tables
            tables = page.extract_tables()
            for table_idx, table in enumerate(tables):
                if not table:
                    continue
                table_data, columns = _process_table(
                    table, doc_id, filename, page_num, table_idx, annex, unit
                )
                table_records.extend(table_data)
                for col in columns:
                    if col and col not in detected_columns:
                        detected_columns.append(col)
                if table_data:
                    has_grades = has_grades or any("calificacion" in str(r.get("data", {})).lower() for r in table_data)
                    has_military_ranks = has_military_ranks or any(
                        r.get("data", {}).get("grado") for r in table_data
                    )

            # Extract meaningful text blocks (non-table paragraphs)
            lines = [l.strip() for l in page_text.split("\n") if l.strip()]
            if lines:
                page_chunk = {
                    "chunk_id": str(uuid.uuid4()),
                    "doc_id": doc_id,
                    "doc_name": filename,
                    "doc_type": "pdf",
                    "annex": annex,
                    "unit": unit,
                    "content": "\n".join(lines[:20]),  # page header info
                    "chunk_type": "text",
                    "metadata": {"page": page_num},
                }
                text_chunks.append(page_chunk)

    # Determine has_grades from column names
    grade_cols = {"calificacion_final", "eval_teorica", "eval_practica", "prom_trabajo"}
    has_grades = has_grades or bool(grade_cols.intersection(set(detected_columns)))
    has_military_ranks = has_military_ranks or "grado" in detected_columns

    schema = {
        "doc_id": doc_id,
        "doc_name": filename,
        "doc_type": "pdf",
        "detected_columns": detected_columns,
        "annex_labels": detected_annexes,
        "units": detected_units,
        "record_count": len(table_records),
        "has_grades": has_grades,
        "has_military_ranks": has_military_ranks,
    }

    return {
        "text_chunks": text_chunks,
        "table_records": table_records,
        "schema": schema,
        "raw_text": all_text,
    }


def _process_table(
    table: List[List[Optional[str]]],
    doc_id: str,
    filename: str,
    page_num: int,
    table_idx: int,
    annex: Optional[str],
    unit: Optional[str],
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """
    Process a raw table (list of lists) into structured records.
    Detects header row and maps columns.
    """
    if not table or len(table) < 2:
        return [], []

    # Find header row (first row with meaningful text)
    header_row_idx = 0
    for i, row in enumerate(table):
        non_empty = [c for c in row if c and c.strip()]
        if len(non_empty) >= 2:
            header_row_idx = i
            break

    raw_headers = table[header_row_idx]
    # Normalize headers
    normalized_headers = []
    for h in raw_headers:
        if h and h.strip():
            normalized_headers.append(normalize_column_name(h))
        else:
            normalized_headers.append(None)

    records = []
    for row_idx, row in enumerate(table[header_row_idx + 1:]):
        if not row:
            continue
        # Skip fully empty rows
        non_empty = [c for c in row if c and c.strip()]
        if not non_empty:
            continue

        row_data = {}
        for col_idx, cell in enumerate(row):
            if col_idx < len(normalized_headers) and normalized_headers[col_idx]:
                value = cell.strip() if cell else None
                row_data[normalized_headers[col_idx]] = value

        if not row_data:
            continue

        # Infer military classification
        grado = row_data.get("grado", "")
        mil_class = classify_military_grade(grado) if grado else None

        # Infer unit from row if not set at page level
        row_unit = unit or row_data.get("unidad")

        record = {
            "chunk_id": str(uuid.uuid4()),
            "doc_id": doc_id,
            "doc_name": filename,
            "doc_type": "pdf",
            "annex": annex,
            "unit": row_unit,
            "content": _row_to_text(row_data),
            "chunk_type": "row",
            "metadata": {
                "page": page_num,
                "table_idx": table_idx,
                "row_idx": row_idx,
                "military_class": mil_class,
            },
            "data": row_data,
        }
        records.append(record)

    valid_cols = [h for h in normalized_headers if h]
    return records, valid_cols


def _row_to_text(row_data: Dict[str, Any]) -> str:
    """Convert a row dict to human-readable text."""
    parts = []
    for key, value in row_data.items():
        if value:
            parts.append(f"{key}: {value}")
    return " | ".join(parts)
