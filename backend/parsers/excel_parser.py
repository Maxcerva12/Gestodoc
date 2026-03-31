"""
Excel Parser using pandas + openpyxl.
Handles multi-sheet workbooks, detects headers dynamically.
"""

import uuid
from pathlib import Path
from typing import List, Dict, Any, Optional
import pandas as pd

from backend.utils.military import (
    detect_annex_label, normalize_column_name,
    classify_military_grade, detect_unit_from_text
)


def parse_excel(filepath: str, doc_id: str, filename: str) -> Dict[str, Any]:
    filepath = Path(filepath)
    text_chunks: List[Dict[str, Any]] = []
    table_records: List[Dict[str, Any]] = []
    detected_annexes: List[str] = []
    detected_units: List[str] = []
    detected_columns: List[str] = []
    has_grades = False
    has_military_ranks = False

    xl = pd.ExcelFile(filepath)
    for sheet_name in xl.sheet_names:
        df = pd.read_excel(filepath, sheet_name=sheet_name, header=None)

        # Detect annex from sheet name
        annex = detect_annex_label(sheet_name) or detect_annex_label(str(df.iloc[0].tolist()))
        if annex and annex not in detected_annexes:
            detected_annexes.append(annex)

        # Find header row
        header_idx = _find_header_row(df)
        if header_idx is None:
            continue

        headers_raw = df.iloc[header_idx].tolist()
        normalized_headers = [normalize_column_name(str(h)) if pd.notna(h) and str(h).strip() else None for h in headers_raw]

        for col in normalized_headers:
            if col and col not in detected_columns:
                detected_columns.append(col)

        # Check for grade/grade-related columns
        has_grades = has_grades or any(c in ["calificacion_final", "eval_teorica", "eval_practica"] for c in normalized_headers if c)
        has_military_ranks = has_military_ranks or "grado" in (c or "" for c in normalized_headers)

        # Detect unit from surrounding context rows
        context_text = " ".join(str(v) for v in df.iloc[max(0, header_idx-3):header_idx].values.flatten() if pd.notna(v))
        unit = detect_unit_from_text(context_text)
        if unit and unit not in detected_units:
            detected_units.append(unit)

        # Process data rows
        for row_idx in range(header_idx + 1, len(df)):
            row = df.iloc[row_idx]
            if row.isna().all():
                continue

            row_data = {}
            for col_idx, col_name in enumerate(normalized_headers):
                if col_name and col_idx < len(row):
                    val = row.iloc[col_idx]
                    if pd.notna(val):
                        row_data[col_name] = str(val).strip()
                    else:
                        row_data[col_name] = None

            if not any(v for v in row_data.values()):
                continue

            grado = row_data.get("grado", "")
            mil_class = classify_military_grade(grado) if grado else None
            row_unit = unit or row_data.get("unidad")

            record = {
                "chunk_id": str(uuid.uuid4()),
                "doc_id": doc_id,
                "doc_name": filename,
                "doc_type": "xlsx",
                "annex": annex,
                "unit": row_unit,
                "content": _row_to_text(row_data),
                "chunk_type": "row",
                "metadata": {
                    "sheet": sheet_name,
                    "row_idx": row_idx,
                    "military_class": mil_class,
                },
                "data": row_data,
            }
            table_records.append(record)

        # Also store full sheet as a text chunk for RAG
        text_rep = df.iloc[header_idx:].to_string(index=False, na_rep="")
        text_chunks.append({
            "chunk_id": str(uuid.uuid4()),
            "doc_id": doc_id,
            "doc_name": filename,
            "doc_type": "xlsx",
            "annex": annex,
            "unit": unit,
            "content": f"Hoja: {sheet_name}\n{text_rep[:2000]}",
            "chunk_type": "table",
            "metadata": {"sheet": sheet_name},
        })

    grade_cols = {"calificacion_final", "eval_teorica", "eval_practica", "prom_trabajo"}
    has_grades = has_grades or bool(grade_cols.intersection(set(detected_columns)))

    schema = {
        "doc_id": doc_id,
        "doc_name": filename,
        "doc_type": "xlsx",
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
        "raw_text": "",
    }


def _find_header_row(df: pd.DataFrame) -> Optional[int]:
    """Find the row index that contains column headers."""
    header_keywords = {"no", "grado", "nombre", "unidad", "firma", "empleo", "calificacion", "calif"}
    for i in range(min(10, len(df))):
        row_vals = [str(v).lower().strip() for v in df.iloc[i].tolist() if pd.notna(v) and str(v).strip()]
        if any(any(kw in v for kw in header_keywords) for v in row_vals):
            return i
    # Fall back to first row with >= 3 non-empty cells
    for i in range(min(10, len(df))):
        non_empty = sum(1 for v in df.iloc[i].tolist() if pd.notna(v) and str(v).strip())
        if non_empty >= 3:
            return i
    return 0


def _row_to_text(row_data: Dict[str, Any]) -> str:
    return " | ".join(f"{k}: {v}" for k, v in row_data.items() if v)
