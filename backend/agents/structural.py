"""
Structural Agent: analyzes parsed documents and builds a rich schema
with column types, relationships, and detected patterns.
"""

from typing import Dict, Any, List
from backend.utils.military import classify_military_grade


def analyze_schema(parsed_result: Dict[str, Any]) -> Dict[str, Any]:
    """
    Enhance the basic schema with:
    - Column type inference
    - Military classification distribution
    - Detected annexes with record counts
    - Cross-document linking hints
    """
    schema = parsed_result.get("schema", {})
    records = parsed_result.get("table_records", [])

    # Count by annex
    annex_counts: Dict[str, int] = {}
    unit_counts: Dict[str, int] = {}
    mil_class_counts: Dict[str, int] = {}
    column_samples: Dict[str, List[str]] = {}

    for r in records:
        annex = r.get("annex") or "Sin_Anexo"
        annex_counts[annex] = annex_counts.get(annex, 0) + 1

        unit = r.get("unit") or "Sin_Unidad"
        unit_counts[unit] = unit_counts.get(unit, 0) + 1

        mil_class = r.get("metadata", {}).get("military_class") or "Desconocido"
        mil_class_counts[mil_class] = mil_class_counts.get(mil_class, 0) + 1

        # Sample column values
        for col, val in (r.get("data") or {}).items():
            if val:
                if col not in column_samples:
                    column_samples[col] = []
                if len(column_samples[col]) < 3:
                    column_samples[col].append(str(val))

    # Infer column types
    column_types: Dict[str, str] = {}
    for col, samples in column_samples.items():
        column_types[col] = _infer_column_type(col, samples)

    enhanced_schema = {
        **schema,
        "annex_counts": annex_counts,
        "unit_counts": unit_counts,
        "military_class_distribution": mil_class_counts,
        "column_types": column_types,
        "column_samples": column_samples,
    }

    return enhanced_schema


def _infer_column_type(col_name: str, samples: List[str]) -> str:
    """Infer data type from column name and sample values."""
    numeric_cols = {
        "no", "calificacion_final", "eval_teorica", "eval_practica",
        "prom_trabajo", "no_lista"
    }
    text_cols = {"nombre", "grado", "empleo", "unidad", "firma"}
    grade_cols = {"calificacion_final", "eval_teorica", "eval_practica", "prom_trabajo"}

    if col_name in numeric_cols or col_name in grade_cols:
        # Verify with samples
        try:
            for s in samples:
                float(s.replace(",", "."))
            return "numeric"
        except (ValueError, AttributeError):
            pass

    if col_name in text_cols:
        return "text"

    # Detect from samples
    if samples:
        numeric_count = 0
        for s in samples:
            try:
                float(str(s).replace(",", "."))
                numeric_count += 1
            except (ValueError, AttributeError):
                pass
        if numeric_count == len(samples):
            return "numeric"

    return "text"


def build_table_from_records(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Convert raw records to clean dicts suitable for analytics."""
    cleaned = []
    for r in records:
        row = dict(r.get("data") or {})
        row["_doc_id"] = r.get("doc_id", "")
        row["_doc_name"] = r.get("doc_name", "")
        row["_annex"] = r.get("annex", "")
        row["_unit"] = r.get("unit", "")
        row["_military_class"] = r.get("metadata", {}).get("military_class", "")
        cleaned.append(row)
    return cleaned
