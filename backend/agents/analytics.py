"""
Analytics Agent: operates on structured (tabular) data.
Executes counts, filters, aggregations, grade analysis.
"""

import json
from typing import Dict, Any, List, Optional
import pandas as pd

from backend.agents.indexing import get_structured_records
from backend.utils.military import classify_military_grade


def run_analytics(
    query_intent: str,
    filters: Dict[str, Any],
    records: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Main analytics dispatcher. Takes intent + filters + pre-fetched records.
    Returns a dict with the result and a human-readable summary.
    """
    if not records:
        return {"summary": "No se encontraron registros con los filtros especificados.", "data": []}

    # Build dataframe
    rows = []
    for r in records:
        row = dict(r.get("data") or {})
        row["_doc_name"] = r.get("doc_name", "")
        row["_annex"] = r.get("annex", "")
        row["_unit"] = r.get("unit", "")
        row["_military_class"] = r.get("military_class", "")
        rows.append(row)

    df = pd.DataFrame(rows)

    intent = query_intent.lower()

    if "count_by_class" in intent or "conteo_clase" in intent:
        return _count_by_military_class(df)
    elif "count_by_unit" in intent or "conteo_unidad" in intent:
        return _count_by_unit(df)
    elif "count_by_annex" in intent or "conteo_anexo" in intent:
        return _count_by_annex(df)
    elif "grades" in intent or "calificaciones" in intent:
        return _analyze_grades(df, filters)
    elif "search_name" in intent or "buscar_nombre" in intent:
        return _search_by_name(df, filters.get("name", ""))
    elif "count_total" in intent or "total" in intent:
        return {"summary": f"Total de registros: {len(df)}", "data": [], "count": len(df)}
    elif "min_participation" in intent:
        return _find_min_participation(df)
    elif "cross_doc" in intent or "cruce" in intent:
        return _cross_document_analysis(df)
    else:
        # Generic: return summary stats
        return _generic_summary(df)


def _count_by_military_class(df: pd.DataFrame) -> Dict[str, Any]:
    if "_military_class" not in df.columns:
        return {"summary": "No se detectó columna de grado militar.", "data": []}

    counts = df["_military_class"].value_counts().to_dict()
    lines = [f"- {cls}: {cnt} personas" for cls, cnt in sorted(counts.items())]
    summary = f"Distribución por clasificación militar:\n" + "\n".join(lines)
    summary += f"\n\nTotal: {len(df)} personas"
    return {"summary": summary, "data": counts, "count": len(df)}


def _count_by_unit(df: pd.DataFrame) -> Dict[str, Any]:
    if "_unit" not in df.columns:
        return {"summary": "No se detectó columna de unidad.", "data": []}

    counts = df["_unit"].value_counts().to_dict()
    lines = [f"- {unit or 'Sin unidad'}: {cnt}" for unit, cnt in sorted(counts.items())]
    summary = "Distribución por unidad:\n" + "\n".join(lines)
    return {"summary": summary, "data": counts, "count": len(df)}


def _count_by_annex(df: pd.DataFrame) -> Dict[str, Any]:
    if "_annex" not in df.columns:
        return {"summary": "No se detectó columna de anexo.", "data": []}

    counts = df["_annex"].value_counts().to_dict()
    lines = [f"- Anexo {annex or 'Sin_Anexo'}: {cnt} personas" for annex, cnt in sorted(counts.items())]
    summary = "Distribución por Anexo:\n" + "\n".join(lines)
    return {"summary": summary, "data": counts, "count": len(df)}


def _analyze_grades(df: pd.DataFrame, filters: Dict[str, Any]) -> Dict[str, Any]:
    grade_col = None
    for col in ["calificacion_final", "calif_final", "nota_final"]:
        if col in df.columns:
            grade_col = col
            break

    if not grade_col:
        return {"summary": "No se encontró columna de calificación final.", "data": []}

    df[grade_col] = pd.to_numeric(df[grade_col].astype(str).str.replace(",", "."), errors="coerce")
    df_valid = df.dropna(subset=[grade_col])

    threshold_high = filters.get("grade_above", 90)
    threshold_low = filters.get("grade_below", 60)

    above = df_valid[df_valid[grade_col] >= threshold_high]
    below = df_valid[df_valid[grade_col] < threshold_low]
    passing = df_valid[df_valid[grade_col] >= 70]

    summary_parts = [
        f"Análisis de calificaciones ({len(df_valid)} alumnos):",
        f"- Media: {df_valid[grade_col].mean():.2f}",
        f"- Moda: {df_valid[grade_col].mode().iloc[0] if not df_valid[grade_col].mode().empty else 'N/A':.2f}",
        f"- Desv. estándar: {df_valid[grade_col].std():.2f}",
        f"- Calificación máxima: {df_valid[grade_col].max():.2f}",
        f"- Calificación mínima: {df_valid[grade_col].min():.2f}",
        f"- Alumnos ≥ {threshold_high}: {len(above)}",
        f"- Alumnos < {threshold_low}: {len(below)}",
        f"- Aprobados (≥70): {len(passing)} / {len(df_valid)}",
    ]

    if len(above) > 0 and "nombre" in df.columns:
        top_names = above.nlargest(5, grade_col)[["nombre", grade_col]].to_dict("records")
        summary_parts.append(f"\nTop alumnos (≥{threshold_high}):")
        for row in top_names:
            summary_parts.append(f"  • {row.get('nombre', 'N/A')}: {row[grade_col]:.1f}")

    return {
        "summary": "\n".join(summary_parts),
        "data": {
            "mean": float(df_valid[grade_col].mean()),
            "std": float(df_valid[grade_col].std()),
            "max": float(df_valid[grade_col].max()),
            "min": float(df_valid[grade_col].min()),
            "above_threshold": len(above),
            "below_threshold": len(below),
            "passing": len(passing),
        },
    }


def _search_by_name(df: pd.DataFrame, name_query: str) -> Dict[str, Any]:
    if not name_query:
        return {"summary": "No se especificó nombre a buscar.", "data": []}

    name_col = None
    for col in ["nombre", "name", "nombre_completo"]:
        if col in df.columns:
            name_col = col
            break

    if not name_col:
        return {"summary": "No se encontró columna de nombre.", "data": []}

    mask = df[name_col].astype(str).str.lower().str.contains(name_query.lower(), na=False)
    found = df[mask]

    if found.empty:
        return {"summary": f"No se encontró '{name_query}' en los registros.", "data": []}

    results = []
    for _, row in found.iterrows():
        r = {k: v for k, v in row.to_dict().items() if not k.startswith("_")}
        r["_doc_name"] = row.get("_doc_name", "")
        r["_annex"] = row.get("_annex", "")
        results.append(r)

    lines = [f"• {r.get('nombre', 'N/A')} - {r.get('grado', r.get('empleo', 'N/A'))} - Anexo: {r.get('_annex', 'N/A')}" for r in results]
    summary = f"Se encontraron {len(results)} resultado(s) para '{name_query}':\n" + "\n".join(lines)
    return {"summary": summary, "data": results}


def _find_min_participation(df: pd.DataFrame) -> Dict[str, Any]:
    prom_col = None
    for col in ["prom_trabajo", "prom_trab", "participacion"]:
        if col in df.columns:
            prom_col = col
            break

    if not prom_col:
        return {"summary": "No se encontró columna de participación/trabajo.", "data": []}

    df[prom_col] = pd.to_numeric(df[prom_col].astype(str).str.replace(",", "."), errors="coerce")
    min_val = df[prom_col].min()
    min_rows = df[df[prom_col] == min_val]

    lines = []
    for _, row in min_rows.iterrows():
        lines.append(f"• {row.get('nombre', 'N/A')}: {min_val}")

    summary = f"Menor participación (valor: {min_val}):\n" + "\n".join(lines)
    return {"summary": summary, "data": min_rows.to_dict("records")}


def _cross_document_analysis(df: pd.DataFrame) -> Dict[str, Any]:
    docs = df["_doc_name"].unique().tolist()
    counts_by_doc = df.groupby("_doc_name").size().to_dict()
    lines = [f"- {doc}: {cnt} registros" for doc, cnt in counts_by_doc.items()]
    summary = f"Análisis cruzado ({len(docs)} documentos):\n" + "\n".join(lines)
    summary += f"\n\nTotal global: {len(df)} registros"
    return {"summary": summary, "data": counts_by_doc}


def _generic_summary(df: pd.DataFrame) -> Dict[str, Any]:
    n = len(df)
    cols = [c for c in df.columns if not c.startswith("_")]
    summary = f"Se encontraron {n} registros con columnas: {', '.join(cols[:8])}"
    return {"summary": summary, "data": [], "count": n}
