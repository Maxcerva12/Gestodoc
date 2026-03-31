"""
Query Classification Agent: uses GPT-4o-mini to classify the intent of a user query
and extract filters (annex, unit, military class, name, grade thresholds).
"""

import json
import re
from typing import Dict, Any, List

from openai import OpenAI

from backend.config import get_settings


CLASSIFICATION_PROMPT = """Eres un clasificador de consultas para un sistema RAG sobre documentos militares.

Analiza la siguiente consulta y devuelve un JSON con:
- query_type: "rag" | "structured" | "analytics" | "hybrid"
  * "rag": preguntas abiertas sobre contenido, contexto, explicaciones
  * "structured": filtros exactos sobre datos tabulares (buscar por nombre, unidad, anexo)
  * "analytics": conteos, estadísticas, mínimos, máximos, distribuciones
  * "hybrid": combinación de RAG + datos estructurados
- query_intent: una de estas etiquetas:
  * count_by_class, count_by_unit, count_by_annex, count_total
  * search_name, grades, min_participation, cross_doc
  * general_info, filter_by_annex, filter_by_unit
- filters: objeto con cualquiera de:
  * annexes: lista de letras de anexos a incluir (ej: ["A"])
  * exclude_annexes: lista de anexos a excluir (ej: ["B","C","D","E","F"])
  * military_classes: lista de ["General","Jefe","Oficial","Tropa"]
  * units: lista de nombres de unidades
  * name: nombre o apellido a buscar
  * grade_above: número umbral superior
  * grade_below: número umbral inferior

Consulta: {query}

Responde SOLO con JSON válido, sin markdown.
"""


def classify_query(query: str, available_schemas: List[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Use GPT-4o-mini to classify query intent and extract filters."""
    settings = get_settings()
    client = OpenAI(api_key=settings.openai_api_key)

    prompt = CLASSIFICATION_PROMPT.format(query=query)

    try:
        response = client.chat.completions.create(
            model=settings.model_name,
            max_tokens=512,
            messages=[{"role": "user", "content": prompt}],
        )
        raw = response.choices[0].message.content.strip()
        # Strip any accidental markdown
        raw = re.sub(r"```json|```", "", raw).strip()
        result = json.loads(raw)
        return {
            "query_type": result.get("query_type", "rag"),
            "query_intent": result.get("query_intent", "general_info"),
            "filters": result.get("filters", {}),
        }
    except Exception as e:
        # Fallback: simple keyword classification
        return _fallback_classify(query)


def _fallback_classify(query: str) -> Dict[str, Any]:
    """Rule-based fallback classifier."""
    q = query.lower()

    analytics_keywords = ["cuántos", "cuantos", "total", "conteo", "distribución", "porcentaje", "calificaciones", "promedio", "media", "mínimo", "máximo", "cuántas", "cuantas"]
    structured_keywords = ["busca", "encuentra", "nombre", "apellido", "anexo", "unidad"]
    grade_keywords = ["calificación", "calificaciones", "nota", "reprobados", "aprobados"]

    filters: Dict[str, Any] = {}

    # Detect exclude annexes
    if "excepto" in q or "sin anexo" in q or "solo anexo a" in q:
        filters["exclude_annexes"] = ["B", "C", "D", "E", "F"]

    # Detect military class filter
    for cls in ["general", "jefe", "oficial", "tropa"]:
        if cls in q:
            filters.setdefault("military_classes", []).append(cls.capitalize())

    if any(k in q for k in grade_keywords):
        return {"query_type": "analytics", "query_intent": "grades", "filters": filters}

    if any(k in q for k in analytics_keywords):
        if "unidad" in q or "dependencia" in q:
            intent = "count_by_unit"
        elif "anexo" in q:
            intent = "count_by_annex"
        elif any(c in q for c in ["general", "jefe", "oficial", "tropa"]):
            intent = "count_by_class"
        else:
            intent = "count_total"
        return {"query_type": "analytics", "query_intent": intent, "filters": filters}

    if any(k in q for k in structured_keywords):
        return {"query_type": "structured", "query_intent": "search_name", "filters": filters}

    return {"query_type": "rag", "query_intent": "general_info", "filters": filters}
