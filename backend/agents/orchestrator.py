"""
LangGraph Orchestrator: coordinates all agents in a stateful graph.

Flow:
  classify_query → [rag_path | structured_path | analytics_path | hybrid] → generate_response
"""

from typing import Any, Dict, List
from langgraph.graph import StateGraph, END

from backend.models.state import AgentState
from backend.agents.query import classify_query
from backend.agents.analytics import run_analytics
from backend.agents.indexing import get_structured_records
from backend.rag.vector_store import retrieve
from backend.config import get_settings

from openai import OpenAI

SYSTEM_PROMPT = """Eres un asistente especializado en documentos militares mexicanos.
Respondes en español con precisión, citando las fuentes exactas (Anexo, Unidad, Documento).
Cuando dispongas de datos estructurados, prefieres dar números exactos.
Sé conciso pero completo."""

RESPONSE_PROMPT = """Basándote en la siguiente información, responde la consulta del usuario.

CONSULTA: {query}

INFORMACIÓN RELEVANTE:
{context}

DATOS ESTRUCTURADOS (si aplica):
{structured_data}

Responde en español de forma clara y precisa. Cita las fuentes cuando sea posible.
"""


# ─────────────────────────── NODES ────────────────────────────

def node_classify(state: AgentState) -> AgentState:
    """Classify the query type and extract filters."""
    result = classify_query(state["query"])
    return {
        **state,
        "query_type": result["query_type"],
        "query_intent": result["query_intent"],
        "filters": result["filters"],
    }


def node_rag_retrieval(state: AgentState) -> AgentState:
    """Retrieve relevant chunks from ChromaDB."""
    settings = get_settings()
    filters = state.get("filters", {})

    chunks = retrieve(
        query=state["query"],
        top_k=settings.top_k_retrieval,
        doc_ids=state.get("uploaded_doc_ids") or None,
        annex_filter=filters.get("annexes"),
        exclude_annexes=filters.get("exclude_annexes"),
    )
    return {**state, "retrieved_chunks": chunks}


def node_structured_query(state: AgentState) -> AgentState:
    """Fetch filtered structured records from SQLite."""
    filters = state.get("filters", {})
    records = get_structured_records(
        doc_ids=state.get("uploaded_doc_ids") or None,
        annexes=filters.get("annexes"),
        exclude_annexes=filters.get("exclude_annexes"),
        military_classes=filters.get("military_classes"),
        units=filters.get("units"),
    )
    return {**state, "structured_records": records}


def node_analytics(state: AgentState) -> AgentState:
    """Run analytics on structured records."""
    # First fetch records
    filters = state.get("filters", {})
    records = get_structured_records(
        doc_ids=state.get("uploaded_doc_ids") or None,
        annexes=filters.get("annexes"),
        exclude_annexes=filters.get("exclude_annexes"),
        military_classes=filters.get("military_classes"),
        units=filters.get("units"),
    )

    analytics_result = run_analytics(
        query_intent=state.get("query_intent", "count_total"),
        filters=filters,
        records=records,
    )
    return {**state, "structured_records": records, "analytics_result": analytics_result}


def node_generate_response(state: AgentState) -> AgentState:
    """Use GPT-4o-mini to generate the final response."""
    settings = get_settings()
    client = OpenAI(api_key=settings.openai_api_key)

    # Build context from retrieved chunks
    chunks = state.get("retrieved_chunks", [])
    context_parts = []
    sources = set()
    for c in chunks[:8]:  # Limit to top 8 chunks
        doc_name = c.get("doc_name", "")
        annex = c.get("annex", "")
        content = c.get("content", "")
        label = f"[{doc_name} / Anexo {annex}]" if annex else f"[{doc_name}]"
        context_parts.append(f"{label}\n{content}")
        if doc_name:
            sources.add(doc_name)

    context = "\n\n---\n\n".join(context_parts) if context_parts else "Sin contexto RAG recuperado."

    # Build structured data summary
    analytics = state.get("analytics_result")
    structured_records = state.get("structured_records", [])
    if analytics:
        structured_data = analytics.get("summary", "")
    elif structured_records:
        # Brief summary
        structured_data = f"Se encontraron {len(structured_records)} registros estructurados."
    else:
        structured_data = "Sin datos estructurados."

    # If analytics already has a complete summary and it's purely structured, use it directly
    query_type = state.get("query_type", "rag")
    if query_type == "analytics" and analytics and analytics.get("summary"):
        # Still pass through Claude for nicer formatting
        context = ""

    prompt = RESPONSE_PROMPT.format(
        query=state["query"],
        context=context,
        structured_data=structured_data,
    )

    try:
        response = client.chat.completions.create(
            model=settings.model_name,
            max_tokens=1024,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
        )
        answer = response.choices[0].message.content.strip()
    except Exception as e:
        answer = f"Error al generar respuesta: {str(e)}"
        if analytics:
            answer = analytics.get("summary", answer)

    return {
        **state,
        "response": answer,
        "sources": list(sources),
        "error": None,
    }


# ─────────────────────── ROUTING ──────────────────────────────

def route_after_classify(state: AgentState) -> str:
    qt = state.get("query_type", "rag")
    if qt == "analytics":
        return "analytics"
    elif qt == "structured":
        return "structured_query"
    elif qt == "hybrid":
        return "rag_retrieval"  # will also run structured
    else:
        return "rag_retrieval"


def route_after_rag(state: AgentState) -> str:
    """For hybrid queries, also run structured query."""
    if state.get("query_type") == "hybrid":
        return "structured_query"
    return "generate_response"


# ─────────────────────── GRAPH BUILD ──────────────────────────

def build_graph():
    graph = StateGraph(AgentState)

    graph.add_node("classify_query", node_classify)
    graph.add_node("rag_retrieval", node_rag_retrieval)
    graph.add_node("structured_query", node_structured_query)
    graph.add_node("analytics", node_analytics)
    graph.add_node("generate_response", node_generate_response)

    graph.set_entry_point("classify_query")

    graph.add_conditional_edges(
        "classify_query",
        route_after_classify,
        {
            "rag_retrieval": "rag_retrieval",
            "structured_query": "structured_query",
            "analytics": "analytics",
        },
    )

    graph.add_conditional_edges(
        "rag_retrieval",
        route_after_rag,
        {
            "structured_query": "structured_query",
            "generate_response": "generate_response",
        },
    )

    graph.add_edge("structured_query", "generate_response")
    graph.add_edge("analytics", "generate_response")
    graph.add_edge("generate_response", END)

    return graph.compile()


# Singleton graph instance
_graph = None

def get_graph():
    global _graph
    if _graph is None:
        _graph = build_graph()
    return _graph
