"""
FastAPI main application.
Endpoints:
  POST /upload         - Upload and process a document
  POST /chat           - Send a query
  GET  /documents      - List all documents
  DELETE /documents/{id} - Remove a document
  WS /ws/{session_id} - WebSocket chat
"""

import os
import json
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, UploadFile, File, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware

from backend.config import get_settings, ensure_dirs
from backend.models.schemas import (
    UploadResponse, ChatRequest, ChatResponse, DocumentListResponse
)
from backend.agents.ingestion import ingest_document
from backend.agents.structural import analyze_schema
from backend.agents.indexing import index_document, get_all_documents
from backend.agents.orchestrator import get_graph
from backend.models.state import AgentState

app = FastAPI(title="Military RAG Chat", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.on_event("startup")
async def startup():
    ensure_dirs()


# ───────────────────── DOCUMENT UPLOAD ─────────────────────

@app.post("/upload", response_model=UploadResponse)
async def upload_document(file: UploadFile = File(...)):
    """Upload and process a document (PDF, XLSX, XLS, DOCX, CSV)."""
    settings = get_settings()
    if not settings.anthropic_api_key:
        raise HTTPException(status_code=500, detail="ANTHROPIC_API_KEY not configured")

    try:
        content = await file.read()
        if len(content) > 50 * 1024 * 1024:  # 50MB limit
            raise HTTPException(status_code=413, detail="File too large (max 50MB)")

        # 1. Ingest (parse)
        parsed = ingest_document(content, file.filename)

        # 2. Structural analysis
        enhanced_schema = analyze_schema(parsed)

        # 3. Index (ChromaDB + SQLite)
        index_result = index_document(parsed, enhanced_schema)

        schema = parsed["schema"]
        return UploadResponse(
            doc_id=parsed["doc_id"],
            filename=file.filename,
            doc_type=parsed["file_type"],
            record_count=schema["record_count"],
            detected_columns=schema["detected_columns"],
            annex_labels=schema["annex_labels"],
            units=schema["units"],
            message=f"Documento procesado: {index_result['chunks_indexed']} chunks indexados, {index_result['records_stored']} registros almacenados.",
        )

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error procesando documento: {str(e)}")


# ───────────────────── CHAT ─────────────────────

@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """Process a user query using the LangGraph multi-agent pipeline."""
    settings = get_settings()
    if not settings.anthropic_api_key:
        raise HTTPException(status_code=500, detail="ANTHROPIC_API_KEY not configured")

    graph = get_graph()

    initial_state: AgentState = {
        "session_id": request.session_id,
        "query": request.query,
        "uploaded_doc_ids": request.doc_ids or [],
        "query_type": "",
        "query_intent": "",
        "filters": {},
        "retrieved_chunks": [],
        "structured_records": [],
        "analytics_result": None,
        "known_schemas": [],
        "response": "",
        "error": None,
        "sources": [],
    }

    try:
        final_state = graph.invoke(initial_state)
        return ChatResponse(
            session_id=request.session_id,
            query=request.query,
            response=final_state.get("response", "Sin respuesta"),
            query_type=final_state.get("query_type", "rag"),
            sources=final_state.get("sources", []),
            error=final_state.get("error"),
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ───────────────────── DOCUMENTS ─────────────────────

@app.get("/documents", response_model=DocumentListResponse)
async def list_documents():
    docs = get_all_documents()
    return DocumentListResponse(documents=docs, total=len(docs))


@app.delete("/documents/{doc_id}")
async def delete_document(doc_id: str):
    from backend.rag.vector_store import delete_doc_chunks
    from backend.agents.indexing import _get_session
    from backend.agents.indexing import DocumentMeta, StructuredRecord

    delete_doc_chunks(doc_id)
    session = _get_session()
    try:
        session.query(StructuredRecord).filter_by(doc_id=doc_id).delete()
        session.query(DocumentMeta).filter_by(doc_id=doc_id).delete()
        session.commit()
    finally:
        session.close()

    return {"message": f"Documento {doc_id} eliminado"}


# ───────────────────── WEBSOCKET ─────────────────────

@app.websocket("/ws/{session_id}")
async def websocket_endpoint(websocket: WebSocket, session_id: str):
    await websocket.accept()
    graph = get_graph()

    try:
        while True:
            data = await websocket.receive_text()
            payload = json.loads(data)
            query = payload.get("query", "")
            doc_ids = payload.get("doc_ids", [])

            await websocket.send_json({"type": "status", "message": "Procesando consulta..."})

            initial_state: AgentState = {
                "session_id": session_id,
                "query": query,
                "uploaded_doc_ids": doc_ids,
                "query_type": "",
                "query_intent": "",
                "filters": {},
                "retrieved_chunks": [],
                "structured_records": [],
                "analytics_result": None,
                "known_schemas": [],
                "response": "",
                "error": None,
                "sources": [],
            }

            try:
                final_state = graph.invoke(initial_state)
                await websocket.send_json({
                    "type": "response",
                    "response": final_state.get("response", ""),
                    "query_type": final_state.get("query_type", ""),
                    "sources": final_state.get("sources", []),
                })
            except Exception as e:
                await websocket.send_json({"type": "error", "message": str(e)})

    except WebSocketDisconnect:
        pass


# ───────────────────── STATIC ─────────────────────

@app.get("/", response_class=HTMLResponse)
async def root():
    frontend_path = Path(__file__).parent.parent / "frontend" / "index.html"
    if frontend_path.exists():
        return FileResponse(str(frontend_path))
    return HTMLResponse("<h1>Military RAG API</h1><p>See /docs</p>")
