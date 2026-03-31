"""
ChromaDB vector store integration.
Uses sentence-transformers for multilingual embeddings (Spanish/English).
"""

import hashlib
import uuid
from typing import List, Dict, Any, Optional
import chromadb
from chromadb.config import Settings as ChromaSettings
from sentence_transformers import SentenceTransformer
import numpy as np

from backend.config import get_settings

_model: Optional[SentenceTransformer] = None
_client: Optional[chromadb.PersistentClient] = None
_collection: Optional[chromadb.Collection] = None


def _get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        settings = get_settings()
        _model = SentenceTransformer(settings.embedding_model)
    return _model


def _get_collection() -> chromadb.Collection:
    global _client, _collection
    if _collection is None:
        settings = get_settings()
        _client = chromadb.PersistentClient(
            path=settings.chroma_persist_dir,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        _collection = _client.get_or_create_collection(
            name="documents",
            metadata={"hnsw:space": "cosine"},
        )
    return _collection


def embed_texts(texts: List[str]) -> List[List[float]]:
    """Generate embeddings for a list of texts."""
    model = _get_model()
    embeddings = model.encode(texts, batch_size=32, show_progress_bar=False)
    return embeddings.tolist()


def index_chunks(chunks: List[Dict[str, Any]]) -> int:
    """
    Index a list of chunks into ChromaDB.
    Returns number of chunks indexed.
    """
    if not chunks:
        return 0

    collection = _get_collection()
    texts = [c["content"] for c in chunks]
    embeddings = embed_texts(texts)

    ids = []
    metadatas = []
    documents = []

    for chunk, emb in zip(chunks, embeddings):
        chunk_id = chunk.get("chunk_id") or str(uuid.uuid4())
        ids.append(chunk_id)
        documents.append(chunk["content"])

        meta = {
            "doc_id": chunk.get("doc_id", ""),
            "doc_name": chunk.get("doc_name", ""),
            "doc_type": chunk.get("doc_type", ""),
            "chunk_type": chunk.get("chunk_type", "text"),
            "annex": chunk.get("annex") or "",
            "unit": chunk.get("unit") or "",
            "military_class": chunk.get("metadata", {}).get("military_class") or "",
        }
        metadatas.append(meta)

    # Upsert in batches
    batch_size = 100
    for i in range(0, len(ids), batch_size):
        collection.upsert(
            ids=ids[i:i+batch_size],
            embeddings=embeddings[i:i+batch_size],
            documents=documents[i:i+batch_size],
            metadatas=metadatas[i:i+batch_size],
        )

    return len(ids)


def retrieve(
    query: str,
    top_k: int = 10,
    doc_ids: Optional[List[str]] = None,
    annex_filter: Optional[List[str]] = None,
    exclude_annexes: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    """
    Retrieve top-k relevant chunks for a query.
    Supports filtering by doc_id and annex.
    """
    collection = _get_collection()
    query_embedding = embed_texts([query])[0]

    where: Dict[str, Any] = {}
    conditions = []

    if doc_ids:
        conditions.append({"doc_id": {"$in": doc_ids}})
    if annex_filter:
        conditions.append({"annex": {"$in": annex_filter}})
    if exclude_annexes:
        conditions.append({"annex": {"$nin": exclude_annexes}})

    if len(conditions) == 1:
        where = conditions[0]
    elif len(conditions) > 1:
        where = {"$and": conditions}

    kwargs = {
        "query_embeddings": [query_embedding],
        "n_results": min(top_k, collection.count() or 1),
        "include": ["documents", "metadatas", "distances"],
    }
    if where:
        kwargs["where"] = where

    try:
        results = collection.query(**kwargs)
    except Exception:
        # Fallback without filter if no matches
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, collection.count() or 1),
            include=["documents", "metadatas", "distances"],
        )

    chunks = []
    if results and results.get("documents"):
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            chunks.append({
                "content": doc,
                "score": 1 - dist,
                **meta,
            })

    return chunks


def delete_doc_chunks(doc_id: str) -> None:
    """Remove all chunks for a given doc_id."""
    collection = _get_collection()
    collection.delete(where={"doc_id": doc_id})


def get_collection_count() -> int:
    return _get_collection().count()
