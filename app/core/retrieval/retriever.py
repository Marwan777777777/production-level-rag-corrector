"""
retriever.py — Qdrant interface layer.

Responsibilities:
  • init_qdrant_collection — idempotent collection bootstrap
  • search — dense vector search with optional metadata filters
  • upsert_chunks — bulk upsert of child chunks
  • get_qdrant_client — singleton client accessor

Uses async-compatible thread executor for Qdrant's synchronous SDK.
"""
import asyncio
import logging
import uuid
from functools import lru_cache
from typing import List, Optional

from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels
from tenacity import AsyncRetrying, stop_after_attempt, wait_exponential

from app.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()


# ── Singleton client ──────────────────────────────────────────────────────────
@lru_cache(maxsize=1)
def get_qdrant_client() -> QdrantClient:
    return QdrantClient(
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key or None,
        timeout=30,
    )


# ── Collection bootstrap ──────────────────────────────────────────────────────
async def init_qdrant_collection(collection_name: str, vector_size: int) -> None:
    """Create collection if it doesn't exist. Safe to call on every startup."""
    client = get_qdrant_client()
    loop = asyncio.get_running_loop()

    def _init():
        existing = {c.name for c in client.get_collections().collections}
        if collection_name in existing:
            logger.info(
                "Qdrant collection '%s' already exists — skipping create",
                collection_name,
            )
            return

        client.create_collection(
            collection_name=collection_name,
            vectors_config=qmodels.VectorParams(
                size=vector_size,
                distance=qmodels.Distance.COSINE,
            ),
            optimizers_config=qmodels.OptimizersConfigDiff(
                indexing_threshold=10_000,
            ),
            hnsw_config=qmodels.HnswConfigDiff(
                m=16,
                ef_construct=100,
                full_scan_threshold=1_000,
            ),
        )

        # Payload indexes for fast metadata filtering
        keyword_fields = ("source", "ingest_id", "parent_id", "level", "title")
        for field in keyword_fields:
            client.create_payload_index(
                collection_name=collection_name,
                field_name=field,
                field_schema=qmodels.PayloadSchemaType.KEYWORD,
            )

        # Date field as text (ISO string) — filter by range in future
        client.create_payload_index(
            collection_name=collection_name,
            field_name="document_date",
            field_schema=qmodels.PayloadSchemaType.KEYWORD,
        )

        logger.info(
            "Qdrant collection '%s' created (dim=%d)", collection_name, vector_size
        )

    await loop.run_in_executor(None, _init)


# ── Search ────────────────────────────────────────────────────────────────────
async def search(
    query_vector: List[float],
    collection: str,
    top_k: int = None,
    score_threshold: float = None,
    filter_source: Optional[str] = None,
) -> List[dict]:
    """
    Dense vector search. Returns list of dicts with keys:
      id, text, score, source, title, parent_id, ingest_id,
      parent_text, chunk_index, level, document_date
    """
    top_k = top_k or settings.top_k_retrieval
    score_threshold = (
        score_threshold if score_threshold is not None
        else settings.relevance_threshold
    )

    client = get_qdrant_client()
    loop = asyncio.get_running_loop()

    query_filter = None
    if filter_source:
        query_filter = qmodels.Filter(
            must=[
                qmodels.FieldCondition(
                    key="source",
                    match=qmodels.MatchValue(value=filter_source),
                )
            ]
        )

    async for attempt in AsyncRetrying(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=5),
        reraise=True,
    ):
        with attempt:
            results = await loop.run_in_executor(
                None,
                lambda: client.search(
                    collection_name=collection,
                    query_vector=query_vector,
                    limit=top_k,
                    score_threshold=score_threshold,
                    query_filter=query_filter,
                    with_payload=True,
                ),
            )

    return [
        {
            "id": str(r.id),
            "text": r.payload.get("text", ""),
            "score": r.score,
            "source": r.payload.get("source", ""),
            "title": r.payload.get("title", ""),
            "document_date": r.payload.get("document_date", ""),
            "parent_id": r.payload.get("parent_id", ""),
            "ingest_id": r.payload.get("ingest_id", ""),
            "parent_text": r.payload.get("parent_text", ""),
            "chunk_index": r.payload.get("chunk_index", 0),
            "level": r.payload.get("level", "child"),
        }
        for r in results
    ]


# ── Upsert ────────────────────────────────────────────────────────────────────
async def upsert_chunks(chunks: List[dict], collection: str) -> None:
    """
    Bulk upsert child chunks into Qdrant.
    Each chunk must have: id, vector, text, source, parent_id,
    ingest_id, parent_text, chunk_index
    """
    if not chunks:
        return

    client = get_qdrant_client()
    loop = asyncio.get_running_loop()

    points = []
    for chunk in chunks:
        vector = chunk.get("vector")
        if not vector:
            logger.warning("Chunk %s has no vector — skipping", chunk.get("id"))
            continue

        try:
            point_id = str(uuid.UUID(chunk["id"]))
        except (ValueError, KeyError):
            point_id = str(uuid.uuid4())

        points.append(
            qmodels.PointStruct(
                id=point_id,
                vector=vector,
                payload={
                    "text": chunk.get("text", ""),
                    "source": chunk.get("source", ""),
                    "title": chunk.get("title", ""),
                    "document_date": chunk.get("document_date", ""),
                    "parent_id": chunk.get("parent_id", ""),
                    "ingest_id": chunk.get("ingest_id", ""),
                    "parent_text": chunk.get("parent_text", ""),
                    "chunk_index": chunk.get("chunk_index", 0),
                    "level": chunk.get("level", "child"),
                },
            )
        )

    async for attempt in AsyncRetrying(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=5),
        reraise=True,
    ):
        with attempt:
            await loop.run_in_executor(
                None,
                lambda: [
                    client.upsert(
                        collection_name=collection,
                        points=points[i: i + 256],
                        wait=True,
                    )
                    for i in range(0, len(points), 256)
                ],
            )

    logger.info("Upserted %d points into '%s'", len(points), collection)
