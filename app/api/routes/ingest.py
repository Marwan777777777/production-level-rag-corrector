"""
Ingestion Endpoint
"""
import logging
import uuid
from fastapi import APIRouter, UploadFile, File, Form, HTTPException, Request
from pydantic import BaseModel, HttpUrl
from app.config import get_settings
from app.core.ingestion.loader import DocumentLoader
from app.core.ingestion.chunker import HierarchicalChunker
from app.core.retrieval.retriever import upsert_chunks

logger = logging.getLogger(__name__)
settings = get_settings()
router = APIRouter()


class URLIngest(BaseModel):
    url: HttpUrl
    collection_name: str | None = None


@router.post("/ingest/file")
async def ingest_file(
    request: Request,
    file: UploadFile = File(...),
    collection_name: str | None = Form(None)
):
    """Ingest PDF, TXT, or MD file"""
    if not file.filename:
        raise HTTPException(400, "No file provided")

    ext = file.filename.rsplit(".", 1)[-1].lower() if "." in file.filename else ""
    if ext not in ("pdf", "txt", "md"):
        raise HTTPException(415, f"Unsupported file type '.{ext}'. Allowed: pdf, txt, md")

    content = await file.read()
    return await _ingest_content(
        request=request,
        raw=content,
        source=file.filename,
        media_type=file.content_type or "text/plain",
        collection_name=collection_name
    )


@router.post("/ingest/url")
async def ingest_url(request: Request, payload: URLIngest):
    """Ingest from URL"""
    loader = DocumentLoader()
    content, media_type = await loader.from_url(str(payload.url))
    return await _ingest_content(
        request=request,
        raw=content,
        source=str(payload.url),
        media_type=media_type,
        collection_name=payload.collection_name
    )


async def _ingest_content(
    request: Request,
    raw: bytes,
    source: str,
    media_type: str,
    collection_name: str | None
):
    ingest_id = str(uuid.uuid4())
    target_collection = collection_name or settings.qdrant_collection

    # 1. Extract text
    loader = DocumentLoader()
    text = await loader.extract_text(raw, media_type=media_type)
    if not text.strip():
        raise HTTPException(400, "No extractable text found")

    logger.info("Ingestion started | source=%s | chars=%d", source, len(text))

    # 2. Chunk
    chunker = HierarchicalChunker()
    chunks = chunker.chunk(text, source=source, ingest_id=ingest_id)
    child_chunks = [c for c in chunks if c["level"] == "child"]

    if not child_chunks:
        raise HTTPException(400, "Document produced no chunks")

    logger.info("Chunking complete | children=%d", len(child_chunks))

    # 3. Embed
    embedder = request.app.state.embedder
    texts = [c["text"] for c in child_chunks]

    try:
        vectors = embedder.embed(texts)
    except Exception as e:
        logger.exception("Embedding failed")
        raise HTTPException(500, f"Embedding failed: {e}")

    if not vectors or len(vectors) != len(child_chunks):
        raise HTTPException(500, "Embedding returned wrong number of vectors")

    for chunk, vector in zip(child_chunks, vectors):
        chunk["vector"] = vector

    logger.info("Embedding complete | vectors=%d", len(vectors))

    # 4. Upsert to Qdrant
    try:
        await upsert_chunks(child_chunks, collection=target_collection)
    except Exception as e:
        logger.exception("Qdrant upsert failed")
        raise HTTPException(500, f"Upsert failed: {e}")

    logger.info("Upsert complete | collection=%s | chunks=%d", target_collection, len(child_chunks))

    return {
        "ingest_id": ingest_id,
        "source": source,
        "collection": target_collection,
        "chunks_indexed": len(child_chunks),
        "status": "success"
    }