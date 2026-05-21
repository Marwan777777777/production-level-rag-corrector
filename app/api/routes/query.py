"""
Query Endpoint - SSE Streaming
"""
import json
import logging
from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from app.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()
router = APIRouter()

class QueryRequest(BaseModel):
    query: str
    collection_name: str | None = None
    safety_critical: bool = False

@router.post("/query")
async def query(request: Request, payload: QueryRequest):
    """Main query endpoint with Server-Sent Events"""
    
    pipeline = request.app.state.pipeline

    target_collection = payload.collection_name or settings.qdrant_collection

    async def event_stream():
        try:
            async for event in pipeline.run(
                query=payload.query,
                collection_name=target_collection,
            ):
                yield f"data: {json.dumps(event)}\n\n"
        except Exception as e:
            logger.error(f"Pipeline error: {e}")
            yield f"data: {json.dumps({'event': 'error', 'message': str(e)})}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")