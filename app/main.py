"""
RAG Corrector - FastAPI Main Application
"""
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import APIKeyHeader
from fastapi.openapi.utils import get_openapi

from app.config import get_settings

# Core imports
from app.core.ingestion.embedder import EmbeddingModel
from app.core.retrieval.reranker import Reranker
from app.core.retrieval.hyde import HyDEGenerator
from app.core.retrieval.retriever import init_qdrant_collection
from app.core.generation.llm import GroqClient as OllamaClient  # Keep same name for compatibility
from app.core.pipeline import RAGPipeline

logger = logging.getLogger(__name__)
settings = get_settings()

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("=" * 60)
    logger.info("🚀 RAG Corrector Starting Up...")
    logger.info("=" * 60)
    
    try:
        # Embedding Model
        logger.info("Loading embedding model...")
        app.state.embedder = EmbeddingModel(
            model_name=settings.embedding_model,
            device="cpu",
        )
        logger.info("✅ Embedding model loaded")

        # Reranker (Optional)
        logger.info("Loading reranker (CPU)...")
        try:
            app.state.reranker = Reranker(
                model_name=settings.reranker_model,
                device="cpu",
            )
            logger.info("✅ Reranker loaded successfully")
        except Exception as e:
            logger.warning("⚠️ Failed to load reranker. Running without it.")
            app.state.reranker = None

        # Groq Client (using OllamaClient alias)
        logger.info("Initializing Groq client...")
        app.state.ollama_client = OllamaClient(model=settings.groq_model)
        logger.info(f"✅ Groq client initialized with model: {settings.groq_model}")

        # HyDE + Pipeline + Qdrant
        logger.info("Creating HyDE generator...")
        app.state.hyde_generator = HyDEGenerator(llm=app.state.ollama_client)

        logger.info("Initializing Qdrant collection...")
        await init_qdrant_collection(
            collection_name=settings.qdrant_collection,
            vector_size=app.state.embedder.vector_size,
        )

        logger.info("Instantiating RAG pipeline...")
        app.state.pipeline = RAGPipeline(
            embedder=app.state.embedder,
            reranker=app.state.reranker,
            hyde_generator=app.state.hyde_generator,
            llm_client=app.state.ollama_client,
        )

        if settings.enable_postgres:
            from app.db.postgres import init_db
            await init_db()

        logger.info("✅ RAG Corrector Ready!")
        yield

    except Exception as e:
        logger.error("Failed to initialize", exc_info=True)
        raise


# ====================== FastAPI App ======================
app = FastAPI(
    title="RAG Corrector",
    description="Production-grade Corrective RAG",
    version="1.0.0",
    lifespan=lifespan,
)


# ====================== Custom OpenAPI ======================
def custom_openapi():
    if app.openapi_schema:
        return app.openapi_schema
    
    openapi_schema = get_openapi(
        title=app.title,
        version=app.version,
        description=app.description,
        routes=app.routes,
    )
    openapi_schema["components"]["securitySchemes"] = {
        "X-API-Key": {
            "type": "apiKey",
            "in": "header",
            "name": "X-API-Key",
            "description": "Enter your API key here"
        }
    }
    openapi_schema["security"] = [{"X-API-Key": []}]
    app.openapi_schema = openapi_schema
    return app.openapi_schema


app.openapi = custom_openapi


# ====================== Middleware ======================
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if settings.enable_api_key_auth:
    from app.api.middleware import APIKeyMiddleware
    app.add_middleware(APIKeyMiddleware, api_key=settings.api_key)


# ====================== Routes ======================
from app.api.routes.ingest import router as ingest_router
from app.api.routes.query import router as query_router

app.include_router(ingest_router, prefix="/api/v1", tags=["ingestion"])
app.include_router(query_router, prefix="/api/v1", tags=["query"])


# ====================== Health Endpoints ======================
@app.get("/health", tags=["health"])
async def health():
    return {"status": "healthy"}


@app.get("/ready", tags=["health"])
async def ready():
    return {"status": "ready"}


@app.get("/", tags=["info"])
async def root():
    return {"service": "RAG Corrector", "docs": "/docs"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")