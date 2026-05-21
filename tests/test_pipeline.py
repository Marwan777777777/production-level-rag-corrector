"""
test_pipeline.py — Integration tests for RAGPipeline
"""
import pytest
from unittest.mock import AsyncMock, MagicMock

from app.core.pipeline import RAGPipeline


class TestRAGPipeline:
    @pytest.fixture
    def mock_pipeline(self):
        embedder = MagicMock()
        embedder.embed_query.return_value = [0.1] * 768
        embedder.vector_size = 768

        reranker = MagicMock()
        reranker.rerank.return_value = [
            {"id": "1", "text": "chunk1", "score": 0.9, "rerank_score": 0.95},
        ]

        hyde = AsyncMock()
        hyde.generate.return_value = "hypothetical passage"

        ollama = AsyncMock()
        ollama.complete.return_value = "True"
        ollama.logprob_binary.return_value = 0.92
        ollama.stream.return_value = iter(["The", " answer", " is", " 42"])

        pipeline = RAGPipeline(
            embedder=embedder,
            reranker=reranker,
            collection="test_collection",
            hyde_generator=hyde,
            ollama_client=ollama,
        )
        return pipeline, embedder, reranker, hyde, ollama

    @pytest.mark.asyncio
    async def test_pipeline_success(self, mock_pipeline):
        pipeline, *_ = mock_pipeline
        events = []
        async for event in pipeline.run("What is the refund policy?"):
            events.append(event)

        # Should emit multiple event types
        types = [e["type"] for e in events]
        assert "thinking" in types
        assert "retrieving" in types
        assert "generation_start" in types
        assert "token" in types
        assert "final_answer" in types

    @pytest.mark.asyncio
    async def test_safety_critical_refusal(self, mock_pipeline):
        pipeline, *_ = mock_pipeline
        events = []
        async for event in pipeline.run(
            "What medication should I take for chest pain?",
            caller_safety_flag=True,
        ):
            events.append(event)

        types = [e["type"] for e in events]
        assert "safety_check" in types
        assert "hard_refusal" in types or "final_answer" in types
