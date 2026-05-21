"""
Answerer - Streams grounded answers with citations
"""
import logging
from typing import AsyncGenerator, List, Dict

from app.core.generation.llm import OllamaClient

logger = logging.getLogger(__name__)


_SYSTEM_PROMPT = """You are a precise, honest, and source-grounded assistant.
Answer ONLY using the provided sources.
Cite sources using [1], [2], [3] etc.
If the sources do not contain enough information, say exactly:
"The provided sources do not contain sufficient information to answer this question."
Do not hallucinate or add external knowledge.
Be clear, concise and professional."""


_ANSWER_PROMPT = """SOURCES:
{sources_block}

QUESTION: {question}

ANSWER:"""


def _build_sources_block(chunks: List[Dict]) -> str:
    lines = []
    for i, chunk in enumerate(chunks, 1):
        text = chunk.get("text", "").strip()
        source = chunk.get("source", "Unknown")
        lines.append(f"[{i}] Source: {source}\n{text}")
    return "\n\n".join(lines)


class Answerer:
    def __init__(self, llm: OllamaClient | None = None):
        self.llm = llm or OllamaClient()

    async def stream_answer(
        self,
        question: str = None,   # Support both 'question' and 'query'
        query: str = None,
        chunks: List[Dict] = None
    ) -> AsyncGenerator[str, None]:
        
        # Support both parameter names for compatibility
        actual_question = question or query
        if not actual_question:
            yield "No question provided."
            return
        if not chunks:
            yield "The provided sources do not contain sufficient information to answer this question."
            return

        sources_block = _build_sources_block(chunks)
        prompt = _ANSWER_PROMPT.format(
            sources_block=sources_block,
            question=actual_question.strip()
        )

        logger.info(f"Generating answer from {len(chunks)} chunks")

        async for token in self.llm.stream(
            prompt=prompt,
            system=_SYSTEM_PROMPT,
            temperature=0.1,
            max_tokens=1024,
        ):
            if token:
                yield token

    def get_sources_metadata(self, chunks: List[Dict]) -> List[Dict]:
        """Return clean sources metadata for frontend"""
        seen = set()
        sources = []
        for i, chunk in enumerate(chunks, 1):
            src = chunk.get("source", "unknown")
            if src not in seen:
                seen.add(src)
                sources.append({
                    "index": i,
                    "source": src,
                    "relevance_score": round(chunk.get("rerank_score", chunk.get("score", 0.0)), 4)
                })
        return sources