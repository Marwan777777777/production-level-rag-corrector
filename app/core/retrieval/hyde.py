"""
hyde.py — Hypothetical Document Embeddings (Gao et al., 2022)
Instead of embedding the raw query (which may be terse or ambiguous),
we ask the LLM to generate a hypothetical document that would answer the query,
then embed THAT document for retrieval.
Design choices:
  • Adaptive trigger — only fires when initial retrieval mean score is
    below settings.hyde_trigger_threshold (avoids latency on clear queries)
  • Lightweight prompt — we don't need a correct answer, just a
    plausible-looking passage (100–150 words is enough)
  • Single LLM call, no streaming
  • Falls back to original query on any LLM error
"""
import logging

from app.config import get_settings
from app.core.generation.llm import OllamaClient

logger = logging.getLogger(__name__)
settings = get_settings()

_HYDE_PROMPT = """You are a document generation assistant.
Write a SHORT factual passage (100-150 words) that directly answers the following question.
Write it as if it were an excerpt from a reliable reference document.
Do NOT say "I think" or "In my opinion". Just write the passage.
Do NOT include any preamble, labels, or explanation — output the passage only.

Question: {question}
Passage:"""


class HyDEGenerator:

    def __init__(self, llm: OllamaClient | None = None) -> None:
        if llm is None:
            logger.warning(
                "HyDEGenerator created without shared LLM client — creating new instance. "
                "Pass app.state.ollama_client in production."
            )
        self._llm = llm or OllamaClient()

    async def generate(self, question: str) -> str:
        """
        Generate a hypothetical answer passage for the given question.
        Returns the passage text to be embedded for retrieval.
        Falls back to the original question on any LLM error.
        """
        if not question.strip():
            return question

        prompt = _HYDE_PROMPT.format(question=question.strip())

        try:
            response = await self._llm.complete(
                prompt=prompt,
                max_tokens=200,
                temperature=0.1,  # Low: plausible not creative
            )
            passage = response.strip()

            if len(passage) < 20:
                logger.warning(
                    "HyDE returned suspiciously short passage (%d chars) — "
                    "falling back to original query",
                    len(passage),
                )
                return question

            logger.debug(
                "HyDE passage generated (%d chars): %s...",
                len(passage),
                passage[:80],
            )
            return passage

        except Exception as exc:
            logger.error(
                "HyDE generation failed: %s — falling back to original query", exc
            )
            return question
