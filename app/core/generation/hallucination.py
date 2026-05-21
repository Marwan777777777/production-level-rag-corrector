"""
Hallucination Detector — Logprob-based Entailment Checking
===========================================================

Evaluates whether the generated answer is grounded in source chunks.

Strategy:
1. Try logprob_binary() on Ollama (fast, deterministic)
2. Fallback to text parsing if logprobs unavailable
3. Fallback to 0.5 (neutral) if all else fails

Returns confidence score in [0, 1]:
- 1.0 = definitely grounded
- 0.5 = uncertain
- 0.0 = definitely hallucinated

Flagged = True if confidence < 0.60 (internal threshold, separate from final answer threshold)
"""

import logging
import asyncio
import re
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple

from tenacity import (
    AsyncRetrying,
    wait_exponential,
    stop_after_attempt,
    retry_if_exception_type,
)

from app.config import get_settings
from app.core.generation.llm import OllamaClient


logger = logging.getLogger(__name__)
settings = get_settings()


@dataclass
class HallucinationResult:
    """Result of hallucination detection."""
    confidence_score: float  # [0, 1] — probability answer is grounded
    flagged: bool  # True if confidence < internal_threshold
    reason: str  # Why it was flagged (e.g., "low_entailment", "grounded")
    method: str = "logprob"  # Which detection method was used
    sentence_scores: List[Dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        """Serialize to JSON-safe dict."""
        return {
            "confidence_score": round(self.confidence_score, 4),
            "flagged": self.flagged,
            "reason": self.reason,
            "method": self.method,
            "sentence_scores": self.sentence_scores,
        }


class HallucinationDetector:
    """
    Detects hallucinations using LLM logprob evaluation.
    
    Logprob method:
    - Ask: "Is the ANSWER grounded in SOURCES?"
    - Force model to output True or False
    - Extract logprob for True token
    - Return as confidence score
    
    With fallbacks:
    - Text parsing (if logprobs unavailable)
    - Neutral 0.5 (if all else fails)
    """

    # Internal threshold for flagging (separate from final answer threshold)
    _FLAG_THRESHOLD = 0.60

    def __init__(self, llm: Optional[OllamaClient] = None):
        """
        Args:
            llm: Shared Ollama/Llama client (OllamaClient instance).
                 If None, raises error (hallucination detection is mandatory).
        """
        if llm is None:
            raise ValueError(
                "HallucinationDetector requires OllamaClient. "
                "Cannot operate without OllamaClient access."
            )
        self.llm = llm
        self.max_context_chars = settings.hallucination_max_context_chars

    async def evaluate(
        self,
        answer: str,
        chunks: List[Dict],
    ) -> HallucinationResult:
        """
        Evaluate whether answer is grounded in chunks.

        Args:
            answer: Generated answer text
            chunks: List of retrieved chunk dicts with 'text' field

        Returns:
            HallucinationResult with confidence_score in [0, 1]
        """
        # ============================================================
        # Early exits (before calling LLM)
        # ============================================================

        if not answer or not answer.strip():
            logger.warning("Hallucination check: answer is empty")
            return HallucinationResult(
                confidence_score=0.0,
                flagged=True,
                reason="empty_answer",
                method="early_exit",
            )

        # Model admitted it doesn't know — this is honest!
        if "sufficient information" in answer.lower():
            logger.info(
                "Hallucination check: model admitted insufficient sources (honest)"
            )
            return HallucinationResult(
                confidence_score=1.0,
                flagged=False,
                reason="explicit_insufficient_sources",
                method="early_exit",
            )

        if not chunks:
            logger.warning("Hallucination check: no source chunks provided")
            return HallucinationResult(
                confidence_score=0.0,
                flagged=True,
                reason="no_source_chunks",
                method="early_exit",
            )

        # ============================================================
        # Prepare source context
        # ============================================================

        sources_text = self._prepare_sources(chunks)

        if not sources_text or not sources_text.strip():
            logger.warning("Hallucination check: source context is empty after preparation")
            return HallucinationResult(
                confidence_score=0.0,
                flagged=True,
                reason="empty_source_context",
                method="early_exit",
            )

        # ============================================================
        # Try logprob_binary (primary method)
        # ============================================================

        try:
            confidence = await self._check_via_logprob(answer, sources_text)

            flagged = confidence < self._FLAG_THRESHOLD

            logger.info(
                "Hallucination check complete",
                extra={
                    "confidence": round(confidence, 3),
                    "flagged": flagged,
                    "method": "logprob",
                },
            )

            return HallucinationResult(
                confidence_score=confidence,
                flagged=flagged,
                reason="low_entailment" if flagged else "grounded",
                method="logprob",
                sentence_scores=self._score_sentences(answer, confidence),
            )

        except Exception as e:
            logger.warning(
                "Logprob method failed, falling back to text parsing",
                extra={"error": str(e)},
            )

        # ============================================================
        # Fallback: Text-based heuristic
        # ============================================================

        try:
            confidence = await self._check_via_text_parsing(answer, sources_text)

            flagged = confidence < self._FLAG_THRESHOLD

            logger.info(
                "Hallucination check via text parsing",
                extra={
                    "confidence": round(confidence, 3),
                    "flagged": flagged,
                    "method": "text_parsing",
                },
            )

            return HallucinationResult(
                confidence_score=confidence,
                flagged=flagged,
                reason="low_entailment" if flagged else "grounded",
                method="text_parsing",
                sentence_scores=self._score_sentences(answer, confidence),
            )

        except Exception as e:
            logger.warning(
                "Text parsing also failed, using neutral fallback (0.5)",
                extra={"error": str(e)},
            )

        # ============================================================
        # Final fallback: Neutral confidence
        # ============================================================

        return HallucinationResult(
            confidence_score=0.5,
            flagged=False,  # Don't flag on unknown (ambiguous case)
            reason="detector_failed_neutral_fallback",
            method="fallback",
        )

    async def _check_via_logprob(self, answer: str, sources: str) -> float:
        """
        Check grounding via logprob of True/False token.

        Args:
            answer: Generated answer
            sources: Concatenated source context

        Returns:
            Confidence score in [0, 1]

        Raises:
            Exception: If logprobs unavailable
        """
        prompt = (
            f"SOURCES:\n{sources}\n\n"
            f"ANSWER:\n{answer}\n\n"
            f"Question: Is the ANSWER fully grounded in and supported by the SOURCES?\n"
            f"Answer with only: True or False"
        )

        logger.debug(
            "Calling logprob_binary for entailment check",
            extra={"prompt_len": len(prompt)},
        )

        # Retry with backoff on transient failures
        async for attempt in AsyncRetrying(
            wait=wait_exponential(multiplier=1, min=1, max=2),
            stop=stop_after_attempt(2),
            retry=retry_if_exception_type((
                ConnectionError,
                asyncio.TimeoutError,
            )),
        ):
            with attempt:
                prob_true = await self.llm.logprob_binary(
                    prompt=prompt,
                    true_token="True",
                    false_token="False",
                )

                if not isinstance(prob_true, float) or not (0.0 <= prob_true <= 1.0):
                    raise ValueError(
                        f"logprob_binary returned invalid value: {prob_true}"
                    )

                return prob_true

    async def _check_via_text_parsing(self, answer: str, sources: str) -> float:
        """
        Fallback: Text-based heuristic for grounding.

        Simple approach:
        - Count how many answer sentences have keywords from sources
        - Return ratio as confidence

        Args:
            answer: Generated answer
            sources: Concatenated source context

        Returns:
            Heuristic confidence in [0, 1]
        """
        logger.debug("Falling back to text-based parsing")

        # Extract unique words from sources (simple tokenization)
        source_words = set(
            re.findall(r'\w+', sources.lower())
        )

        # Split answer into sentences
        sentences = re.split(r'[.!?]+', answer)
        sentences = [s.strip() for s in sentences if s.strip()]

        if not sentences:
            return 0.5

        # Count how many sentences have overlap with sources
        grounded_count = 0

        for sentence in sentences:
            sentence_words = set(re.findall(r'\w+', sentence.lower()))
            # If >30% of sentence words are in sources, consider it grounded
            overlap = len(sentence_words & source_words)
            if overlap / len(sentence_words) > 0.3 if sentence_words else False:
                grounded_count += 1

        confidence = grounded_count / len(sentences) if sentences else 0.5

        logger.debug(
            "Text parsing result",
            extra={
                "grounded_sentences": grounded_count,
                "total_sentences": len(sentences),
                "confidence": round(confidence, 3),
            },
        )

        return confidence

    def _prepare_sources(self, chunks: List[Dict]) -> str:
        """
        Prepare source context for entailment check.

        Concatenates text from chunks, truncates to max_context_chars.
        Warns if truncated.

        Args:
            chunks: List of retrieved chunks

        Returns:
            Concatenated source text (truncated)
        """
        texts = []

        for i, chunk in enumerate(chunks):
            text = chunk.get("text", "").strip()
            if text:
                texts.append(text)
            else:
                logger.debug(
                    "Chunk %d has empty text",
                    i,
                    extra={"title": chunk.get("title", "unknown")},
                )

        sources_text = "\n\n".join(texts)

        if len(sources_text) > self.max_context_chars:
            logger.warning(
                "Source context truncated for hallucination check",
                extra={
                    "original_len": len(sources_text),
                    "truncated_len": self.max_context_chars,
                },
            )
            sources_text = sources_text[:self.max_context_chars]

        return sources_text

    @staticmethod
    def _score_sentences(answer: str, overall_confidence: float) -> List[Dict]:
        """
        Break answer into sentences and assign confidence scores.

        Simple strategy: all sentences get the overall confidence.
        In future, could per-sentence logprob evaluation.

        Args:
            answer: Full answer text
            overall_confidence: Overall grounding confidence

        Returns:
            List of dicts with sentence text and confidence
        """
        sentences = re.split(r'[.!?]+', answer)
        sentences = [s.strip() for s in sentences if s.strip()]

        if not sentences:
            return []

        scores = []

        for sentence in sentences[:5]:  # Limit to first 5 sentences for brevity
            scores.append({
                "sentence": sentence[:150],  # Truncate long sentences
                "confidence": round(overall_confidence, 3),
            })

        return scores
