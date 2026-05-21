"""
Query Refiner — Iterative Query Rewriting for Hallucination Recovery
=====================================================================

When hallucination confidence is low, iteratively refine the query:
1. Attempt 1: Add specificity (WHO, WHAT, WHEN, WHERE)
2. Attempt 2: Request verifiable facts and named entities
3. Attempt 3: Break into sub-queries or ask for summary

Uses temperature=0.1 for deterministic, reproducible rewrites.
Max 3 iterations before graceful fallback.
"""

import logging
from typing import Optional
import asyncio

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


class QueryRefiner:
    """
    Refines queries to improve retrieval and reduce hallucination.

    Uses LLM to rewrite the query with escalating strategies:
    - Attempt 1: Generic specificity
    - Attempt 2: Entity and fact focus
    - Attempt 3: Decomposition or summary request

    Temperature=0.1 ensures deterministic rewrites.
    """

    def __init__(self, llm: OllamaClient):
        """
        Args:
            llm: Shared Ollama/Llama client (OllamaClient instance)
        """
        if not llm:
            raise ValueError("QueryRefiner requires LLM client")
        self.llm = llm
        self.temperature = 0.1  # Deterministic rewrites

    async def refine(
        self,
        original_query: str,
        failed_reason: str,
        attempt_number: int,
    ) -> str:
        """
        Rewrite the query for better retrieval.

        Args:
            original_query: User's initial question
            failed_reason: Why last attempt failed (e.g., "low_confidence", "no_relevant_context")
            attempt_number: Current iteration (1, 2, or 3)

        Returns:
            Refined query string

        Raises:
            RuntimeError: If LLM call fails after retries
        """
        if attempt_number < 1 or attempt_number > settings.max_refinement_iterations:
            logger.error(
                "Invalid attempt number for refiner",
                extra={"attempt": attempt_number, "max": settings.max_refinement_iterations},
            )
            raise ValueError(f"attempt_number must be 1-{settings.max_refinement_iterations}")

        prompt = self._build_refine_prompt(
            original_query=original_query,
            failed_reason=failed_reason,
            attempt_number=attempt_number,
        )

        logger.info(
            "Refining query",
            extra={
                "original_query": original_query[:100],
                "attempt": attempt_number,
                "reason": failed_reason,
            },
        )

        refined = await self._call_refiner_llm(prompt)
        refined = refined.strip()

        logger.info(
            "Query refinement complete",
            extra={
                "original_len": len(original_query),
                "refined_len": len(refined),
                "attempt": attempt_number,
            },
        )

        return refined

    def _build_refine_prompt(
        self,
        original_query: str,
        failed_reason: str,
        attempt_number: int,
    ) -> str:
        """
        Construct refinement prompt with strategy per iteration.

        Args:
            original_query: User's question
            failed_reason: Human-readable reason for last failure
            attempt_number: Which attempt (1, 2, or 3)

        Returns:
            Full prompt for refiner LLM
        """
        base_instruction = (
            f"Refine this query to improve document retrieval (attempt {attempt_number}/3):\n\n"
            f"Original query: {original_query}\n\n"
            f"Last attempt failed because: {failed_reason}\n\n"
        )

        if attempt_number == 1:
            strategy = (
                "Strategy: Make the query more specific and direct.\n"
                "- Add WHO, WHAT, WHEN, WHERE, WHY constraints.\n"
                "- Replace vague pronouns with specific terms.\n"
                "- Ask directly for facts, not opinions or interpretations.\n"
                "- Avoid hypothetical or conditional phrasing.\n"
            )
        elif attempt_number == 2:
            strategy = (
                "Strategy: Request specific, verifiable information.\n"
                "- Include proper nouns, company names, dates, numbers.\n"
                "- Ask for named entities, categories, or classifications.\n"
                "- Avoid abstract concepts; be concrete.\n"
                "- Request only information that can be quoted from documents.\n"
            )
        else:  # attempt 3
            strategy = (
                "Strategy: Decompose or simplify the query.\n"
                "- Break into smaller, focused sub-questions.\n"
                "- Ask for a summary or overview instead of details.\n"
                "- Request only core facts without interpretation.\n"
                "- Focus on a single aspect if original was multi-part.\n"
            )

        prompt = (
            base_instruction
            + strategy
            + "\nRefined query (clear, specific, suitable for document search):\n"
        )

        return prompt

    async def _call_refiner_llm(self, prompt: str) -> str:
        """
        Call Llama with retries on transient failures.

        Args:
            prompt: Full prompt for refiner

        Returns:
            Refined query string

        Raises:
            RuntimeError: If all retry attempts exhausted
        """
        async for attempt in AsyncRetrying(
            wait=wait_exponential(multiplier=1, min=1, max=4),
            stop=stop_after_attempt(3),
            retry=retry_if_exception_type((
                ConnectionError,
                asyncio.TimeoutError,
            )),
        ):
            with attempt:
                try:
                    response = self.llm.stream(
                        prompt=prompt,
                        temperature=self.temperature,
                        max_tokens=settings.refiner_max_tokens,
                    )

                    # Collect streamed tokens into full response
                    full_response = ""
                    async for token in response:
                        full_response += token

                    return full_response.strip()

                except Exception as e:
                    logger.warning(
                        "Refiner LLM call failed, retrying",
                        extra={
                            "error": str(e),
                            "attempt": attempt.retry_state.attempt_number,
                        },
                    )
                    raise

    def infer_failure_reason(
        self,
        retrieval_score: float,
        answer_length: int,
        hallucination_confidence: float,
        retrieved_count: int,
    ) -> str:
        """
        Infer human-readable reason for failure (for prompt context).

        Args:
            retrieval_score: Mean relevance score from reranker (0-1)
            answer_length: Length of generated answer in chars
            hallucination_confidence: Output of hallucination detector (0-1)
            retrieved_count: Number of relevant chunks used

        Returns:
            Natural-language reason string
        """
        reasons = []

        if retrieval_score < 0.50:
            reasons.append("low_relevance_score")
        if retrieved_count == 0:
            reasons.append("no_relevant_documents")
        elif retrieved_count < 3:
            reasons.append("insufficient_context")
        if answer_length < 50:
            reasons.append("incomplete_answer")
        if hallucination_confidence < 0.60:
            reasons.append("potential_hallucination")

        if not reasons:
            reasons = ["unclear_query_intent"]

        reason_map = {
            "low_relevance_score": "retrieved documents had low relevance scores",
            "no_relevant_documents": "no relevant documents were found",
            "insufficient_context": "not enough context to answer the question",
            "incomplete_answer": "the answer was incomplete or too short",
            "potential_hallucination": "the answer appeared unsupported by sources",
            "unclear_query_intent": "the query was ambiguous",
        }

        reason_phrases = [reason_map.get(r, r) for r in reasons]
        reason_text = "; ".join(reason_phrases)

        logger.debug(
            "Inferred failure reason",
            extra={
                "retrieval_score": round(retrieval_score, 3),
                "answer_length": answer_length,
                "hallucination_confidence": round(hallucination_confidence, 3),
                "retrieved_count": retrieved_count,
                "reason": reason_text,
            },
        )

        return reason_text


class RefinerLoop:
    """
    Orchestrates the refinement loop: query → retrieve → check → refine → retry.

    Manages:
    - Iteration counting
    - Stopping conditions (max attempts, threshold met, safety constraints)
    - Fallback messages
    """

    def __init__(self, refiner: QueryRefiner, max_iterations: int = 3):
        """
        Args:
            refiner: QueryRefiner instance
            max_iterations: Max refinement attempts (default from config, but can override)
        """
        if not refiner:
            raise ValueError("RefinerLoop requires QueryRefiner instance")
        self.refiner = refiner
        self.max_iterations = max_iterations

    async def should_refine(
        self,
        confidence: float,
        attempt_count: int,
        is_safety_critical: bool,
    ) -> bool:
        """
        Decide whether to refine query or give up.

        Args:
            confidence: Hallucination detector confidence (0-1)
            attempt_count: Current attempt number (1, 2, or 3)
            is_safety_critical: Whether query is safety-sensitive

        Returns:
            True if should refine and retry, False if should fallback
        """
        if attempt_count >= self.max_iterations:
            logger.info(
                "Refinement limit reached, stopping",
                extra={"attempt": attempt_count, "max": self.max_iterations},
            )
            return False

        if confidence >= settings.confidence_threshold:
            logger.info(
                "Confidence threshold met, no refinement needed",
                extra={
                    "confidence": round(confidence, 3),
                    "threshold": settings.confidence_threshold,
                },
            )
            return False

        if is_safety_critical and confidence < 0.70:
            logger.info(
                "Safety-critical query with low confidence, stopping refinement",
                extra={
                    "confidence": round(confidence, 3),
                    "safety_critical": True,
                },
            )
            return False

        logger.info(
            "Proceeding with refinement",
            extra={
                "attempt": attempt_count,
                "confidence": round(confidence, 3),
                "is_safety_critical": is_safety_critical,
            },
        )
        return True

    def get_fallback_message(self, is_safety_critical: bool) -> str:
        """
        Return appropriate fallback message after max iterations exhausted.

        Args:
            is_safety_critical: Whether query was safety-sensitive

        Returns:
            User-facing fallback message
        """
        if is_safety_critical:
            return (
                "I cannot find sufficient reliable information to answer this question safely. "
                "Please rephrase your question or consult official documentation."
            )
        else:
            return (
                "I was unable to find a reliable answer after multiple attempts. "
                "The available information may be incomplete, ambiguous, or not directly address your question. "
                "Please try rephrasing your question with more specifics or context."
            )