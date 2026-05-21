"""
RAG Corrector Pipeline - Main Orchestrator
"""

import logging
import asyncio
from typing import AsyncGenerator, Dict, Any
import time

from tenacity import (
    AsyncRetrying,
    wait_exponential,
    stop_after_attempt,
    retry_if_exception_type,
)

from app.config import get_settings
from app.core.retrieval.retriever import search
from app.core.retrieval.reranker import Reranker
from app.core.retrieval.relevance import (
    is_safety_critical,
    filter_by_relevance,
    mean_relevance_score,
)
from app.core.retrieval.hyde import HyDEGenerator
from app.core.generation.answerer import Answerer
from app.core.generation.hallucination import HallucinationDetector, HallucinationResult
from app.core.generation.refiner import QueryRefiner, RefinerLoop


logger = logging.getLogger(__name__)
settings = get_settings()


class RAGPipeline:

    def __init__(
        self,
        embedder,
        reranker: Reranker,
        hyde_generator: HyDEGenerator,
        llm_client,
    ):
        self.embedder = embedder
        self.reranker = reranker
        self.hyde_generator = hyde_generator
        self.answerer = Answerer(llm=llm_client)
        self.hallucination_detector = HallucinationDetector(llm=llm_client)
        self.query_refiner = QueryRefiner(llm=llm_client)
        self.refiner_loop = RefinerLoop(
            refiner=self.query_refiner,
            max_iterations=settings.max_refinement_iterations,
        )

    async def run(
        self,
        query: str,
        collection_name: str,
        user_id: str = "anonymous",
    ) -> AsyncGenerator[Dict[str, Any], None]:

        start_time = time.time()
        current_query = query
        attempt_number = 1
        is_critical_domain = False
        attempt_metrics = []

        while attempt_number <= settings.max_refinement_iterations:
            attempt_data = {
                "attempt": attempt_number,
                "retrieval_score": 0.0,
                "retrieved_count": 0,
                "answer_length": 0,
                "hallucination_confidence": 0.0,
            }

            logger.info(
                "Pipeline iteration",
                extra={"attempt": attempt_number, "query": current_query[:100]},
            )

            # 1. THINKING
            yield {
                "event": "thinking",
                "data": {"status": "analyzing_intent", "attempt": attempt_number},
            }

            # 2. SAFETY CHECK
            keyword_flagged, keyword_reason = is_safety_critical(current_query)
            is_critical_domain = keyword_flagged

            if is_critical_domain and attempt_number == 1:
                yield {
                    "event": "safety_check",
                    "data": {
                        "status": "flagged",
                        "reason": keyword_reason,
                        "classifier": "keyword",
                    },
                }
                logger.warning("Safety-critical query detected", extra={"reason": keyword_reason})

            # 3. RETRIEVAL
            yield {
                "event": "retrieving",
                "data": {"engine": "hybrid_qdrant", "status": "fetching"},
            }

            try:
                candidates = await self._retrieve_with_retry(
                    query=current_query,
                    collection_name=collection_name,
                    top_k=settings.top_k_retrieval,
                )
            except Exception as e:
                logger.error("Retrieval failed", extra={"error": str(e)})
                yield {
                    "event": "error",
                    "data": {"code": "RETRIEVAL_FAILED", "message": str(e)},
                }
                return

            # 4. RERANKING + RELEVANCE FILTERING
            try:
                ranked_chunks = self.reranker.rerank(
                    query=current_query,
                    chunks=candidates,
                    top_k=settings.top_k_rerank,
                )
            except Exception as e:
                logger.error("Reranking failed", extra={"error": str(e)})
                yield {
                    "event": "error",
                    "data": {"code": "RERANKING_FAILED", "message": str(e)},
                }
                return

            mean_score = mean_relevance_score(ranked_chunks)
            valid_chunks = filter_by_relevance(ranked_chunks, threshold=settings.relevance_threshold)

            attempt_data["retrieval_score"] = float(mean_score)
            attempt_data["retrieved_count"] = len(valid_chunks)

            yield {
                "event": "relevance_check",
                "data": {
                    "total_chunks_evaluated": len(ranked_chunks),
                    "passed": len(valid_chunks),
                    "mean_score": float(mean_score),
                    "threshold": settings.relevance_threshold,
                },
            }

            # 5. ADAPTIVE HyDE
            if mean_score < settings.hyde_trigger_threshold and attempt_number == 1:
                yield {
                    "event": "retrieving",
                    "data": {"engine": "hyde", "status": "generating_hypothetical"},
                }

                try:
                    hypothetical = await self.hyde_generator.generate(current_query)
                    hyde_candidates = await self._retrieve_with_retry(
                        query=hypothetical,
                        collection_name=collection_name,
                        top_k=settings.top_k_retrieval,
                    )
                    hyde_ranked = self.reranker.rerank(
                        query=current_query,
                        chunks=hyde_candidates,
                        top_k=settings.top_k_rerank,
                    )
                    hyde_valid = filter_by_relevance(hyde_ranked, threshold=settings.relevance_threshold)
                    hyde_mean_score = mean_relevance_score(hyde_ranked)

                    if hyde_mean_score > mean_score and len(hyde_valid) > 0:
                        ranked_chunks = hyde_ranked
                        valid_chunks = hyde_valid
                        mean_score = hyde_mean_score
                        attempt_data["retrieval_score"] = float(hyde_mean_score)
                        attempt_data["retrieved_count"] = len(hyde_valid)

                except Exception as e:
                    logger.warning("HyDE failed, continuing", extra={"error": str(e)})

            # 6. CHECK VALID CONTEXT
            if not valid_chunks:
                if attempt_number < settings.max_refinement_iterations:
                    should_refine = await self.refiner_loop.should_refine(
                        confidence=0.0,
                        attempt_count=attempt_number,
                        is_safety_critical=is_critical_domain,
                    )

                    if should_refine:
                        reason = self.query_refiner.infer_failure_reason(
                            retrieval_score=mean_score,
                            answer_length=0,
                            hallucination_confidence=0.0,
                            retrieved_count=0,
                        )
                        refined = await self.query_refiner.refine(
                            original_query=current_query,
                            failed_reason=reason,
                            attempt_number=attempt_number,
                        )
                        yield {
                            "event": "refining",
                            "data": {
                                "attempt": attempt_number,
                                "reason": reason,
                                "original": current_query,
                                "refined": refined,
                            },
                        }
                        current_query = refined
                        attempt_number += 1
                        continue

                fallback_msg = self.refiner_loop.get_fallback_message(is_critical_domain)
                yield {"event": "final_answer", "data": {"delta": fallback_msg}}
                yield {"event": "sources", "data": []}
                yield {"event": "confidence_score", "data": {"score": 0.0, "level": "critical"}}
                return

            # 7. GENERATION
            yield {
                "event": "generation_start",
                "data": {"status": "generating_answer", "context_chunks": len(valid_chunks)},
            }

            full_answer = ""
            try:
                async for token in self.answerer.stream_answer(
                    query=current_query,
                    chunks=valid_chunks,
                ):
                    if token:
                        full_answer += token
                        yield {"event": "final_answer", "data": {"delta": token}}

            except Exception as e:
                logger.error("Generation failed", extra={"error": str(e)})
                yield {"event": "error", "data": {"code": "GENERATION_FAILED", "message": str(e)}}
                return

            if not full_answer or not full_answer.strip():
                if attempt_number < settings.max_refinement_iterations:
                    should_refine = await self.refiner_loop.should_refine(
                        confidence=0.0,
                        attempt_count=attempt_number,
                        is_safety_critical=is_critical_domain,
                    )
                    if should_refine:
                        reason = self.query_refiner.infer_failure_reason(
                            retrieval_score=mean_score,
                            answer_length=0,
                            hallucination_confidence=0.0,
                            retrieved_count=len(valid_chunks),
                        )
                        refined = await self.query_refiner.refine(
                            original_query=current_query,
                            failed_reason=reason,
                            attempt_number=attempt_number,
                        )
                        yield {
                            "event": "refining",
                            "data": {
                                "attempt": attempt_number,
                                "reason": "empty_answer",
                                "original": current_query,
                                "refined": refined,
                            },
                        }
                        current_query = refined
                        attempt_number += 1
                        continue

            attempt_data["answer_length"] = len(full_answer)

            # 8. HALLUCINATION CHECK
            yield {"event": "hallucination_check", "data": {"status": "verifying_against_sources"}}

            try:
                hallucination_result = await self.hallucination_detector.evaluate(
                    answer=full_answer,
                    chunks=valid_chunks,
                )
            except Exception as e:
                logger.error("Hallucination check failed", extra={"error": str(e)})
                hallucination_result = HallucinationResult(
                    confidence_score=0.5,
                    flagged=False,
                    reason="detector_error",
                )

            attempt_data["hallucination_confidence"] = float(hallucination_result.confidence_score)
            attempt_metrics.append(attempt_data)

            yield {
                "event": "hallucination_check",
                "data": {
                    "status": "complete",
                    "confidence": float(hallucination_result.confidence_score),
                    "flagged": hallucination_result.flagged,
                },
            }

            # 9. DECISION
            if (
                not hallucination_result.flagged
                and hallucination_result.confidence_score >= settings.confidence_threshold
            ):
                sources = self.answerer.get_sources_metadata(valid_chunks)
                yield {"event": "sources", "data": sources}
                yield {
                    "event": "confidence_score",
                    "data": {
                        "score": float(hallucination_result.confidence_score),
                        "level": self._confidence_level(hallucination_result.confidence_score),
                    },
                }
                return

            else:
                if attempt_number < settings.max_refinement_iterations:
                    should_refine = await self.refiner_loop.should_refine(
                        confidence=hallucination_result.confidence_score,
                        attempt_count=attempt_number,
                        is_safety_critical=is_critical_domain,
                    )

                    if should_refine:
                        reason = self.query_refiner.infer_failure_reason(
                            retrieval_score=mean_score,
                            answer_length=len(full_answer),
                            hallucination_confidence=hallucination_result.confidence_score,
                            retrieved_count=len(valid_chunks),
                        )
                        refined = await self.query_refiner.refine(
                            original_query=current_query,
                            failed_reason=reason,
                            attempt_number=attempt_number,
                        )
                        yield {
                            "event": "refining",
                            "data": {
                                "attempt": attempt_number,
                                "reason": reason,
                                "original": current_query,
                                "refined": refined,
                                "confidence": float(hallucination_result.confidence_score),
                            },
                        }
                        current_query = refined
                        attempt_number += 1
                        continue

                sources = self.answerer.get_sources_metadata(valid_chunks)
                yield {"event": "sources", "data": sources}
                yield {
                    "event": "confidence_score",
                    "data": {
                        "score": float(hallucination_result.confidence_score),
                        "level": self._confidence_level(hallucination_result.confidence_score),
                        "warning": "Low confidence after maximum refinement attempts",
                    },
                }
                return

    async def _retrieve_with_retry(
        self,
        query: str,
        collection_name: str,
        top_k: int,
    ) -> list:
        async for attempt in AsyncRetrying(
            wait=wait_exponential(multiplier=1, min=2, max=8),
            stop=stop_after_attempt(3),
            retry=retry_if_exception_type((
                ConnectionError,
                asyncio.TimeoutError,
                RuntimeError,
            )),
        ):
            with attempt:
                try:
                    query_vector = self.embedder.embed_query(query)
                    chunks = await search(
                        query_vector=query_vector,
                        collection=collection_name,
                        top_k=top_k,
                    )
                    return chunks
                except Exception as e:
                    logger.warning(
                        "Retrieval attempt failed",
                        extra={"error": str(e), "attempt": attempt.retry_state.attempt_number},
                    )
                    raise

    @staticmethod
    def _confidence_level(score: float) -> str:
        if score >= 0.90:
            return "high"
        elif score >= 0.60:
            return "medium"
        else:
            return "low"
