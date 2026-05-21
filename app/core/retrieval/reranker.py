"""
reranker.py — Optional Cross-encoder reranking
Now safely handles memory issues by allowing None reranker.
"""
import logging
import math
from typing import List, Optional
from app.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


class Reranker:
    def __init__(self, model_name: str = None, device: str = None) -> None:
        self.model_name = model_name or settings.reranker_model
        self.device = device or settings.reranker_device
        self._model = None
        self._load()

    def _load(self) -> None:
        logger.info(
            "Loading BGE reranker '%s' on '%s'...",
            self.model_name,
            self.device,
        )
        try:
            from FlagEmbedding import FlagReranker
            self._model = FlagReranker(
                self.model_name,
                use_fp16=(self.device == "cuda"),
            )
            logger.info("✅ BGE reranker loaded successfully")
        except Exception as exc:
            logger.error("Failed to load reranker: %s", exc)
            raise

    def rerank(
        self,
        query: str,
        chunks: List[dict],
        top_k: int = None,
    ) -> List[dict]:
        """Re-score chunks. Returns original order if reranker is disabled."""
        if not chunks:
            return []

        top_k = top_k or settings.top_k_rerank

        # If reranker failed to load or was disabled
        if self._model is None:
            logger.warning("Reranker is disabled. Returning original order.")
            fallback = [
                {**chunk, "rerank_score": chunk.get("score", 0.0)}
                for chunk in chunks
            ]
            return sorted(fallback, key=lambda c: c["rerank_score"], reverse=True)[:top_k]

        # Normal reranking
        try:
            pairs = [[query, chunk["text"]] for chunk in chunks]
            raw_scores: List[float] = self._model.compute_score(
                pairs,
                batch_size=settings.reranker_batch_size,
                normalize=False,
            )

            scored = [
                {**chunk, "rerank_score": _sigmoid(float(raw))}
                for chunk, raw in zip(chunks, raw_scores)
            ]

            ranked = sorted(scored, key=lambda c: c["rerank_score"], reverse=True)
            result = ranked[:top_k]

            logger.debug(
                "Reranking: %d → %d chunks | top score=%.3f",
                len(chunks), len(result),
                result[0]["rerank_score"] if result else 0.0,
            )
            return result

        except Exception as exc:
            logger.error("Reranker inference failed: %s — falling back", exc)
            fallback = [
                {**chunk, "rerank_score": chunk.get("score", 0.0)}
                for chunk in chunks
            ]
            return sorted(fallback, key=lambda c: c["rerank_score"], reverse=True)[:top_k]