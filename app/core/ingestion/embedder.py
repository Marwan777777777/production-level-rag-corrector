"""
embedder.py — EmbeddingModel
Wraps BAAI/bge-m3 via FlagEmbedding for production use.
BGE-M3 is a multi-lingual, multi-granularity model that supports:
  • Dense retrieval (used here)
  • Sparse retrieval (ColBERT, BM25-style) — available but not used
  • Multi-vector retrieval
Loaded once at startup and shared via app.state.embedder.
Thread-safe for inference (no internal mutable state after load).
"""
import logging
from typing import List

import numpy as np

from app.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()


class EmbeddingModel:

    def __init__(self, model_name: str = None, device: str = None) -> None:
        self.model_name = model_name or settings.embedding_model
        self.device = device or settings.embedding_device
        self._model = None
        self._vector_size: int | None = None
        self._load()

    def _load(self) -> None:
        logger.info(
            "Loading BGE-M3 embedding model '%s' on '%s'...",
            self.model_name,
            self.device,
        )
        try:
            from FlagEmbedding import BGEM3FlagModel

            self._model = BGEM3FlagModel(
                self.model_name,
                use_fp16=(self.device == "cuda"),  # FP16 only safe on GPU
            )
            # Probe vector size with a dummy sentence to catch dimension mismatches early
            probe = self._model.encode(["probe"], batch_size=1, max_length=8)
            self._vector_size = int(probe["dense_vecs"].shape[1])
            logger.info(
                "BGE-M3 loaded successfully. Vector size: %d", self._vector_size
            )
        except Exception as exc:
            logger.error("Failed to load embedding model: %s", exc)
            raise

    @property
    def vector_size(self) -> int:
        assert self._vector_size is not None, "Model not loaded"
        return self._vector_size

    def embed(self, texts: List[str], batch_size: int = None) -> List[List[float]]:
        """
        Embed a list of texts. Returns a list of dense float vectors.
        Input texts should already be pre-cleaned.
        Silently drops empty/whitespace-only strings before encoding.
        """
        # Filter empty strings — they produce near-zero vectors that pollute search
        texts = [t for t in texts if t.strip()]
        if not texts:
            return []

        batch_size = batch_size or settings.embedding_batch_size

        output = self._model.encode(
            texts,
            batch_size=batch_size,
            max_length=settings.embedding_max_length,
            return_dense=True,
            return_sparse=False,
            return_colbert_vecs=False,
        )
        dense: np.ndarray = output["dense_vecs"]
        return dense.tolist()

    def embed_query(self, query: str) -> List[float]:
        """
        Embed a single query string.
        BGE-M3 does not require an explicit instruction prefix (unlike BGE-large-en),
        but a short retrieval-intent prefix improves recall on short queries.
        """
        if not query.strip():
            raise ValueError("Query text cannot be empty")

        prefixed = f"Represent this sentence for searching relevant passages: {query}"
        vectors = self.embed([prefixed], batch_size=1)
        return vectors[0]
