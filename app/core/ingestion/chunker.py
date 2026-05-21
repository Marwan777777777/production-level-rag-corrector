"""
chunker.py — HierarchicalChunker

Produces a two-level chunk hierarchy:
  • parent chunks (~1000 tokens) — stored as metadata payload in Qdrant
  • child chunks (~300 tokens) — embedded and indexed as vectors

Each child chunk carries its parent's full text in its payload so that
at retrieval time we can return richer context without over-indexing large windows.

Strategy:
  1. Split text by natural sentence boundaries (period/newline heuristic).
  2. Aggregate sentences into parent windows.
  3. Slide a smaller window over each parent to produce child chunks.
  4. Stamp every chunk with a stable UUID derived from its content.
"""
import hashlib
import logging
import re
import uuid
from dataclasses import dataclass, field
from typing import List

from app.config import get_settings

logger = logging.getLogger(__name__)

# Rough char/token ratio for BGE-M3 (1 token ≈ 4 chars for English)
_CHARS_PER_TOKEN = 4

_ABBREVIATIONS = [
    "Dr.", "Mr.", "Mrs.", "Ms.", "Prof.", "Inc.", "Ltd.",
    "e.g.", "i.e.", "vs.", "U.S.", "U.K.", "etc.", "Jr.", "Sr.",
]


@dataclass
class Chunk:
    id: str
    text: str
    level: str          # "parent" | "child"
    parent_id: str
    source: str
    ingest_id: str
    chunk_index: int
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "text": self.text,
            "level": self.level,
            "parent_id": self.parent_id,
            "source": self.source,
            "ingest_id": self.ingest_id,
            "chunk_index": self.chunk_index,
            **self.metadata,
        }


class HierarchicalChunker:

    def __init__(self) -> None:
        settings = get_settings()
        self.parent_chars = settings.parent_chunk_size * _CHARS_PER_TOKEN
        self.child_chars = settings.child_chunk_size * _CHARS_PER_TOKEN
        self.overlap_chars = settings.chunk_overlap * _CHARS_PER_TOKEN

    def chunk(self, text: str, *, source: str, ingest_id: str) -> List[dict]:
        """
        Returns a flat list of chunk dicts (parents + children interleaved).
        Only child chunks are meant to be embedded; parents are context carriers.
        """
        if not text.strip():
            logger.warning("Empty text passed to chunker for source='%s'", source)
            return []

        sentences = self._split_sentences(text)
        parent_windows = self._build_windows(sentences, self.parent_chars)

        all_chunks: List[dict] = []
        child_counter = 0  # flat global index — no collision risk

        for p_idx, parent_text in enumerate(parent_windows):
            if not parent_text.strip():
                continue

            parent_id = self._stable_id(source, f"p{p_idx}", parent_text)
            parent_chunk = Chunk(
                id=parent_id,
                text=parent_text,
                level="parent",
                parent_id=parent_id,
                source=source,
                ingest_id=ingest_id,
                chunk_index=p_idx,
                metadata={"parent_text": None},  # explicit — no parent above
            )
            all_chunks.append(parent_chunk.to_dict())

            child_windows = self._build_windows(
                self._split_sentences(parent_text),
                self.child_chars,
                overlap=self.overlap_chars,
            )

            for child_text in child_windows:
                if not child_text.strip():
                    continue

                child_id = self._stable_id(source, f"p{p_idx}c{child_counter}", child_text)
                child_chunk = Chunk(
                    id=child_id,
                    text=child_text,
                    level="child",
                    parent_id=parent_id,
                    source=source,
                    ingest_id=ingest_id,
                    chunk_index=child_counter,
                    metadata={"parent_text": parent_text},
                )
                all_chunks.append(child_chunk.to_dict())
                child_counter += 1

        parent_count = sum(1 for c in all_chunks if c["level"] == "parent")
        child_count = sum(1 for c in all_chunks if c["level"] == "child")
        logger.debug(
            "Chunked '%s': %d parents, %d children",
            source, parent_count, child_count,
        )
        return all_chunks

    # ── Private helpers ───────────────────────────────────────────────────

    @staticmethod
    def _split_sentences(text: str) -> List[str]:
        """Lightweight sentence splitter — no NLTK dependency."""
        protected = text
        placeholder_map: dict[str, str] = {}

        for idx, abbrev in enumerate(_ABBREVIATIONS):
            if abbrev in protected:
                placeholder = f"§§§{idx}§§§"
                placeholder_map[placeholder] = abbrev
                protected = protected.replace(abbrev, placeholder)

        raw = re.split(r"(?<=[.!?])\s+", protected)

        sentences: List[str] = []
        for chunk in raw:
            for paragraph in re.split(r"\n{2,}", chunk):
                paragraph = paragraph.strip()
                for placeholder, abbrev in placeholder_map.items():
                    paragraph = paragraph.replace(placeholder, abbrev)
                if paragraph:
                    sentences.append(paragraph)

        return sentences

    @staticmethod
    def _build_windows(
        sentences: List[str],
        max_chars: int,
        overlap: int = 0,
    ) -> List[str]:
        """Greedily pack sentences into windows without exceeding max_chars."""
        windows: List[str] = []
        current: List[str] = []
        current_len = 0

        for sentence in sentences:
            s_len = len(sentence) + 1  # +1 for joining space
            if current_len + s_len > max_chars and current:
                windows.append(" ".join(current))
                if overlap > 0:
                    tail: List[str] = []
                    tail_len = 0
                    for s in reversed(current):
                        if tail_len + len(s) <= overlap:
                            tail.insert(0, s)
                            tail_len += len(s)
                        else:
                            break
                    current = tail
                    current_len = tail_len
                else:
                    current = []
                    current_len = 0
            current.append(sentence)
            current_len += s_len

        if current:
            windows.append(" ".join(current))

        return windows  # empty list is valid — callers must handle it

    @staticmethod
    def _stable_id(source: str, position: str, text: str) -> str:
        """Deterministic UUID from content hash — enables idempotent upserts."""
        payload = f"{source}|{position}|{text[:64]}"
        digest = hashlib.sha256(payload.encode()).hexdigest()[:32]
        return str(uuid.UUID(digest))
