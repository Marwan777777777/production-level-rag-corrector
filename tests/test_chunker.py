"""
test_chunker.py — Unit tests for HierarchicalChunker
"""
import pytest
from app.core.ingestion.chunker import HierarchicalChunker


class TestHierarchicalChunker:
    def test_basic_chunking(self):
        chunker = HierarchicalChunker(parent_size=100, child_size=25, overlap=5)
        text = "This is sentence one. This is sentence two. This is sentence three. " * 20
        chunks = chunker.chunk(text, source="test.txt", ingest_id="abc-123")

        assert len(chunks) > 0
        parents = [c for c in chunks if c["level"] == "parent"]
        children = [c for c in chunks if c["level"] == "child"]
        assert len(parents) > 0
        assert len(children) > 0

    def test_stable_ids(self):
        chunker = HierarchicalChunker()
        text = "Hello world. This is a test."
        chunks1 = chunker.chunk(text, source="a.txt", ingest_id="id1")
        chunks2 = chunker.chunk(text, source="a.txt", ingest_id="id1")

        # Same input should produce same IDs
        for c1, c2 in zip(chunks1, chunks2):
            assert c1["id"] == c2["id"]

    def test_empty_text(self):
        chunker = HierarchicalChunker()
        chunks = chunker.chunk("", source="empty.txt", ingest_id="id1")
        assert chunks == []

    def test_parent_child_relationship(self):
        chunker = HierarchicalChunker(parent_size=50, child_size=20, overlap=5)
        text = "Sentence one here. Sentence two there. Sentence three everywhere. " * 5
        chunks = chunker.chunk(text, source="rel.txt", ingest_id="id2")

        children = [c for c in chunks if c["level"] == "child"]
        for child in children:
            assert child["parent_id"] is not None
            assert child["parent_id"] != child["id"]
            assert "parent_text" in child
