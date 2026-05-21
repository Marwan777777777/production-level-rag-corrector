"""
test_retrieval.py — Unit tests for retrieval components
"""
import pytest
from app.core.retrieval.relevance import filter_by_relevance, mean_relevance_score, is_safety_critical


class TestRelevanceFilter:
    def test_filter_by_relevance(self):
        chunks = [
            {"id": "1", "text": "good", "rerank_score": 0.8},
            {"id": "2", "text": "bad", "rerank_score": 0.3},
            {"id": "3", "text": "ok", "score": 0.6},  # fallback to score
        ]
        passed = filter_by_relevance(chunks, threshold=0.5)
        assert len(passed) == 2
        assert passed[0]["id"] == "1"
        assert passed[1]["id"] == "3"

    def test_empty_chunks(self):
        assert filter_by_relevance([], threshold=0.5) == []

    def test_mean_relevance_score(self):
        chunks = [
            {"relevance_score": 0.8},
            {"relevance_score": 0.6},
        ]
        assert mean_relevance_score(chunks) == 0.7
        assert mean_relevance_score([]) == 0.0


class TestSafetyCritical:
    def test_medical_keywords(self):
        is_crit, reason = is_safety_critical("What are the symptoms of diabetes?")
        assert is_crit is True
        assert reason == "medical_domain"

    def test_legal_keywords(self):
        is_crit, reason = is_safety_critical("What is the liability for breach of contract?")
        assert is_crit is True
        assert reason == "legal_domain"

    def test_safe_query(self):
        is_crit, reason = is_safety_critical("What is the weather today?")
        assert is_crit is False
        assert reason == ""

    def test_caller_flagged(self):
        is_crit, reason = is_safety_critical("hello", caller_flagged=True)
        assert is_crit is True
        assert reason == "caller_flagged"
