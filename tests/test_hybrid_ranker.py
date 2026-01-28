"""Unit tests for HybridRanker class."""

import pytest
from src.knowledge_base.hybrid_ranker import HybridRanker
from src.knowledge_base.models import SearchResult


class TestHybridRanker:
    """Test suite for HybridRanker class."""

    def test_combine_results_with_both_sources(self):
        """Test combining results when chunks appear in both BM25 and vector results."""
        ranker = HybridRanker()
        
        # Create BM25 results
        bm25_results = [
            SearchResult(
                chunk_id="chunk1",
                document_name="doc1.txt",
                chunk_number=1,
                text="Python programming",
                score=0.0,  # Will be recalculated
                bm25_score=10.0
            ),
            SearchResult(
                chunk_id="chunk2",
                document_name="doc1.txt",
                chunk_number=2,
                text="Machine learning",
                score=0.0,
                bm25_score=5.0
            )
        ]
        
        # Create vector results (chunk1 appears in both)
        vector_results = [
            SearchResult(
                chunk_id="chunk1",
                document_name="doc1.txt",
                chunk_number=1,
                text="Python programming",
                score=0.0,
                vector_score=0.9
            ),
            SearchResult(
                chunk_id="chunk3",
                document_name="doc2.txt",
                chunk_number=1,
                text="Data science",
                score=0.0,
                vector_score=0.7
            )
        ]
        
        # Combine with equal weights
        combined = ranker.combine_results(bm25_results, vector_results, 0.5, 0.5)
        
        # Verify results
        assert len(combined) == 3  # Three unique chunks
        assert all(isinstance(r, SearchResult) for r in combined)
        
        # chunk1 should have both scores
        chunk1 = next(r for r in combined if r.chunk_id == "chunk1")
        assert chunk1.bm25_score == 10.0
        assert chunk1.vector_score == 0.9
        
        # chunk2 should only have BM25 score
        chunk2 = next(r for r in combined if r.chunk_id == "chunk2")
        assert chunk2.bm25_score == 5.0
        assert chunk2.vector_score is None
        
        # chunk3 should only have vector score
        chunk3 = next(r for r in combined if r.chunk_id == "chunk3")
        assert chunk3.bm25_score is None
        assert chunk3.vector_score == 0.7

    def test_combine_results_sorted_descending(self):
        """Test that combined results are sorted by score in descending order."""
        ranker = HybridRanker()
        
        bm25_results = [
            SearchResult("c1", "doc.txt", 1, "text1", 0.0, bm25_score=10.0),
            SearchResult("c2", "doc.txt", 2, "text2", 0.0, bm25_score=20.0),
            SearchResult("c3", "doc.txt", 3, "text3", 0.0, bm25_score=15.0)
        ]
        
        vector_results = []
        
        combined = ranker.combine_results(bm25_results, vector_results, 1.0, 0.0)
        
        # Verify descending order
        for i in range(len(combined) - 1):
            assert combined[i].score >= combined[i + 1].score

    def test_combine_results_with_weights(self):
        """Test that weights are applied correctly."""
        ranker = HybridRanker()
        
        # Single chunk in both results with same normalized score
        bm25_results = [
            SearchResult("c1", "doc.txt", 1, "text", 0.0, bm25_score=10.0)
        ]
        
        vector_results = [
            SearchResult("c1", "doc.txt", 1, "text", 0.0, vector_score=0.8)
        ]
        
        # With equal weights, combined score should be 1.0 (0.5 * 1.0 + 0.5 * 1.0)
        combined = ranker.combine_results(bm25_results, vector_results, 0.5, 0.5)
        assert len(combined) == 1
        assert combined[0].score == 1.0
        
        # With BM25 weight = 0.7, vector weight = 0.3
        combined = ranker.combine_results(bm25_results, vector_results, 0.7, 0.3)
        assert len(combined) == 1
        assert combined[0].score == 1.0  # 0.7 * 1.0 + 0.3 * 1.0

    def test_combine_results_empty_bm25(self):
        """Test combining when BM25 results are empty."""
        ranker = HybridRanker()
        
        bm25_results = []
        vector_results = [
            SearchResult("c1", "doc.txt", 1, "text1", 0.0, vector_score=0.9),
            SearchResult("c2", "doc.txt", 2, "text2", 0.0, vector_score=0.7)
        ]
        
        combined = ranker.combine_results(bm25_results, vector_results, 0.5, 0.5)
        
        assert len(combined) == 2
        assert all(r.bm25_score is None for r in combined)
        assert all(r.vector_score is not None for r in combined)

    def test_combine_results_empty_vector(self):
        """Test combining when vector results are empty."""
        ranker = HybridRanker()
        
        bm25_results = [
            SearchResult("c1", "doc.txt", 1, "text1", 0.0, bm25_score=10.0),
            SearchResult("c2", "doc.txt", 2, "text2", 0.0, bm25_score=5.0)
        ]
        vector_results = []
        
        combined = ranker.combine_results(bm25_results, vector_results, 0.5, 0.5)
        
        assert len(combined) == 2
        assert all(r.bm25_score is not None for r in combined)
        assert all(r.vector_score is None for r in combined)

    def test_combine_results_both_empty(self):
        """Test combining when both result sets are empty."""
        ranker = HybridRanker()
        
        combined = ranker.combine_results([], [], 0.5, 0.5)
        
        assert len(combined) == 0

    def test_normalize_scores_basic(self):
        """Test score normalization with basic values."""
        ranker = HybridRanker()
        
        results = [
            SearchResult("c1", "doc.txt", 1, "text", 0.0, bm25_score=10.0),
            SearchResult("c2", "doc.txt", 2, "text", 0.0, bm25_score=20.0),
            SearchResult("c3", "doc.txt", 3, "text", 0.0, bm25_score=15.0)
        ]
        
        normalized = ranker._normalize_scores(results, 'bm25_score')
        
        assert len(normalized) == 3
        assert normalized[0] == 0.0  # (10 - 10) / (20 - 10) = 0
        assert normalized[1] == 1.0  # (20 - 10) / (20 - 10) = 1
        assert normalized[2] == 0.5  # (15 - 10) / (20 - 10) = 0.5

    def test_normalize_scores_all_same(self):
        """Test normalization when all scores are identical."""
        ranker = HybridRanker()
        
        results = [
            SearchResult("c1", "doc.txt", 1, "text", 0.0, bm25_score=5.0),
            SearchResult("c2", "doc.txt", 2, "text", 0.0, bm25_score=5.0),
            SearchResult("c3", "doc.txt", 3, "text", 0.0, bm25_score=5.0)
        ]
        
        normalized = ranker._normalize_scores(results, 'bm25_score')
        
        # When all scores are the same, should return 1.0 for all
        assert all(score == 1.0 for score in normalized)

    def test_normalize_scores_empty_list(self):
        """Test normalization with empty list."""
        ranker = HybridRanker()
        
        normalized = ranker._normalize_scores([], 'bm25_score')
        
        assert normalized == []

    def test_normalize_scores_single_result(self):
        """Test normalization with single result."""
        ranker = HybridRanker()
        
        results = [
            SearchResult("c1", "doc.txt", 1, "text", 0.0, bm25_score=10.0)
        ]
        
        normalized = ranker._normalize_scores(results, 'bm25_score')
        
        # Single score should normalize to 1.0
        assert normalized == [1.0]

    def test_normalize_scores_with_none_values(self):
        """Test normalization handles None values by treating them as 0.0."""
        ranker = HybridRanker()
        
        results = [
            SearchResult("c1", "doc.txt", 1, "text", 0.0, bm25_score=10.0),
            SearchResult("c2", "doc.txt", 2, "text", 0.0, bm25_score=None),
            SearchResult("c3", "doc.txt", 3, "text", 0.0, bm25_score=20.0)
        ]
        
        normalized = ranker._normalize_scores(results, 'bm25_score')
        
        assert len(normalized) == 3
        # None is treated as 0.0, so: (10-0)/(20-0)=0.5, (0-0)/(20-0)=0.0, (20-0)/(20-0)=1.0
        assert normalized[0] == 0.5
        assert normalized[1] == 0.0
        assert normalized[2] == 1.0

    def test_combine_preserves_metadata(self):
        """Test that document name, chunk number, and text are preserved."""
        ranker = HybridRanker()
        
        bm25_results = [
            SearchResult(
                chunk_id="chunk1",
                document_name="important_doc.txt",
                chunk_number=42,
                text="This is important content",
                score=0.0,
                bm25_score=10.0
            )
        ]
        
        vector_results = []
        
        combined = ranker.combine_results(bm25_results, vector_results, 1.0, 0.0)
        
        assert len(combined) == 1
        result = combined[0]
        assert result.chunk_id == "chunk1"
        assert result.document_name == "important_doc.txt"
        assert result.chunk_number == 42
        assert result.text == "This is important content"
