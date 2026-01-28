"""Integration tests for HybridRanker with realistic search scenarios."""

import pytest
from src.knowledge_base.hybrid_ranker import HybridRanker
from src.knowledge_base.models import SearchResult


class TestHybridRankerIntegration:
    """Integration tests for HybridRanker with realistic scenarios."""

    def test_realistic_search_scenario(self):
        """Test hybrid ranking with realistic search results from both sources."""
        ranker = HybridRanker()
        
        # Simulate BM25 results for query "python machine learning"
        # BM25 favors exact keyword matches
        bm25_results = [
            SearchResult(
                chunk_id="chunk1",
                document_name="python_guide.txt",
                chunk_number=1,
                text="Python is a programming language widely used for machine learning.",
                score=0.0,
                bm25_score=15.5
            ),
            SearchResult(
                chunk_id="chunk2",
                document_name="ml_basics.txt",
                chunk_number=1,
                text="Machine learning algorithms can be implemented in Python.",
                score=0.0,
                bm25_score=14.2
            ),
            SearchResult(
                chunk_id="chunk3",
                document_name="data_science.txt",
                chunk_number=2,
                text="Python libraries like scikit-learn are popular for machine learning.",
                score=0.0,
                bm25_score=13.8
            ),
            SearchResult(
                chunk_id="chunk4",
                document_name="programming.txt",
                chunk_number=5,
                text="Python programming involves writing code in Python syntax.",
                score=0.0,
                bm25_score=8.5
            )
        ]
        
        # Simulate vector results for the same query
        # Vector search finds semantically similar content
        vector_results = [
            SearchResult(
                chunk_id="chunk2",
                document_name="ml_basics.txt",
                chunk_number=1,
                text="Machine learning algorithms can be implemented in Python.",
                score=0.0,
                vector_score=0.92
            ),
            SearchResult(
                chunk_id="chunk1",
                document_name="python_guide.txt",
                chunk_number=1,
                text="Python is a programming language widely used for machine learning.",
                score=0.0,
                vector_score=0.89
            ),
            SearchResult(
                chunk_id="chunk5",
                document_name="ai_overview.txt",
                chunk_number=3,
                text="Artificial intelligence and deep learning frameworks are built with Python.",
                score=0.0,
                vector_score=0.85
            ),
            SearchResult(
                chunk_id="chunk3",
                document_name="data_science.txt",
                chunk_number=2,
                text="Python libraries like scikit-learn are popular for machine learning.",
                score=0.0,
                vector_score=0.83
            )
        ]
        
        # Combine with equal weights
        combined = ranker.combine_results(bm25_results, vector_results, 0.5, 0.5)
        
        # Verify all unique chunks are present
        assert len(combined) == 5  # 4 from BM25 + 1 unique from vector
        
        # Verify chunks that appear in both have both scores
        chunk1 = next(r for r in combined if r.chunk_id == "chunk1")
        assert chunk1.bm25_score is not None
        assert chunk1.vector_score is not None
        
        chunk2 = next(r for r in combined if r.chunk_id == "chunk2")
        assert chunk2.bm25_score is not None
        assert chunk2.vector_score is not None
        
        # Verify chunks that appear in only one source
        chunk4 = next(r for r in combined if r.chunk_id == "chunk4")
        assert chunk4.bm25_score is not None
        assert chunk4.vector_score is None
        
        chunk5 = next(r for r in combined if r.chunk_id == "chunk5")
        assert chunk5.bm25_score is None
        assert chunk5.vector_score is not None
        
        # Verify results are sorted by combined score
        for i in range(len(combined) - 1):
            assert combined[i].score >= combined[i + 1].score
        
        # Chunks appearing in both should generally rank higher
        # (though this depends on the specific scores)
        top_chunk_ids = [r.chunk_id for r in combined[:2]]
        assert "chunk1" in top_chunk_ids or "chunk2" in top_chunk_ids

    def test_bm25_heavy_weighting(self):
        """Test that BM25-heavy weighting favors BM25 results."""
        ranker = HybridRanker()
        
        bm25_results = [
            SearchResult("c1", "doc1.txt", 1, "text1", 0.0, bm25_score=20.0),
            SearchResult("c2", "doc1.txt", 2, "text2", 0.0, bm25_score=10.0)
        ]
        
        vector_results = [
            SearchResult("c2", "doc1.txt", 2, "text2", 0.0, vector_score=0.95),
            SearchResult("c3", "doc2.txt", 1, "text3", 0.0, vector_score=0.90)
        ]
        
        # Heavy BM25 weight (0.8 vs 0.2)
        combined = ranker.combine_results(bm25_results, vector_results, 0.8, 0.2)
        
        # c1 has highest BM25 score, should rank first despite no vector score
        assert combined[0].chunk_id == "c1"

    def test_vector_heavy_weighting(self):
        """Test that vector-heavy weighting favors vector results."""
        ranker = HybridRanker()
        
        bm25_results = [
            SearchResult("c1", "doc1.txt", 1, "text1", 0.0, bm25_score=20.0),
            SearchResult("c2", "doc1.txt", 2, "text2", 0.0, bm25_score=10.0)
        ]
        
        vector_results = [
            SearchResult("c2", "doc1.txt", 2, "text2", 0.0, vector_score=0.95),
            SearchResult("c3", "doc2.txt", 1, "text3", 0.0, vector_score=0.90)
        ]
        
        # Heavy vector weight (0.2 vs 0.8)
        combined = ranker.combine_results(bm25_results, vector_results, 0.2, 0.8)
        
        # c2 appears in both with highest vector score (normalized to 1.0)
        # and gets contribution from both sources, should rank first
        assert combined[0].chunk_id == "c2"
        
        # c1 has high BM25 but no vector, should rank second with 0.2 weight
        assert combined[1].chunk_id == "c1"

    def test_equal_weighting_balances_sources(self):
        """Test that equal weighting balances both sources."""
        ranker = HybridRanker()
        
        # c1: high BM25 (normalized to 1.0), no vector
        # c2: low BM25 (normalized to 0.0), high vector (normalized to 1.0)
        # c3: no BM25, low vector (normalized to 0.0)
        bm25_results = [
            SearchResult("c1", "doc1.txt", 1, "text1", 0.0, bm25_score=20.0),
            SearchResult("c2", "doc1.txt", 2, "text2", 0.0, bm25_score=10.0)
        ]
        
        vector_results = [
            SearchResult("c2", "doc1.txt", 2, "text2", 0.0, vector_score=0.95),
            SearchResult("c3", "doc2.txt", 1, "text3", 0.0, vector_score=0.90)
        ]
        
        # Equal weights
        combined = ranker.combine_results(bm25_results, vector_results, 0.5, 0.5)
        
        # With equal weights:
        # c1: 0.5 * 1.0 + 0.5 * 0 = 0.5
        # c2: 0.5 * 0.0 + 0.5 * 1.0 = 0.5
        # c3: 0.5 * 0 + 0.5 * 0.0 = 0.0
        # c1 and c2 should tie at 0.5 (order may vary)
        top_two = [combined[0].chunk_id, combined[1].chunk_id]
        assert "c1" in top_two
        assert "c2" in top_two
        assert combined[2].chunk_id == "c3"

    def test_many_results_from_both_sources(self):
        """Test handling many results from both sources."""
        ranker = HybridRanker()
        
        # Create 10 BM25 results with decreasing scores
        bm25_results = [
            SearchResult(
                chunk_id=f"chunk{i}",
                document_name=f"doc{i}.txt",
                chunk_number=1,
                text=f"text {i}",
                score=0.0,
                bm25_score=20.0 - i
            )
            for i in range(10)
        ]
        
        # Create 10 vector results with decreasing scores
        # Some overlap with BM25 results
        vector_results = [
            SearchResult(
                chunk_id=f"chunk{i}",
                document_name=f"doc{i}.txt",
                chunk_number=1,
                text=f"text {i}",
                score=0.0,
                vector_score=0.95 - (i * 0.05)
            )
            for i in range(5, 15)
        ]
        
        combined = ranker.combine_results(bm25_results, vector_results, 0.5, 0.5)
        
        # Should have 15 unique chunks (0-14)
        assert len(combined) == 15
        
        # Verify all are sorted
        for i in range(len(combined) - 1):
            assert combined[i].score >= combined[i + 1].score
        
        # Chunks 5-9 appear in both, should generally rank higher
        overlapping_chunks = [f"chunk{i}" for i in range(5, 10)]
        top_half = [r.chunk_id for r in combined[:8]]
        
        # At least some overlapping chunks should be in top half
        overlap_in_top = sum(1 for c in overlapping_chunks if c in top_half)
        assert overlap_in_top >= 3

    def test_score_ranges_preserved(self):
        """Test that combined scores are in valid range."""
        ranker = HybridRanker()
        
        bm25_results = [
            SearchResult("c1", "doc.txt", 1, "text1", 0.0, bm25_score=100.0),
            SearchResult("c2", "doc.txt", 2, "text2", 0.0, bm25_score=50.0),
            SearchResult("c3", "doc.txt", 3, "text3", 0.0, bm25_score=1.0)
        ]
        
        vector_results = [
            SearchResult("c1", "doc.txt", 1, "text1", 0.0, vector_score=0.99),
            SearchResult("c2", "doc.txt", 2, "text2", 0.0, vector_score=0.50),
            SearchResult("c4", "doc.txt", 4, "text4", 0.0, vector_score=0.01)
        ]
        
        combined = ranker.combine_results(bm25_results, vector_results, 0.5, 0.5)
        
        # All combined scores should be between 0 and 1 (since weights sum to 1)
        for result in combined:
            assert 0.0 <= result.score <= 1.0
