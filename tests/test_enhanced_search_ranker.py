"""Unit tests for EnhancedSearchRanker."""

import pytest
from src.knowledge_base.enhanced_search_ranker import EnhancedSearchRanker
from src.knowledge_base.models import SearchResult


class TestEnhancedSearchRanker:
    """Test suite for EnhancedSearchRanker class."""

    def test_initialization(self):
        """Test ranker initialization with default and custom thresholds."""
        # Default threshold
        ranker = EnhancedSearchRanker()
        assert ranker.score_threshold == 0.5
        
        # Custom threshold
        ranker = EnhancedSearchRanker(score_threshold=0.7)
        assert ranker.score_threshold == 0.7

    def test_filter_by_threshold_basic(self):
        """Test basic score threshold filtering."""
        ranker = EnhancedSearchRanker(score_threshold=0.5)
        
        results = [
            SearchResult(
                chunk_id="chunk1",
                document_name="doc1.pdf",
                chunk_number=1,
                text="text1",
                score=0.8,
                document_id="doc1"
            ),
            SearchResult(
                chunk_id="chunk2",
                document_name="doc1.pdf",
                chunk_number=2,
                text="text2",
                score=0.3,
                document_id="doc1"
            ),
            SearchResult(
                chunk_id="chunk3",
                document_name="doc2.pdf",
                chunk_number=1,
                text="text3",
                score=0.6,
                document_id="doc2"
            ),
        ]
        
        filtered = ranker.filter_by_threshold(results)
        
        assert len(filtered) == 2
        assert filtered[0].chunk_id == "chunk1"
        assert filtered[1].chunk_id == "chunk3"

    def test_filter_by_threshold_exact_threshold(self):
        """Test that results exactly at threshold are included."""
        ranker = EnhancedSearchRanker(score_threshold=0.5)
        
        results = [
            SearchResult(
                chunk_id="chunk1",
                document_name="doc1.pdf",
                chunk_number=1,
                text="text1",
                score=0.5,
                document_id="doc1"
            ),
        ]
        
        filtered = ranker.filter_by_threshold(results)
        
        assert len(filtered) == 1
        assert filtered[0].chunk_id == "chunk1"

    def test_filter_by_threshold_null_scores(self):
        """Test that null scores are excluded."""
        ranker = EnhancedSearchRanker(score_threshold=0.5)
        
        results = [
            SearchResult(
                chunk_id="chunk1",
                document_name="doc1.pdf",
                chunk_number=1,
                text="text1",
                score=0.8,
                document_id="doc1"
            ),
            SearchResult(
                chunk_id="chunk2",
                document_name="doc1.pdf",
                chunk_number=2,
                text="text2",
                score=None,
                document_id="doc1"
            ),
        ]
        
        filtered = ranker.filter_by_threshold(results)
        
        assert len(filtered) == 1
        assert filtered[0].chunk_id == "chunk1"

    def test_filter_by_threshold_empty_input(self):
        """Test filtering with empty input."""
        ranker = EnhancedSearchRanker(score_threshold=0.5)
        
        filtered = ranker.filter_by_threshold([])
        
        assert len(filtered) == 0

    def test_filter_by_threshold_all_below(self):
        """Test filtering when all results are below threshold."""
        ranker = EnhancedSearchRanker(score_threshold=0.5)
        
        results = [
            SearchResult(
                chunk_id="chunk1",
                document_name="doc1.pdf",
                chunk_number=1,
                text="text1",
                score=0.3,
                document_id="doc1"
            ),
            SearchResult(
                chunk_id="chunk2",
                document_name="doc1.pdf",
                chunk_number=2,
                text="text2",
                score=0.2,
                document_id="doc1"
            ),
        ]
        
        filtered = ranker.filter_by_threshold(results)
        
        assert len(filtered) == 0

    def test_group_by_document_basic(self):
        """Test basic document grouping."""
        ranker = EnhancedSearchRanker()
        
        results = [
            SearchResult(
                chunk_id="chunk1",
                document_name="doc1.pdf",
                chunk_number=1,
                text="text1",
                score=0.8,
                document_id="doc1"
            ),
            SearchResult(
                chunk_id="chunk2",
                document_name="doc1.pdf",
                chunk_number=2,
                text="text2",
                score=0.7,
                document_id="doc1"
            ),
            SearchResult(
                chunk_id="chunk3",
                document_name="doc2.pdf",
                chunk_number=1,
                text="text3",
                score=0.6,
                document_id="doc2"
            ),
        ]
        
        grouped = ranker.group_by_document(results)
        
        assert len(grouped) == 2
        assert len(grouped["doc1"]) == 2
        assert len(grouped["doc2"]) == 1
        assert grouped["doc1"][0].chunk_id == "chunk1"
        assert grouped["doc1"][1].chunk_id == "chunk2"
        assert grouped["doc2"][0].chunk_id == "chunk3"

    def test_group_by_document_missing_doc_id(self):
        """Test grouping with missing document_id."""
        ranker = EnhancedSearchRanker()
        
        results = [
            SearchResult(
                chunk_id="chunk1",
                document_name="doc1.pdf",
                chunk_number=1,
                text="text1",
                score=0.8,
                document_id="doc1"
            ),
            SearchResult(
                chunk_id="chunk2",
                document_name="doc1.pdf",
                chunk_number=2,
                text="text2",
                score=0.7,
                document_id=None
            ),
        ]
        
        grouped = ranker.group_by_document(results)
        
        assert len(grouped) == 1
        assert len(grouped["doc1"]) == 1
        assert grouped["doc1"][0].chunk_id == "chunk1"

    def test_group_by_document_empty_input(self):
        """Test grouping with empty input."""
        ranker = EnhancedSearchRanker()
        
        grouped = ranker.group_by_document([])
        
        assert len(grouped) == 0

    def test_compute_document_scores_basic(self):
        """Test document score computation using max."""
        ranker = EnhancedSearchRanker()
        
        grouped = {
            "doc1": [
                SearchResult(
                    chunk_id="chunk1",
                    document_name="doc1.pdf",
                    chunk_number=1,
                    text="text1",
                    score=0.8,
                    document_id="doc1"
                ),
                SearchResult(
                    chunk_id="chunk2",
                    document_name="doc1.pdf",
                    chunk_number=2,
                    text="text2",
                    score=0.6,
                    document_id="doc1"
                ),
            ],
            "doc2": [
                SearchResult(
                    chunk_id="chunk3",
                    document_name="doc2.pdf",
                    chunk_number=1,
                    text="text3",
                    score=0.9,
                    document_id="doc2"
                ),
            ],
        }
        
        doc_scores = ranker.compute_document_scores(grouped)
        
        assert len(doc_scores) == 2
        assert doc_scores["doc1"] == 0.8
        assert doc_scores["doc2"] == 0.9

    def test_compute_document_scores_single_chunk(self):
        """Test score computation for document with single chunk."""
        ranker = EnhancedSearchRanker()
        
        grouped = {
            "doc1": [
                SearchResult(
                    chunk_id="chunk1",
                    document_name="doc1.pdf",
                    chunk_number=1,
                    text="text1",
                    score=0.75,
                    document_id="doc1"
                ),
            ],
        }
        
        doc_scores = ranker.compute_document_scores(grouped)
        
        assert doc_scores["doc1"] == 0.75

    def test_compute_document_scores_empty_input(self):
        """Test score computation with empty input."""
        ranker = EnhancedSearchRanker()
        
        doc_scores = ranker.compute_document_scores({})
        
        assert len(doc_scores) == 0

    def test_sort_documents_basic(self):
        """Test document sorting by score."""
        ranker = EnhancedSearchRanker()
        
        doc_scores = {
            "doc1": 0.6,
            "doc2": 0.9,
            "doc3": 0.7,
        }
        
        sorted_docs = ranker.sort_documents(doc_scores)
        
        assert len(sorted_docs) == 3
        assert sorted_docs[0] == ("doc2", 0.9)
        assert sorted_docs[1] == ("doc3", 0.7)
        assert sorted_docs[2] == ("doc1", 0.6)

    def test_sort_documents_single_document(self):
        """Test sorting with single document."""
        ranker = EnhancedSearchRanker()
        
        doc_scores = {"doc1": 0.8}
        
        sorted_docs = ranker.sort_documents(doc_scores)
        
        assert len(sorted_docs) == 1
        assert sorted_docs[0] == ("doc1", 0.8)

    def test_sort_documents_empty_input(self):
        """Test sorting with empty input."""
        ranker = EnhancedSearchRanker()
        
        sorted_docs = ranker.sort_documents({})
        
        assert len(sorted_docs) == 0

    def test_sort_chunks_within_document_basic(self):
        """Test chunk sorting by score."""
        ranker = EnhancedSearchRanker()
        
        chunks = [
            SearchResult(
                chunk_id="chunk1",
                document_name="doc1.pdf",
                chunk_number=1,
                text="text1",
                score=0.6,
                document_id="doc1"
            ),
            SearchResult(
                chunk_id="chunk2",
                document_name="doc1.pdf",
                chunk_number=2,
                text="text2",
                score=0.9,
                document_id="doc1"
            ),
            SearchResult(
                chunk_id="chunk3",
                document_name="doc1.pdf",
                chunk_number=3,
                text="text3",
                score=0.7,
                document_id="doc1"
            ),
        ]
        
        sorted_chunks = ranker.sort_chunks_within_document(chunks)
        
        assert len(sorted_chunks) == 3
        assert sorted_chunks[0].chunk_id == "chunk2"
        assert sorted_chunks[1].chunk_id == "chunk3"
        assert sorted_chunks[2].chunk_id == "chunk1"

    def test_sort_chunks_within_document_null_scores(self):
        """Test chunk sorting with null scores."""
        ranker = EnhancedSearchRanker()
        
        chunks = [
            SearchResult(
                chunk_id="chunk1",
                document_name="doc1.pdf",
                chunk_number=1,
                text="text1",
                score=0.6,
                document_id="doc1"
            ),
            SearchResult(
                chunk_id="chunk2",
                document_name="doc1.pdf",
                chunk_number=2,
                text="text2",
                score=None,
                document_id="doc1"
            ),
        ]
        
        sorted_chunks = ranker.sort_chunks_within_document(chunks)
        
        assert len(sorted_chunks) == 2
        assert sorted_chunks[0].chunk_id == "chunk1"
        assert sorted_chunks[1].chunk_id == "chunk2"

    def test_rank_results_full_pipeline(self):
        """Test complete ranking pipeline."""
        ranker = EnhancedSearchRanker(score_threshold=0.5)
        
        results = [
            SearchResult(
                chunk_id="chunk1",
                document_name="doc1.pdf",
                chunk_number=1,
                text="text1",
                score=0.8,
                document_id="doc1"
            ),
            SearchResult(
                chunk_id="chunk2",
                document_name="doc1.pdf",
                chunk_number=2,
                text="text2",
                score=0.6,
                document_id="doc1"
            ),
            SearchResult(
                chunk_id="chunk3",
                document_name="doc2.pdf",
                chunk_number=1,
                text="text3",
                score=0.9,
                document_id="doc2"
            ),
            SearchResult(
                chunk_id="chunk4",
                document_name="doc2.pdf",
                chunk_number=2,
                text="text4",
                score=0.3,  # Below threshold
                document_id="doc2"
            ),
            SearchResult(
                chunk_id="chunk5",
                document_name="doc3.pdf",
                chunk_number=1,
                text="text5",
                score=0.2,  # Below threshold
                document_id="doc3"
            ),
        ]
        
        ranked = ranker.rank_results(results)
        
        # Check structure
        assert 'documents' in ranked
        assert 'chunks_by_doc' in ranked
        
        # Check documents (doc3 should be excluded as all chunks below threshold)
        assert len(ranked['documents']) == 2
        
        # Documents should be sorted by score (doc2: 0.9, doc1: 0.8)
        assert ranked['documents'][0]['doc_id'] == "doc2"
        assert ranked['documents'][0]['aggregated_score'] == 0.9
        assert ranked['documents'][0]['chunk_count'] == 1  # chunk4 filtered out
        
        assert ranked['documents'][1]['doc_id'] == "doc1"
        assert ranked['documents'][1]['aggregated_score'] == 0.8
        assert ranked['documents'][1]['chunk_count'] == 2
        
        # Check chunks_by_doc
        assert len(ranked['chunks_by_doc']) == 2
        
        # doc1 chunks should be sorted by score (chunk1: 0.8, chunk2: 0.6)
        assert len(ranked['chunks_by_doc']['doc1']) == 2
        assert ranked['chunks_by_doc']['doc1'][0].chunk_id == "chunk1"
        assert ranked['chunks_by_doc']['doc1'][1].chunk_id == "chunk2"
        
        # doc2 should only have chunk3 (chunk4 filtered out)
        assert len(ranked['chunks_by_doc']['doc2']) == 1
        assert ranked['chunks_by_doc']['doc2'][0].chunk_id == "chunk3"

    def test_rank_results_empty_input(self):
        """Test ranking with empty input."""
        ranker = EnhancedSearchRanker()
        
        ranked = ranker.rank_results([])
        
        assert ranked['documents'] == []
        assert ranked['chunks_by_doc'] == {}

    def test_rank_results_all_below_threshold(self):
        """Test ranking when all results are below threshold."""
        ranker = EnhancedSearchRanker(score_threshold=0.5)
        
        results = [
            SearchResult(
                chunk_id="chunk1",
                document_name="doc1.pdf",
                chunk_number=1,
                text="text1",
                score=0.3,
                document_id="doc1"
            ),
            SearchResult(
                chunk_id="chunk2",
                document_name="doc1.pdf",
                chunk_number=2,
                text="text2",
                score=0.2,
                document_id="doc1"
            ),
        ]
        
        ranked = ranker.rank_results(results)
        
        assert ranked['documents'] == []
        assert ranked['chunks_by_doc'] == {}

    def test_rank_results_document_exclusion(self):
        """Test that documents with all chunks below threshold are excluded."""
        ranker = EnhancedSearchRanker(score_threshold=0.5)
        
        results = [
            SearchResult(
                chunk_id="chunk1",
                document_name="doc1.pdf",
                chunk_number=1,
                text="text1",
                score=0.8,
                document_id="doc1"
            ),
            SearchResult(
                chunk_id="chunk2",
                document_name="doc2.pdf",
                chunk_number=1,
                text="text2",
                score=0.3,
                document_id="doc2"
            ),
            SearchResult(
                chunk_id="chunk3",
                document_name="doc2.pdf",
                chunk_number=2,
                text="text3",
                score=0.4,
                document_id="doc2"
            ),
        ]
        
        ranked = ranker.rank_results(results)
        
        # Only doc1 should be in results (doc2 has all chunks below threshold)
        assert len(ranked['documents']) == 1
        assert ranked['documents'][0]['doc_id'] == "doc1"
        assert 'doc2' not in ranked['chunks_by_doc']

    def test_rank_results_multiple_documents_same_score(self):
        """Test ranking with multiple documents having same aggregated score."""
        ranker = EnhancedSearchRanker(score_threshold=0.5)
        
        results = [
            SearchResult(
                chunk_id="chunk1",
                document_name="doc1.pdf",
                chunk_number=1,
                text="text1",
                score=0.8,
                document_id="doc1"
            ),
            SearchResult(
                chunk_id="chunk2",
                document_name="doc2.pdf",
                chunk_number=1,
                text="text2",
                score=0.8,
                document_id="doc2"
            ),
        ]
        
        ranked = ranker.rank_results(results)
        
        # Both documents should be present with same score
        assert len(ranked['documents']) == 2
        assert ranked['documents'][0]['aggregated_score'] == 0.8
        assert ranked['documents'][1]['aggregated_score'] == 0.8
