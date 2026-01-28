"""Unit tests for SearchEngine class."""

import pytest
from unittest.mock import Mock, MagicMock, patch
from src.knowledge_base.search_engine import SearchEngine
from src.knowledge_base.models import SearchResult
from src.knowledge_base.config import SearchConfig


class TestSearchEngine:
    """Test suite for SearchEngine class."""

    @pytest.fixture
    def mock_neo4j_client(self):
        """Create a mock Neo4j client."""
        return Mock()

    @pytest.fixture
    def mock_embedding_client(self):
        """Create a mock embedding client."""
        return Mock()

    @pytest.fixture
    def mock_hybrid_ranker(self):
        """Create a mock hybrid ranker."""
        return Mock()

    @pytest.fixture
    def search_engine(self, mock_neo4j_client, mock_embedding_client, mock_hybrid_ranker, search_config):
        """Create a SearchEngine instance with mocked dependencies."""
        return SearchEngine(
            neo4j_client=mock_neo4j_client,
            embedding_client=mock_embedding_client,
            hybrid_ranker=mock_hybrid_ranker,
            config=search_config
        )

    def test_search_basic_functionality(self, search_engine, mock_embedding_client, mock_neo4j_client, mock_hybrid_ranker):
        """Test basic search functionality with valid query."""
        # Setup mocks
        query = "Python programming"
        query_vector = [0.1] * 4096
        
        bm25_results = [
            SearchResult("c1", "doc1.txt", 1, "Python is great", 10.0, bm25_score=10.0)
        ]
        vector_results = [
            SearchResult("c2", "doc2.txt", 1, "Programming in Python", 0.9, vector_score=0.9)
        ]
        combined_results = [
            SearchResult("c1", "doc1.txt", 1, "Python is great", 0.95, bm25_score=10.0, vector_score=0.85),
            SearchResult("c2", "doc2.txt", 1, "Programming in Python", 0.9, vector_score=0.9)
        ]
        
        mock_embedding_client.generate_embedding.return_value = query_vector
        mock_neo4j_client.bm25_search.return_value = bm25_results
        mock_neo4j_client.vector_search.return_value = vector_results
        mock_hybrid_ranker.combine_results.return_value = combined_results
        
        # Execute search
        results = search_engine.search(query)
        
        # Verify calls
        mock_embedding_client.generate_embedding.assert_called_once_with(query)
        mock_neo4j_client.bm25_search.assert_called_once_with(query, 10)
        mock_neo4j_client.vector_search.assert_called_once_with(query_vector, 10)
        mock_hybrid_ranker.combine_results.assert_called_once()
        
        # Verify results
        assert len(results) == 2
        assert results[0].chunk_id == "c1"
        assert results[1].chunk_id == "c2"

    def test_search_empty_query_raises_error(self, search_engine):
        """Test that empty query raises ValueError."""
        with pytest.raises(ValueError, match="Search query cannot be empty"):
            search_engine.search("")
        
        with pytest.raises(ValueError, match="Search query cannot be empty"):
            search_engine.search("   ")
        
        with pytest.raises(ValueError, match="Search query cannot be empty"):
            search_engine.search(None)

    def test_search_embedding_generation_failure(self, search_engine, mock_embedding_client):
        """Test handling of embedding generation failure."""
        mock_embedding_client.generate_embedding.side_effect = ConnectionError("Ollama unavailable")
        
        with pytest.raises(ConnectionError, match="Ollama unavailable"):
            search_engine.search("test query")

    def test_search_bm25_failure(self, search_engine, mock_embedding_client, mock_neo4j_client):
        """Test handling of BM25 search failure."""
        mock_embedding_client.generate_embedding.return_value = [0.1] * 4096
        mock_neo4j_client.bm25_search.side_effect = RuntimeError("BM25 search failed")
        mock_neo4j_client.vector_search.return_value = []
        
        with pytest.raises(RuntimeError, match="Search execution failed"):
            search_engine.search("test query")

    def test_search_vector_failure(self, search_engine, mock_embedding_client, mock_neo4j_client):
        """Test handling of vector search failure."""
        mock_embedding_client.generate_embedding.return_value = [0.1] * 4096
        mock_neo4j_client.bm25_search.return_value = []
        mock_neo4j_client.vector_search.side_effect = RuntimeError("Vector search failed")
        
        with pytest.raises(RuntimeError, match="Search execution failed"):
            search_engine.search("test query")

    def test_search_parallel_execution(self, search_engine, mock_embedding_client, mock_neo4j_client, mock_hybrid_ranker):
        """Test that BM25 and vector searches execute in parallel."""
        query = "test query"
        query_vector = [0.1] * 4096
        
        # Track call order
        call_order = []
        
        def bm25_side_effect(*args):
            call_order.append("bm25")
            return []
        
        def vector_side_effect(*args):
            call_order.append("vector")
            return []
        
        mock_embedding_client.generate_embedding.return_value = query_vector
        mock_neo4j_client.bm25_search.side_effect = bm25_side_effect
        mock_neo4j_client.vector_search.side_effect = vector_side_effect
        mock_hybrid_ranker.combine_results.return_value = []
        
        # Execute search
        search_engine.search(query)
        
        # Both searches should have been called
        assert "bm25" in call_order
        assert "vector" in call_order

    def test_search_respects_limit(self, search_engine, mock_embedding_client, mock_neo4j_client, mock_hybrid_ranker):
        """Test that search respects the configured limit."""
        query = "test query"
        query_vector = [0.1] * 4096
        
        # Create more results than the limit
        many_results = [
            SearchResult(f"c{i}", "doc.txt", i, f"text{i}", float(i), bm25_score=float(i))
            for i in range(20)
        ]
        
        mock_embedding_client.generate_embedding.return_value = query_vector
        mock_neo4j_client.bm25_search.return_value = []
        mock_neo4j_client.vector_search.return_value = []
        mock_hybrid_ranker.combine_results.return_value = many_results
        
        # Execute search (limit is 10 from search_config)
        results = search_engine.search(query)
        
        # Should only return 10 results
        assert len(results) == 10

    def test_search_with_custom_weights(self, mock_neo4j_client, mock_embedding_client, mock_hybrid_ranker):
        """Test search with custom BM25 and vector weights."""
        custom_config = SearchConfig(
            bm25_weight=0.7,
            vector_weight=0.3,
            limit=5
        )
        
        search_engine = SearchEngine(
            neo4j_client=mock_neo4j_client,
            embedding_client=mock_embedding_client,
            hybrid_ranker=mock_hybrid_ranker,
            config=custom_config
        )
        
        query = "test query"
        query_vector = [0.1] * 4096
        
        mock_embedding_client.generate_embedding.return_value = query_vector
        mock_neo4j_client.bm25_search.return_value = []
        mock_neo4j_client.vector_search.return_value = []
        mock_hybrid_ranker.combine_results.return_value = []
        
        # Execute search
        search_engine.search(query)
        
        # Verify weights were passed to ranker
        call_args = mock_hybrid_ranker.combine_results.call_args
        assert call_args.kwargs['bm25_weight'] == 0.7
        assert call_args.kwargs['vector_weight'] == 0.3

    def test_search_empty_results(self, search_engine, mock_embedding_client, mock_neo4j_client, mock_hybrid_ranker):
        """Test search when no results are found."""
        query = "nonexistent query"
        query_vector = [0.1] * 4096
        
        mock_embedding_client.generate_embedding.return_value = query_vector
        mock_neo4j_client.bm25_search.return_value = []
        mock_neo4j_client.vector_search.return_value = []
        mock_hybrid_ranker.combine_results.return_value = []
        
        # Execute search
        results = search_engine.search(query)
        
        # Should return empty list
        assert results == []

    def test_search_only_bm25_results(self, search_engine, mock_embedding_client, mock_neo4j_client, mock_hybrid_ranker):
        """Test search when only BM25 returns results."""
        query = "test query"
        query_vector = [0.1] * 4096
        
        bm25_results = [
            SearchResult("c1", "doc.txt", 1, "text", 10.0, bm25_score=10.0)
        ]
        
        mock_embedding_client.generate_embedding.return_value = query_vector
        mock_neo4j_client.bm25_search.return_value = bm25_results
        mock_neo4j_client.vector_search.return_value = []
        mock_hybrid_ranker.combine_results.return_value = bm25_results
        
        # Execute search
        results = search_engine.search(query)
        
        # Should return BM25 results
        assert len(results) == 1
        assert results[0].bm25_score == 10.0

    def test_search_only_vector_results(self, search_engine, mock_embedding_client, mock_neo4j_client, mock_hybrid_ranker):
        """Test search when only vector search returns results."""
        query = "test query"
        query_vector = [0.1] * 4096
        
        vector_results = [
            SearchResult("c1", "doc.txt", 1, "text", 0.9, vector_score=0.9)
        ]
        
        mock_embedding_client.generate_embedding.return_value = query_vector
        mock_neo4j_client.bm25_search.return_value = []
        mock_neo4j_client.vector_search.return_value = vector_results
        mock_hybrid_ranker.combine_results.return_value = vector_results
        
        # Execute search
        results = search_engine.search(query)
        
        # Should return vector results
        assert len(results) == 1
        assert results[0].vector_score == 0.9

    def test_search_ranker_failure(self, search_engine, mock_embedding_client, mock_neo4j_client, mock_hybrid_ranker):
        """Test handling of ranker failure."""
        query = "test query"
        query_vector = [0.1] * 4096
        
        mock_embedding_client.generate_embedding.return_value = query_vector
        mock_neo4j_client.bm25_search.return_value = []
        mock_neo4j_client.vector_search.return_value = []
        mock_hybrid_ranker.combine_results.side_effect = RuntimeError("Ranker failed")
        
        with pytest.raises(RuntimeError, match="Failed to combine search results"):
            search_engine.search(query)

    def test_search_preserves_result_metadata(self, search_engine, mock_embedding_client, mock_neo4j_client, mock_hybrid_ranker):
        """Test that search preserves all result metadata."""
        query = "test query"
        query_vector = [0.1] * 4096
        
        expected_result = SearchResult(
            chunk_id="chunk123",
            document_name="important_doc.txt",
            chunk_number=42,
            text="This is the chunk text",
            score=0.95,
            bm25_score=10.0,
            vector_score=0.9
        )
        
        mock_embedding_client.generate_embedding.return_value = query_vector
        mock_neo4j_client.bm25_search.return_value = []
        mock_neo4j_client.vector_search.return_value = []
        mock_hybrid_ranker.combine_results.return_value = [expected_result]
        
        # Execute search
        results = search_engine.search(query)
        
        # Verify all metadata is preserved
        assert len(results) == 1
        result = results[0]
        assert result.chunk_id == "chunk123"
        assert result.document_name == "important_doc.txt"
        assert result.chunk_number == 42
        assert result.text == "This is the chunk text"
        assert result.score == 0.95
        assert result.bm25_score == 10.0
        assert result.vector_score == 0.9

    def test_search_with_special_characters(self, search_engine, mock_embedding_client, mock_neo4j_client, mock_hybrid_ranker):
        """Test search with special characters in query."""
        query = "Python & C++ programming: best practices!"
        query_vector = [0.1] * 4096
        
        mock_embedding_client.generate_embedding.return_value = query_vector
        mock_neo4j_client.bm25_search.return_value = []
        mock_neo4j_client.vector_search.return_value = []
        mock_hybrid_ranker.combine_results.return_value = []
        
        # Should not raise any errors
        results = search_engine.search(query)
        
        # Verify embedding was generated with the full query
        mock_embedding_client.generate_embedding.assert_called_once_with(query)
        assert results == []

    def test_search_with_long_query(self, search_engine, mock_embedding_client, mock_neo4j_client, mock_hybrid_ranker):
        """Test search with a very long query."""
        query = "Python programming " * 100  # Very long query
        query_vector = [0.1] * 4096
        
        mock_embedding_client.generate_embedding.return_value = query_vector
        mock_neo4j_client.bm25_search.return_value = []
        mock_neo4j_client.vector_search.return_value = []
        mock_hybrid_ranker.combine_results.return_value = []
        
        # Should handle long queries
        results = search_engine.search(query)
        
        mock_embedding_client.generate_embedding.assert_called_once_with(query)
        assert results == []
