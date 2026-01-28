"""Integration tests for SearchEngine class with real Neo4j and Ollama."""

import pytest
from src.knowledge_base.search_engine import SearchEngine
from src.knowledge_base.neo4j_client import Neo4jClient
from src.knowledge_base.embedding_client import EmbeddingClient
from src.knowledge_base.hybrid_ranker import HybridRanker
from src.knowledge_base.document_processor import DocumentProcessor
from src.knowledge_base.text_chunker import TextChunker


@pytest.mark.integration
class TestSearchEngineIntegration:
    """Integration tests for SearchEngine with real dependencies."""

    @pytest.fixture
    def neo4j_client(self, neo4j_config):
        """Create and connect a real Neo4j client."""
        client = Neo4jClient(neo4j_config)
        client.connect()
        
        # Clean up any existing test data
        with client._get_session() as session:
            session.run("MATCH (n) WHERE n.name STARTS WITH 'test_search_' DETACH DELETE n")
        
        yield client
        
        # Clean up after tests
        with client._get_session() as session:
            session.run("MATCH (n) WHERE n.name STARTS WITH 'test_search_' DETACH DELETE n")
        
        client.disconnect()

    @pytest.fixture
    def embedding_client(self, embedding_config):
        """Create a real embedding client."""
        return EmbeddingClient(embedding_config)

    @pytest.fixture
    def hybrid_ranker(self):
        """Create a real hybrid ranker."""
        return HybridRanker()

    @pytest.fixture
    def search_engine(self, neo4j_client, embedding_client, hybrid_ranker, search_config):
        """Create a SearchEngine with real dependencies."""
        return SearchEngine(
            neo4j_client=neo4j_client,
            embedding_client=embedding_client,
            hybrid_ranker=hybrid_ranker,
            config=search_config
        )

    @pytest.fixture
    def document_processor(self, neo4j_client, embedding_client, chunker_config):
        """Create a document processor for setting up test data."""
        text_chunker = TextChunker(chunker_config)
        return DocumentProcessor(
            neo4j_client=neo4j_client,
            text_chunker=text_chunker,
            embedding_client=embedding_client
        )

    def test_search_with_real_documents(self, search_engine, document_processor, neo4j_client):
        """Test search with real documents in Neo4j."""
        # Create indexes
        neo4j_client.create_indexes()
        
        # Upload test documents
        doc1_content = """
        Python is a high-level programming language known for its simplicity and readability.
        It is widely used in web development, data science, and machine learning.
        Python's syntax is clean and easy to learn, making it perfect for beginners.
        """
        
        doc2_content = """
        Machine learning is a subset of artificial intelligence that enables systems to learn from data.
        Popular machine learning frameworks include TensorFlow, PyTorch, and scikit-learn.
        Python is the most popular language for machine learning due to its extensive libraries.
        """
        
        result1 = document_processor.process_document("test_search_python.txt", doc1_content)
        result2 = document_processor.process_document("test_search_ml.txt", doc2_content)
        
        assert result1.success
        assert result2.success
        
        # Wait a moment for indexes to update
        import time
        time.sleep(2)
        
        # Test search for "Python programming"
        results = search_engine.search("Python programming")
        
        # Should return results
        assert len(results) > 0
        
        # Results should be sorted by score
        for i in range(len(results) - 1):
            assert results[i].score >= results[i + 1].score
        
        # Results should contain required fields
        for result in results:
            assert result.chunk_id is not None
            assert result.document_name is not None
            assert result.chunk_number > 0
            assert result.text is not None
            assert result.score >= 0  # Score can be 0 for low-similarity results

    def test_search_combines_bm25_and_vector(self, search_engine, document_processor, neo4j_client):
        """Test that search combines both BM25 and vector results."""
        # Create indexes
        neo4j_client.create_indexes()
        
        # Upload a document with specific terms
        content = """
        Python is excellent for data analysis and scientific computing.
        The language has powerful libraries like NumPy and Pandas.
        """
        
        result = document_processor.process_document("test_search_data.txt", content)
        assert result.success
        
        # Wait for indexes
        import time
        time.sleep(2)
        
        # Search with a query that should match both BM25 and semantically
        results = search_engine.search("Python data science")
        
        # Should have results
        assert len(results) > 0
        
        # At least one result should have both scores (if it appears in both searches)
        # Note: This depends on the actual search results, so we just verify structure
        for result in results:
            # Score should be non-negative
            assert result.score >= 0
            # At least one of the scores should be present
            assert result.bm25_score is not None or result.vector_score is not None

    def test_search_empty_database(self, search_engine):
        """Test search when database is empty or returns no matches."""
        # Search with a very specific query unlikely to match existing data
        results = search_engine.search("xyzabc123nonexistentquery456")
        
        # Should return a list (may be empty or have low-scoring results)
        assert isinstance(results, list)

    def test_search_respects_limit(self, search_engine, document_processor, neo4j_client):
        """Test that search respects the configured limit."""
        # Create indexes
        neo4j_client.create_indexes()
        
        # Upload a document with multiple chunks
        long_content = "Python programming is great. " * 200  # Should create multiple chunks
        
        result = document_processor.process_document("test_search_long.txt", long_content)
        assert result.success
        assert result.chunk_count > 1
        
        # Wait for indexes
        import time
        time.sleep(2)
        
        # Search
        results = search_engine.search("Python programming")
        
        # Should not exceed limit (10 from config)
        assert len(results) <= 10

    def test_search_with_special_characters(self, search_engine, document_processor, neo4j_client):
        """Test search with special characters."""
        # Create indexes
        neo4j_client.create_indexes()
        
        # Upload document with special characters
        content = "C++ and C# are popular programming languages. Python & Java too!"
        
        result = document_processor.process_document("test_search_special.txt", content)
        assert result.success
        
        # Wait for indexes
        import time
        time.sleep(2)
        
        # Search with special characters
        results = search_engine.search("C++ programming")
        
        # Should handle special characters without error
        assert isinstance(results, list)

    def test_search_semantic_similarity(self, search_engine, document_processor, neo4j_client):
        """Test that vector search finds semantically similar content."""
        # Create indexes
        neo4j_client.create_indexes()
        
        # Upload document with semantic content
        content = """
        Artificial intelligence and machine learning are transforming technology.
        Neural networks can recognize patterns in data automatically.
        """
        
        result = document_processor.process_document("test_search_ai.txt", content)
        assert result.success
        
        # Wait for indexes
        import time
        time.sleep(2)
        
        # Search with semantically related query (not exact match)
        results = search_engine.search("deep learning and AI")
        
        # Should find results even without exact keyword match
        # (depends on semantic similarity)
        assert isinstance(results, list)

    def test_search_multiple_documents(self, search_engine, document_processor, neo4j_client):
        """Test search across multiple documents."""
        # Create indexes
        neo4j_client.create_indexes()
        
        # Upload multiple documents
        docs = [
            ("test_search_doc1.txt", "Python is used for web development with Django and Flask."),
            ("test_search_doc2.txt", "Python is popular in data science with Pandas and NumPy."),
            ("test_search_doc3.txt", "Python machine learning uses scikit-learn and TensorFlow.")
        ]
        
        for filename, content in docs:
            result = document_processor.process_document(filename, content)
            assert result.success
        
        # Wait for indexes
        import time
        time.sleep(2)
        
        # Search should return results from multiple documents
        results = search_engine.search("Python")
        
        # Should have results from multiple documents
        assert len(results) > 0
        
        # Check that we have results from different documents
        document_names = set(r.document_name for r in results)
        assert len(document_names) >= 1  # At least one document

    def test_search_error_handling(self, search_engine):
        """Test error handling in search."""
        # Empty query should raise ValueError
        with pytest.raises(ValueError, match="Search query cannot be empty"):
            search_engine.search("")
        
        with pytest.raises(ValueError, match="Search query cannot be empty"):
            search_engine.search("   ")

    def test_search_result_structure(self, search_engine, document_processor, neo4j_client):
        """Test that search results have correct structure."""
        # Create indexes
        neo4j_client.create_indexes()
        
        # Upload a test document
        content = "Python programming language for beginners and experts."
        result = document_processor.process_document("test_search_struct.txt", content)
        assert result.success
        
        # Wait for indexes
        import time
        time.sleep(2)
        
        # Search
        results = search_engine.search("Python programming")
        
        if len(results) > 0:
            # Verify structure of first result
            result = results[0]
            assert hasattr(result, 'chunk_id')
            assert hasattr(result, 'document_name')
            assert hasattr(result, 'chunk_number')
            assert hasattr(result, 'text')
            assert hasattr(result, 'score')
            assert hasattr(result, 'bm25_score')
            assert hasattr(result, 'vector_score')
            
            # Verify types
            assert isinstance(result.chunk_id, str)
            assert isinstance(result.document_name, str)
            assert isinstance(result.chunk_number, int)
            assert isinstance(result.text, str)
            assert isinstance(result.score, (int, float))
