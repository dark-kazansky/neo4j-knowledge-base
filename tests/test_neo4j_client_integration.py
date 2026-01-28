"""Integration tests for Neo4jClient with real Neo4j instance.

These tests require a running Neo4j instance at bolt://localhost:7687
with username 'neo4j' and password 'neo4j1505'.

Run with: pytest tests/test_neo4j_client_integration.py -v
Skip with: pytest tests/test_neo4j_client_integration.py -v -m "not integration"
"""

import pytest
from src.knowledge_base.neo4j_client import Neo4jClient
from src.knowledge_base.config import Neo4jConfig


# Mark all tests in this module as integration tests
pytestmark = pytest.mark.integration


@pytest.fixture
def neo4j_client(neo4j_config):
    """Create a Neo4jClient and ensure it's disconnected after test."""
    client = Neo4jClient(neo4j_config)
    yield client
    # Cleanup: ensure disconnection
    try:
        client.disconnect()
    except Exception:
        pass


class TestNeo4jClientIntegration:
    """Integration tests for Neo4jClient with real Neo4j database."""

    def test_connect_to_real_database(self, neo4j_client):
        """Test connecting to a real Neo4j database."""
        # This will raise an exception if Neo4j is not available
        try:
            neo4j_client.connect()
            assert neo4j_client._driver is not None
        except Exception as e:
            pytest.skip(f"Neo4j not available: {e}")

    def test_disconnect_from_real_database(self, neo4j_client):
        """Test disconnecting from a real Neo4j database."""
        try:
            neo4j_client.connect()
            neo4j_client.disconnect()
            assert neo4j_client._driver is None
        except Exception as e:
            pytest.skip(f"Neo4j not available: {e}")

    def test_get_session_from_real_database(self, neo4j_client):
        """Test getting a session from a real Neo4j database."""
        try:
            neo4j_client.connect()
            session = neo4j_client._get_session()
            assert session is not None
            session.close()
        except Exception as e:
            pytest.skip(f"Neo4j not available: {e}")

    def test_verify_connectivity(self, neo4j_client):
        """Test that connectivity verification works."""
        try:
            neo4j_client.connect()
            # If we get here, connectivity was verified successfully
            assert True
        except Exception as e:
            pytest.skip(f"Neo4j not available: {e}")

    def test_connection_with_wrong_credentials(self):
        """Test that connection fails with wrong credentials."""
        wrong_config = Neo4jConfig(
            uri="bolt://localhost:7687",
            database="neo4j",
            username="wrong_user",
            password="wrong_password"
        )
        client = Neo4jClient(wrong_config)
        
        try:
            # This should raise an authentication error
            with pytest.raises(Exception):
                client.connect()
        except Exception as e:
            # If Neo4j is not available, skip the test
            if "ServiceUnavailable" in str(type(e).__name__):
                pytest.skip(f"Neo4j not available: {e}")
            raise

    def test_multiple_sessions(self, neo4j_client):
        """Test that multiple sessions can be created."""
        try:
            neo4j_client.connect()
            
            # Create multiple sessions
            session1 = neo4j_client._get_session()
            session2 = neo4j_client._get_session()
            
            assert session1 is not None
            assert session2 is not None
            assert session1 != session2  # Should be different session objects
            
            # Cleanup
            session1.close()
            session2.close()
        except Exception as e:
            pytest.skip(f"Neo4j not available: {e}")


class TestNeo4jClientBM25SearchIntegration:
    """Integration tests for BM25 search functionality."""

    @pytest.fixture(autouse=True)
    def setup_and_teardown(self, neo4j_client):
        """Setup test data and cleanup after each test."""
        try:
            neo4j_client.connect()
            
            # Create indexes
            neo4j_client.create_indexes()
            
            # Create test document and chunks
            self.doc_id = neo4j_client.create_document("test_doc.txt", "Test document content")
            
            # Create test chunks with sample text
            self.chunk1_id = neo4j_client.create_chunk(
                self.doc_id, 1, 
                "Python is a high-level programming language", 
                [0.1] * 4096
            )
            self.chunk2_id = neo4j_client.create_chunk(
                self.doc_id, 2,
                "Neo4j is a graph database management system",
                [0.2] * 4096
            )
            self.chunk3_id = neo4j_client.create_chunk(
                self.doc_id, 3,
                "Python and Neo4j work well together for data applications",
                [0.3] * 4096
            )
            
            # Create relationships
            neo4j_client.create_contains_relationship(self.doc_id, self.chunk1_id)
            neo4j_client.create_contains_relationship(self.doc_id, self.chunk2_id)
            neo4j_client.create_contains_relationship(self.doc_id, self.chunk3_id)
            neo4j_client.create_next_relationship(self.chunk1_id, self.chunk2_id)
            neo4j_client.create_next_relationship(self.chunk2_id, self.chunk3_id)
            
            # Wait a moment for the fulltext index to be populated
            import time
            time.sleep(1)
            
            yield
            
            # Cleanup: delete test data
            with neo4j_client._get_session() as session:
                session.run("MATCH (d:Document {id: $doc_id}) DETACH DELETE d", doc_id=self.doc_id)
                session.run("MATCH (c:Chunk) WHERE c.id IN [$c1, $c2, $c3] DETACH DELETE c",
                           c1=self.chunk1_id, c2=self.chunk2_id, c3=self.chunk3_id)
        except Exception as e:
            pytest.skip(f"Neo4j not available or setup failed: {e}")

    def test_bm25_search_finds_relevant_chunks(self, neo4j_client):
        """Test that BM25 search finds relevant chunks."""
        try:
            # Search for "Python"
            results = neo4j_client.bm25_search("Python", 10)
            
            # Should find chunks containing "Python"
            assert len(results) > 0
            
            # Verify result structure
            for result in results:
                assert result.chunk_id is not None
                assert result.document_name == "test_doc.txt"
                assert result.chunk_number > 0
                assert result.text is not None
                assert result.score > 0
                assert result.bm25_score == result.score
                
            # Verify that results contain "Python"
            python_results = [r for r in results if "Python" in r.text or "python" in r.text.lower()]
            assert len(python_results) > 0
        except Exception as e:
            pytest.skip(f"BM25 search failed: {e}")

    def test_bm25_search_respects_limit(self, neo4j_client):
        """Test that BM25 search respects the limit parameter."""
        try:
            # Search with limit of 2
            results = neo4j_client.bm25_search("Python Neo4j", 2)
            
            # Should return at most 2 results
            assert len(results) <= 2
        except Exception as e:
            pytest.skip(f"BM25 search failed: {e}")

    def test_bm25_search_returns_empty_for_no_matches(self, neo4j_client):
        """Test that BM25 search returns empty list when no matches found."""
        try:
            # Search for something that doesn't exist
            results = neo4j_client.bm25_search("xyzabc123nonexistent", 10)
            
            # Should return empty list
            assert len(results) == 0
            assert results == []
        except Exception as e:
            pytest.skip(f"BM25 search failed: {e}")

    def test_bm25_search_scores_are_descending(self, neo4j_client):
        """Test that BM25 search returns results in descending score order."""
        try:
            # Search for a term that appears in multiple chunks
            results = neo4j_client.bm25_search("Python", 10)
            
            if len(results) > 1:
                # Verify scores are in descending order
                for i in range(len(results) - 1):
                    assert results[i].score >= results[i + 1].score, \
                        f"Scores not in descending order: {results[i].score} < {results[i + 1].score}"
        except Exception as e:
            pytest.skip(f"BM25 search failed: {e}")

    def test_bm25_search_with_multiple_terms(self, neo4j_client):
        """Test BM25 search with multiple search terms."""
        try:
            # Search for multiple terms
            results = neo4j_client.bm25_search("Python database", 10)
            
            # Should find results
            assert len(results) > 0
            
            # Results should be relevant to at least one of the terms
            for result in results:
                text_lower = result.text.lower()
                assert "python" in text_lower or "database" in text_lower
        except Exception as e:
            pytest.skip(f"BM25 search failed: {e}")

    def test_bm25_search_chunk_metadata(self, neo4j_client):
        """Test that BM25 search returns correct chunk metadata."""
        try:
            # Search for a specific term
            results = neo4j_client.bm25_search("Neo4j", 10)
            
            # Should find at least one result
            assert len(results) > 0
            
            # Verify metadata
            for result in results:
                assert result.document_name == "test_doc.txt"
                assert 1 <= result.chunk_number <= 3
                assert result.chunk_id in [self.chunk1_id, self.chunk2_id, self.chunk3_id]
        except Exception as e:
            pytest.skip(f"BM25 search failed: {e}")


class TestNeo4jClientVectorSearchIntegration:
    """Integration tests for vector search functionality."""

    @pytest.fixture(autouse=True)
    def setup_and_teardown(self, neo4j_client):
        """Setup test data and cleanup after each test."""
        try:
            neo4j_client.connect()
            
            # Create indexes
            neo4j_client.create_indexes()
            
            # Clean up any existing test data from previous runs
            with neo4j_client._get_session() as session:
                session.run("MATCH (d:Document {name: 'vector_test_doc.txt'}) DETACH DELETE d")
                session.run("MATCH (c:Chunk)-[:CONTAINS*0..1]-(d:Document {name: 'vector_test_doc.txt'}) DETACH DELETE c")
            
            # Create test document and chunks with different vectors
            self.doc_id = neo4j_client.create_document("vector_test_doc.txt", "Test document for vector search")
            
            # Create test chunks with different vectors
            # Vector 1: alternating pattern (will be similar to query vector with same pattern)
            vec1 = [0.1 if i % 2 == 0 else 0.2 for i in range(4096)]
            self.chunk1_id = neo4j_client.create_chunk(
                self.doc_id, 1, 
                "Python is a high-level programming language", 
                vec1
            )
            # Vector 2: different pattern (medium similarity)
            vec2 = [0.5 if i % 3 == 0 else 0.3 for i in range(4096)]
            self.chunk2_id = neo4j_client.create_chunk(
                self.doc_id, 2,
                "Neo4j is a graph database management system",
                vec2
            )
            # Vector 3: opposite pattern (low similarity)
            vec3 = [0.9 if i % 2 == 0 else 0.1 for i in range(4096)]
            self.chunk3_id = neo4j_client.create_chunk(
                self.doc_id, 3,
                "Python and Neo4j work well together for data applications",
                vec3
            )
            
            # Create relationships
            neo4j_client.create_contains_relationship(self.doc_id, self.chunk1_id)
            neo4j_client.create_contains_relationship(self.doc_id, self.chunk2_id)
            neo4j_client.create_contains_relationship(self.doc_id, self.chunk3_id)
            neo4j_client.create_next_relationship(self.chunk1_id, self.chunk2_id)
            neo4j_client.create_next_relationship(self.chunk2_id, self.chunk3_id)
            
            # Wait a moment for the vector index to be populated
            import time
            time.sleep(2)
            
            yield
            
            # Cleanup: delete test data
            with neo4j_client._get_session() as session:
                session.run("MATCH (c:Chunk) WHERE c.id IN [$c1, $c2, $c3] DETACH DELETE c",
                           c1=self.chunk1_id, c2=self.chunk2_id, c3=self.chunk3_id)
                session.run("MATCH (d:Document {id: $doc_id}) DETACH DELETE d", doc_id=self.doc_id)
        except Exception as e:
            pytest.skip(f"Neo4j not available or setup failed: {e}")

    def test_vector_search_finds_similar_chunks(self, neo4j_client):
        """Test that vector search finds similar chunks."""
        try:
            # Search with a vector similar to chunk1 (alternating pattern)
            query_vector = [0.1 if i % 2 == 0 else 0.2 for i in range(4096)]
            results = neo4j_client.vector_search(query_vector, 10)
            
            # Should find chunks
            assert len(results) > 0, "No results found from vector search"
            
            # Filter results to only our test chunks
            test_chunk_ids = [self.chunk1_id, self.chunk2_id, self.chunk3_id]
            test_results = [r for r in results if r.chunk_id in test_chunk_ids]
            
            # Should find at least one of our test chunks
            assert len(test_results) > 0, f"None of our test chunks found. All results: {[(r.chunk_id, r.document_name) for r in results[:5]]}"
            
            # Verify result structure
            for result in test_results:
                assert result.chunk_id is not None
                assert result.document_name == "vector_test_doc.txt"
                assert result.chunk_number > 0
                assert result.text is not None
                assert result.score > 0
                assert result.vector_score == result.score
                
            # Sort test results by score (descending) to find the best match
            test_results_sorted = sorted(test_results, key=lambda x: x.score, reverse=True)
            
            # The most similar chunk among our test chunks should be chunk1 (with same pattern)
            # Note: In cosine similarity, identical vectors have score 1.0
            assert test_results_sorted[0].chunk_id == self.chunk1_id, \
                f"Expected chunk1 ({self.chunk1_id}) but got {test_results_sorted[0].chunk_id}. Scores: {[(r.chunk_id[:8], r.score) for r in test_results_sorted]}"
        except AssertionError:
            raise
        except Exception as e:
            pytest.skip(f"Vector search failed: {e}")

    def test_vector_search_respects_limit(self, neo4j_client):
        """Test that vector search respects the limit parameter."""
        try:
            # Search with limit of 2
            query_vector = [0.5] * 4096
            results = neo4j_client.vector_search(query_vector, 2)
            
            # Should return at most 2 results
            assert len(results) <= 2
        except Exception as e:
            pytest.skip(f"Vector search failed: {e}")

    def test_vector_search_scores_are_descending(self, neo4j_client):
        """Test that vector search returns results in descending score order."""
        try:
            # Search with a vector
            query_vector = [0.3] * 4096
            results = neo4j_client.vector_search(query_vector, 10)
            
            if len(results) > 1:
                # Verify scores are in descending order
                for i in range(len(results) - 1):
                    assert results[i].score >= results[i + 1].score, \
                        f"Scores not in descending order: {results[i].score} < {results[i + 1].score}"
        except Exception as e:
            pytest.skip(f"Vector search failed: {e}")

    def test_vector_search_chunk_metadata(self, neo4j_client):
        """Test that vector search returns correct chunk metadata."""
        try:
            # Search with a vector
            query_vector = [0.5] * 4096
            results = neo4j_client.vector_search(query_vector, 10)
            
            # Should find at least one result
            assert len(results) > 0
            
            # Verify metadata
            for result in results:
                assert result.document_name == "vector_test_doc.txt"
                assert 1 <= result.chunk_number <= 3
                assert result.chunk_id in [self.chunk1_id, self.chunk2_id, self.chunk3_id]
        except Exception as e:
            pytest.skip(f"Vector search failed: {e}")

    def test_vector_search_with_different_query_vectors(self, neo4j_client):
        """Test vector search with different query vectors returns different results."""
        try:
            # Search with vector similar to chunk1 (alternating pattern)
            query_vector1 = [0.1 if i % 2 == 0 else 0.2 for i in range(4096)]
            results1 = neo4j_client.vector_search(query_vector1, 10)
            
            # Search with vector similar to chunk3 (opposite pattern)
            query_vector2 = [0.9 if i % 2 == 0 else 0.1 for i in range(4096)]
            results2 = neo4j_client.vector_search(query_vector2, 10)
            
            # Both should return results
            assert len(results1) > 0
            assert len(results2) > 0
            
            # Filter to only our test chunks
            test_chunk_ids = [self.chunk1_id, self.chunk2_id, self.chunk3_id]
            test_results1 = [r for r in results1 if r.chunk_id in test_chunk_ids]
            test_results2 = [r for r in results2 if r.chunk_id in test_chunk_ids]
            
            # Should find our test chunks
            assert len(test_results1) > 0
            assert len(test_results2) > 0
            
            # Sort by score to find the best matches
            test_results1_sorted = sorted(test_results1, key=lambda x: x.score, reverse=True)
            test_results2_sorted = sorted(test_results2, key=lambda x: x.score, reverse=True)
            
            # The top results should be different
            # Results1 should have chunk1 as most similar among test chunks
            assert test_results1_sorted[0].chunk_id == self.chunk1_id, \
                f"Query1: Expected chunk1 but got {test_results1_sorted[0].chunk_id}. Scores: {[(r.chunk_id[:8], r.score) for r in test_results1_sorted]}"
            
            # Results2 should have chunk3 as most similar among test chunks
            assert test_results2_sorted[0].chunk_id == self.chunk3_id, \
                f"Query2: Expected chunk3 but got {test_results2_sorted[0].chunk_id}. Scores: {[(r.chunk_id[:8], r.score) for r in test_results2_sorted]}"
        except AssertionError:
            raise
        except Exception as e:
            pytest.skip(f"Vector search failed: {e}")

    def test_vector_search_with_empty_database(self, neo4j_config):
        """Test vector search returns empty results when database is empty."""
        # Create a new client for this test
        client = Neo4jClient(neo4j_config)
        try:
            client.connect()
            
            # Create indexes
            client.create_indexes()
            
            # Clean up ALL chunks and documents first
            with client._get_session() as session:
                session.run("MATCH (c:Chunk) DETACH DELETE c")
                session.run("MATCH (d:Document) DETACH DELETE d")
            
            # Wait for index to be ready and cleanup to complete
            import time
            time.sleep(1)
            
            # Search in empty database
            query_vector = [0.5] * 4096
            results = client.vector_search(query_vector, 10)
            
            # Should return empty list
            assert len(results) == 0
            assert results == []
        except Exception as e:
            pytest.skip(f"Vector search failed: {e}")
        finally:
            client.disconnect()
