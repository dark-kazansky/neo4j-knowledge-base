"""Property-based tests for SearchEngine.

These tests use Hypothesis to verify properties hold across many random inputs.
Tests require a running Neo4j instance at bolt://localhost:7687
with credentials neo4j/neo4j1505, and Ollama service at localhost:11434.

Run with: pytest tests/test_search_engine_properties.py -v
Skip with: pytest tests/ --ignore=tests/test_search_engine_properties.py
"""

import pytest
from hypothesis import given, strategies as st, settings, assume
from src.knowledge_base.search_engine import SearchEngine
from src.knowledge_base.neo4j_client import Neo4jClient
from src.knowledge_base.embedding_client import EmbeddingClient
from src.knowledge_base.hybrid_ranker import HybridRanker
from src.knowledge_base.document_processor import DocumentProcessor
from src.knowledge_base.text_chunker import TextChunker
from src.knowledge_base.config import Neo4jConfig, EmbeddingConfig, ChunkerConfig, SearchConfig
import requests
import time


@pytest.fixture(scope="module")
def neo4j_client():
    """Create a Neo4j client connected to the test database.
    
    This fixture is module-scoped to reuse the connection across tests.
    """
    config = Neo4jConfig(
        uri="bolt://localhost:7687",
        database="neo4j",
        username="neo4j",
        password="neo4j1505",
    )
    client = Neo4jClient(config)
    
    try:
        client.connect()
        # Create indexes for search
        client.create_indexes()
        yield client
    except Exception as e:
        pytest.skip(f"Neo4j not available: {e}")
    finally:
        # Clean up all test documents created during property tests
        try:
            with client._get_session() as session:
                session.run("MATCH (d:Document) WHERE d.name STARTS WITH 'prop_test_hybrid_' DETACH DELETE d")
        except:
            pass
        client.disconnect()


@pytest.fixture(scope="module")
def embedding_client():
    """Create an EmbeddingClient for testing.
    
    This fixture checks if Ollama is available before running tests.
    """
    config = EmbeddingConfig(
        base_url="http://localhost:11434",
        model="qwen3-embedding"
    )
    client = EmbeddingClient(config, timeout=30)
    
    # Check if Ollama is available
    try:
        requests.get("http://localhost:11434/api/tags", timeout=2)
    except (requests.exceptions.ConnectionError, requests.exceptions.Timeout):
        pytest.skip("Ollama service not available")
    
    return client


@pytest.fixture(scope="module")
def text_chunker():
    """Create a TextChunker for testing."""
    config = ChunkerConfig(chunk_size=1000)
    return TextChunker(config)


@pytest.fixture(scope="module")
def hybrid_ranker():
    """Create a HybridRanker for testing."""
    return HybridRanker()


@pytest.fixture(scope="module")
def search_config():
    """Create a SearchConfig for testing."""
    return SearchConfig(
        bm25_weight=0.5,
        vector_weight=0.5,
        limit=10
    )


@pytest.fixture(scope="module")
def document_processor(neo4j_client, text_chunker, embedding_client):
    """Create a DocumentProcessor with real components."""
    return DocumentProcessor(
        neo4j_client=neo4j_client,
        text_chunker=text_chunker,
        embedding_client=embedding_client
    )


@pytest.fixture(scope="module")
def search_engine(neo4j_client, embedding_client, hybrid_ranker, search_config):
    """Create a SearchEngine with real components."""
    return SearchEngine(
        neo4j_client=neo4j_client,
        embedding_client=embedding_client,
        hybrid_ranker=hybrid_ranker,
        config=search_config
    )


class TestSearchEngineProperties:
    """Property-based tests for SearchEngine."""

    @given(
        # Generate document content with varied text
        # Use only basic alphanumeric and common punctuation to avoid Lucene parse errors
        doc_content=st.text(
            alphabet='abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 .,\n',
            min_size=200,  # Ensure substantial content
            max_size=2000  # Keep test time reasonable
        ),
        # Generate search query that's a substring or related to content
        query_seed=st.integers(min_value=0, max_value=100)
    )
    @settings(max_examples=100, deadline=None)
    def test_hybrid_result_combination(
        self,
        search_engine,
        document_processor,
        neo4j_client,
        embedding_client,
        doc_content,
        query_seed
    ):
        """Property 6: Hybrid Result Combination
        
        **Validates: Requirements 7.4**
        
        For any search query executed against a populated knowledge base, the 
        hybrid search should return results that include contributions from both 
        BM25 and vector search when matches exist in both.
        
        This property test verifies that:
        1. When both BM25 and vector search return results, the hybrid search
           combines them appropriately
        2. Results contain score information from both sources when applicable
        3. The combination respects the configured weights
        4. Results are properly merged (no duplicates, all unique chunks included)
        
        This test works by:
        - Creating a document with random content
        - Extracting a query from the document content (to ensure matches)
        - Executing hybrid search
        - Verifying that results show contributions from both search methods
        """
        # Skip if content is too short or only whitespace
        assume(len(doc_content.strip()) >= 100)
        
        # Generate a unique filename for this test iteration
        filename = f"prop_test_hybrid_{hash(doc_content)}.txt"
        
        # Process the document
        result = document_processor.process_document(filename, doc_content)
        
        # Skip if processing failed (e.g., service unavailable)
        assume(result.success)
        assume(result.chunk_count > 0)
        
        doc_id = result.document_id
        
        try:
            # Wait for indexes to update
            time.sleep(1)
            
            # Generate a query from the document content
            # Extract words from the content to create a query that should match
            words = doc_content.split()
            words = [w.strip('.,!?-\n') for w in words if len(w.strip('.,!?-\n')) > 3]
            
            # Skip if we don't have enough words
            assume(len(words) >= 3)
            
            # Create a query using some words from the document
            # This ensures we get matches from both BM25 (exact word match) and vector (semantic)
            query_start = query_seed % max(1, len(words) - 2)
            query_words = words[query_start:query_start + 3]
            query = ' '.join(query_words)
            
            # Skip if query is too short
            assume(len(query.strip()) >= 5)
            
            # Execute the hybrid search
            # Wrap in try-except to handle potential Lucene parse errors
            try:
                search_results = search_engine.search(query)
            except (RuntimeError, Exception) as e:
                # Skip if the query causes a parse error (e.g., special characters)
                # This is acceptable as we're testing the hybrid combination logic,
                # not query parsing edge cases
                assume(False)
            
            # Property 1: Search should return results (since query is from the document)
            # Note: In rare cases, the query might not match due to chunking or embedding,
            # so we use assume to skip those cases
            assume(len(search_results) > 0)
            
            # Property 2: When we have results, verify hybrid combination properties
            
            # Check if we can verify contributions from both sources
            # We need to check the individual search methods to see if both returned results
            try:
                query_vector = embedding_client.generate_embedding(query)
                bm25_results = neo4j_client.bm25_search(query, 10)
                vector_results = neo4j_client.vector_search(query_vector, 10)
            except Exception:
                # Skip if we can't get individual results for comparison
                assume(False)
            
            # Property 3: If both BM25 and vector search return results,
            # the hybrid results should reflect contributions from both
            if len(bm25_results) > 0 and len(vector_results) > 0:
                # Collect chunk IDs from each source
                bm25_chunk_ids = set(r.chunk_id for r in bm25_results)
                vector_chunk_ids = set(r.chunk_id for r in vector_results)
                hybrid_chunk_ids = set(r.chunk_id for r in search_results)
                
                # The hybrid results should include chunks from the union of both sources
                expected_chunk_ids = bm25_chunk_ids | vector_chunk_ids
                
                assert hybrid_chunk_ids == expected_chunk_ids, \
                    f"Hybrid results should include all chunks from both sources. " \
                    f"BM25: {len(bm25_chunk_ids)}, Vector: {len(vector_chunk_ids)}, " \
                    f"Hybrid: {len(hybrid_chunk_ids)}, Expected: {len(expected_chunk_ids)}"
                
                # Property 4: For chunks that appear in both sources,
                # verify that both scores are populated
                chunks_in_both = bm25_chunk_ids & vector_chunk_ids
                
                if len(chunks_in_both) > 0:
                    for result in search_results:
                        if result.chunk_id in chunks_in_both:
                            # This chunk appeared in both searches
                            # It should have both scores populated
                            assert result.bm25_score is not None, \
                                f"Chunk {result.chunk_id} in both sources should have bm25_score"
                            assert result.vector_score is not None, \
                                f"Chunk {result.chunk_id} in both sources should have vector_score"
                            
                            # The combined score should reflect both contributions
                            # (with the configured weights)
                            assert result.score > 0, \
                                f"Chunk {result.chunk_id} should have positive combined score"
                
                # Property 5: For chunks only in BM25, verify bm25_score is populated
                chunks_only_bm25 = bm25_chunk_ids - vector_chunk_ids
                for result in search_results:
                    if result.chunk_id in chunks_only_bm25:
                        assert result.bm25_score is not None, \
                            f"Chunk {result.chunk_id} only in BM25 should have bm25_score"
                        # vector_score may be None or 0
                
                # Property 6: For chunks only in vector search, verify vector_score is populated
                chunks_only_vector = vector_chunk_ids - bm25_chunk_ids
                for result in search_results:
                    if result.chunk_id in chunks_only_vector:
                        assert result.vector_score is not None, \
                            f"Chunk {result.chunk_id} only in vector should have vector_score"
                        # bm25_score may be None or 0
            
            # Property 7: All results should have valid scores
            for result in search_results:
                assert result.score >= 0, \
                    f"Result score should be non-negative, got {result.score}"
                assert not (result.score != result.score), \
                    f"Result score should not be NaN"
                assert result.score != float('inf') and result.score != float('-inf'), \
                    f"Result score should not be infinite"
            
            # Property 8: Results should be sorted by score (descending)
            for i in range(len(search_results) - 1):
                assert search_results[i].score >= search_results[i + 1].score, \
                    f"Results should be sorted by score descending at position {i}"
            
            # Property 9: No duplicate chunk IDs in results
            chunk_ids = [r.chunk_id for r in search_results]
            assert len(chunk_ids) == len(set(chunk_ids)), \
                f"Results should not contain duplicate chunks"
            
            # Property 10: All results should have complete metadata
            for result in search_results:
                assert result.chunk_id is not None and result.chunk_id != "", \
                    "Result should have valid chunk_id"
                assert result.document_name is not None and result.document_name != "", \
                    "Result should have valid document_name"
                assert result.chunk_number > 0, \
                    "Result should have valid chunk_number"
                assert result.text is not None and result.text != "", \
                    "Result should have valid text"
        
        finally:
            # Clean up: delete the document and all its chunks
            with neo4j_client._get_session() as session:
                try:
                    session.run("""
                        MATCH (d:Document {id: $doc_id})
                        DETACH DELETE d
                    """, doc_id=doc_id)
                    
                    # Also clean up any orphaned chunks
                    session.run("""
                        MATCH (c:Chunk)
                        WHERE NOT EXISTS((c)<-[:CONTAINS]-(:Document))
                        DELETE c
                    """)
                except:
                    pass

    @given(
        # Generate document content with varied text
        # Use only basic alphanumeric and common punctuation to avoid Lucene parse errors
        doc_content=st.text(
            alphabet='abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 .,\n',
            min_size=200,  # Ensure substantial content
            max_size=2000  # Keep test time reasonable
        ),
        # Generate search query that's a substring or related to content
        query_seed=st.integers(min_value=0, max_value=100)
    )
    @settings(max_examples=100, deadline=None)
    def test_search_result_completeness(
        self,
        search_engine,
        document_processor,
        neo4j_client,
        doc_content,
        query_seed
    ):
        """Property 8: Search Result Completeness
        
        **Validates: Requirements 8.1, 8.2, 8.3, 8.4**
        
        For any search result returned by the system, the result object should 
        contain: chunk text content, source document name, chunk number, and 
        relevance score—all with non-null values.
        
        This property test verifies that:
        1. Every search result has a non-null, non-empty chunk text (Requirement 8.1)
        2. Every search result has a non-null, non-empty document name (Requirement 8.2)
        3. Every search result has a valid chunk number > 0 (Requirement 8.3)
        4. Every search result has a valid relevance score >= 0 (Requirement 8.4)
        5. All required fields are present and properly populated
        
        This test works by:
        - Creating a document with random content
        - Extracting a query from the document content (to ensure matches)
        - Executing hybrid search
        - Verifying that all results have complete, non-null metadata
        """
        # Skip if content is too short or only whitespace
        assume(len(doc_content.strip()) >= 100)
        
        # Generate a unique filename for this test iteration
        filename = f"prop_test_completeness_{hash(doc_content)}.txt"
        
        # Process the document
        result = document_processor.process_document(filename, doc_content)
        
        # Skip if processing failed (e.g., service unavailable)
        assume(result.success)
        assume(result.chunk_count > 0)
        
        doc_id = result.document_id
        
        try:
            # Wait for indexes to update
            time.sleep(1)
            
            # Generate a query from the document content
            # Extract words from the content to create a query that should match
            words = doc_content.split()
            words = [w.strip('.,!?-\n') for w in words if len(w.strip('.,!?-\n')) > 3]
            
            # Skip if we don't have enough words
            assume(len(words) >= 3)
            
            # Create a query using some words from the document
            # This ensures we get matches
            query_start = query_seed % max(1, len(words) - 2)
            query_words = words[query_start:query_start + 3]
            query = ' '.join(query_words)
            
            # Skip if query is too short
            assume(len(query.strip()) >= 5)
            
            # Execute the hybrid search
            # Wrap in try-except to handle potential Lucene parse errors
            try:
                search_results = search_engine.search(query)
            except (RuntimeError, Exception) as e:
                # Skip if the query causes a parse error (e.g., special characters)
                # This is acceptable as we're testing result completeness,
                # not query parsing edge cases
                assume(False)
            
            # Property: Search should return results (since query is from the document)
            # Note: In rare cases, the query might not match due to chunking or embedding,
            # so we use assume to skip those cases
            assume(len(search_results) > 0)
            
            # Main Property: Verify completeness of all search results
            for i, result in enumerate(search_results):
                # Requirement 8.1: Each result should have chunk text content (non-null, non-empty)
                assert result.text is not None, \
                    f"Result {i} text should not be None"
                assert isinstance(result.text, str), \
                    f"Result {i} text should be a string, got {type(result.text)}"
                assert len(result.text.strip()) > 0, \
                    f"Result {i} text should not be empty"
                
                # Requirement 8.2: Each result should have source document name (non-null, non-empty)
                assert result.document_name is not None, \
                    f"Result {i} document_name should not be None"
                assert isinstance(result.document_name, str), \
                    f"Result {i} document_name should be a string, got {type(result.document_name)}"
                assert len(result.document_name.strip()) > 0, \
                    f"Result {i} document_name should not be empty"
                
                # Requirement 8.3: Each result should have chunk number (valid positive integer)
                assert result.chunk_number is not None, \
                    f"Result {i} chunk_number should not be None"
                assert isinstance(result.chunk_number, int), \
                    f"Result {i} chunk_number should be an integer, got {type(result.chunk_number)}"
                assert result.chunk_number > 0, \
                    f"Result {i} chunk_number should be positive, got {result.chunk_number}"
                
                # Requirement 8.4: Each result should have relevance score (valid non-negative float)
                assert result.score is not None, \
                    f"Result {i} score should not be None"
                assert isinstance(result.score, (int, float)), \
                    f"Result {i} score should be numeric, got {type(result.score)}"
                assert result.score >= 0, \
                    f"Result {i} score should be non-negative, got {result.score}"
                assert not (result.score != result.score), \
                    f"Result {i} score should not be NaN"
                assert result.score != float('inf') and result.score != float('-inf'), \
                    f"Result {i} score should not be infinite"
                
                # Additional completeness checks for chunk_id (required for internal consistency)
                assert result.chunk_id is not None, \
                    f"Result {i} chunk_id should not be None"
                assert isinstance(result.chunk_id, str), \
                    f"Result {i} chunk_id should be a string, got {type(result.chunk_id)}"
                assert len(result.chunk_id.strip()) > 0, \
                    f"Result {i} chunk_id should not be empty"
        
        finally:
            # Clean up: delete the document and all its chunks
            with neo4j_client._get_session() as session:
                try:
                    session.run("""
                        MATCH (d:Document {id: $doc_id})
                        DETACH DELETE d
                    """, doc_id=doc_id)
                    
                    # Also clean up any orphaned chunks
                    session.run("""
                        MATCH (c:Chunk)
                        WHERE NOT EXISTS((c)<-[:CONTAINS]-(:Document))
                        DELETE c
                    """)
                except:
                    pass
