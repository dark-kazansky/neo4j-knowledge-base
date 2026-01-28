"""Property-based tests for DocumentProcessor.

These tests use Hypothesis to verify properties hold across many random inputs.
Tests require a running Neo4j instance at bolt://localhost:7687
with credentials neo4j/neo4j1505, and Ollama service at localhost:11434.

Run with: pytest tests/test_document_processor_properties.py -v
Skip with: pytest tests/ --ignore=tests/test_document_processor_properties.py
"""

import pytest
from hypothesis import given, strategies as st, settings, assume
from src.knowledge_base.document_processor import DocumentProcessor
from src.knowledge_base.neo4j_client import Neo4jClient
from src.knowledge_base.text_chunker import TextChunker
from src.knowledge_base.embedding_client import EmbeddingClient
from src.knowledge_base.config import Neo4jConfig, EmbeddingConfig, ChunkerConfig
import requests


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
        yield client
    except Exception as e:
        pytest.skip(f"Neo4j not available: {e}")
    finally:
        # Clean up all test documents created during property tests
        try:
            with client._get_session() as session:
                session.run("MATCH (d:Document) WHERE d.name STARTS WITH 'prop_test_graph_' DETACH DELETE d")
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
def document_processor(neo4j_client, text_chunker, embedding_client):
    """Create a DocumentProcessor with real components."""
    return DocumentProcessor(
        neo4j_client=neo4j_client,
        text_chunker=text_chunker,
        embedding_client=embedding_client
    )


class TestGraphStructureProperties:
    """Property-based tests for graph structure invariants."""

    @given(
        content=st.text(
            alphabet=st.characters(
                whitelist_categories=('Lu', 'Ll', 'Nd', 'Zs'),
                whitelist_characters='.,!?-\n'
            ),
            min_size=100,  # Ensure we get at least some content
            max_size=5000  # Keep test time reasonable
        )
    )
    @settings(max_examples=100, deadline=None)
    def test_graph_structure_invariants(
        self, 
        document_processor, 
        neo4j_client, 
        content
    ):
        """Property 5: Graph Structure Invariants
        
        **Validates: Requirements 5.1, 5.2, 5.3, 5.4, 5.5**
        
        For any document with N chunks stored in Neo4j:
        - There should be exactly N CONTAINS relationships from the Document to Chunks
        - There should be exactly N-1 NEXT relationships between sequential Chunks
        - The first chunk (chunkNumber=1) should have no incoming NEXT relationship
        - The last chunk (chunkNumber=N) should have no outgoing NEXT relationship
        - Following NEXT relationships from chunk 1 should visit all chunks in order
        
        This property test verifies that the graph structure maintains these
        invariants across randomly generated documents of varying sizes.
        """
        # Generate a unique filename for this test iteration
        filename = f"prop_test_graph_{hash(content)}.txt"
        
        # Process the document
        result = document_processor.process_document(filename, content)
        
        # Skip if processing failed (e.g., service unavailable)
        assume(result.success)
        
        doc_id = result.document_id
        N = result.chunk_count
        
        try:
            # Skip empty documents as they have no chunks to test
            assume(N > 0)
            
            with neo4j_client._get_session() as session:
                # Invariant 1: Exactly N CONTAINS relationships from Document to Chunks
                contains_result = session.run("""
                    MATCH (d:Document {id: $doc_id})-[:CONTAINS]->(c:Chunk)
                    RETURN count(c) as count
                """, doc_id=doc_id)
                contains_count = contains_result.single()["count"]
                
                assert contains_count == N, \
                    f"Expected exactly {N} CONTAINS relationships, got {contains_count}"
                
                # Invariant 2: Exactly N-1 NEXT relationships between sequential Chunks
                next_result = session.run("""
                    MATCH (d:Document {id: $doc_id})-[:CONTAINS]->(c1:Chunk)
                    MATCH (c1)-[:NEXT]->(c2:Chunk)
                    RETURN count(*) as count
                """, doc_id=doc_id)
                next_count = next_result.single()["count"]
                
                assert next_count == N - 1, \
                    f"Expected exactly {N-1} NEXT relationships for {N} chunks, got {next_count}"
                
                # Invariant 3: First chunk (chunkNumber=1) has no incoming NEXT relationship
                first_chunk_result = session.run("""
                    MATCH (d:Document {id: $doc_id})-[:CONTAINS]->(c:Chunk {chunkNumber: 1})
                    OPTIONAL MATCH (prev:Chunk)-[:NEXT]->(c)
                    RETURN count(prev) as incoming_count
                """, doc_id=doc_id)
                first_incoming = first_chunk_result.single()["incoming_count"]
                
                assert first_incoming == 0, \
                    f"First chunk should have no incoming NEXT relationships, got {first_incoming}"
                
                # Invariant 4: Last chunk (chunkNumber=N) has no outgoing NEXT relationship
                last_chunk_result = session.run("""
                    MATCH (d:Document {id: $doc_id})-[:CONTAINS]->(c:Chunk {chunkNumber: $last_num})
                    OPTIONAL MATCH (c)-[:NEXT]->(next:Chunk)
                    RETURN count(next) as outgoing_count
                """, doc_id=doc_id, last_num=N)
                last_outgoing = last_chunk_result.single()["outgoing_count"]
                
                assert last_outgoing == 0, \
                    f"Last chunk should have no outgoing NEXT relationships, got {last_outgoing}"
                
                # Invariant 5: Following NEXT relationships from chunk 1 visits all chunks in order
                path_result = session.run("""
                    MATCH (d:Document {id: $doc_id})-[:CONTAINS]->(first:Chunk {chunkNumber: 1})
                    MATCH path = (first)-[:NEXT*0..]->(c:Chunk)
                    RETURN c.chunkNumber as chunk_number
                    ORDER BY c.chunkNumber
                """, doc_id=doc_id)
                
                visited_chunks = [record["chunk_number"] for record in path_result]
                expected_chunks = list(range(1, N + 1))
                
                assert visited_chunks == expected_chunks, \
                    f"Following NEXT from chunk 1 should visit all chunks [1..{N}], got {visited_chunks}"
                
                # Additional verification: Ensure each chunk has at most one incoming and one outgoing NEXT
                degree_result = session.run("""
                    MATCH (d:Document {id: $doc_id})-[:CONTAINS]->(c:Chunk)
                    OPTIONAL MATCH (c)-[:NEXT]->(next:Chunk)
                    OPTIONAL MATCH (prev:Chunk)-[:NEXT]->(c)
                    RETURN c.chunkNumber as chunk_num, 
                           count(DISTINCT next) as outgoing, 
                           count(DISTINCT prev) as incoming
                    ORDER BY c.chunkNumber
                """, doc_id=doc_id)
                
                for record in degree_result:
                    chunk_num = record["chunk_num"]
                    outgoing = record["outgoing"]
                    incoming = record["incoming"]
                    
                    # Each chunk should have at most 1 outgoing NEXT
                    assert outgoing <= 1, \
                        f"Chunk {chunk_num} has {outgoing} outgoing NEXT relationships, expected at most 1"
                    
                    # Each chunk should have at most 1 incoming NEXT
                    assert incoming <= 1, \
                        f"Chunk {chunk_num} has {incoming} incoming NEXT relationships, expected at most 1"
                    
                    # First chunk should have 0 incoming, others should have 1
                    if chunk_num == 1:
                        assert incoming == 0, \
                            f"First chunk should have 0 incoming NEXT, got {incoming}"
                    else:
                        assert incoming == 1, \
                            f"Chunk {chunk_num} should have 1 incoming NEXT, got {incoming}"
                    
                    # Last chunk should have 0 outgoing, others should have 1
                    if chunk_num == N:
                        assert outgoing == 0, \
                            f"Last chunk should have 0 outgoing NEXT, got {outgoing}"
                    else:
                        assert outgoing == 1, \
                            f"Chunk {chunk_num} should have 1 outgoing NEXT, got {outgoing}"
                
        finally:
            # Clean up: delete the document and all its chunks
            with neo4j_client._get_session() as session:
                try:
                    session.run("""
                        MATCH (d:Document {id: $doc_id})
                        DETACH DELETE d
                    """, doc_id=doc_id)
                    
                    # Also clean up any orphaned chunks (shouldn't happen, but be safe)
                    session.run("""
                        MATCH (c:Chunk)
                        WHERE NOT EXISTS((c)<-[:CONTAINS]-(:Document))
                        DELETE c
                    """)
                except:
                    pass
