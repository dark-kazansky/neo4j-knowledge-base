"""Property-based tests for Neo4jClient.

These tests use Hypothesis to verify properties hold across many random inputs.
Tests require a running Neo4j instance at bolt://localhost:7687
with credentials neo4j/neo4j1505.

Run with: pytest tests/test_neo4j_properties.py -v
Skip with: pytest tests/ --ignore=tests/test_neo4j_properties.py
"""

import pytest
from hypothesis import given, strategies as st, settings, assume
from src.knowledge_base.neo4j_client import Neo4jClient
from src.knowledge_base.config import Neo4jConfig, EmbeddingConfig
from src.knowledge_base.embedding_client import EmbeddingClient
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
                session.run("MATCH (d:Document) WHERE d.name STARTS WITH 'prop_test_' DELETE d")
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


class TestDocumentStorageProperties:
    """Property-based tests for document storage."""

    @given(
        filename=st.text(
            alphabet=st.characters(
                whitelist_categories=('Lu', 'Ll', 'Nd'),
                whitelist_characters='._-'
            ),
            min_size=1,
            max_size=100
        ).map(lambda s: f"prop_test_{s}.txt"),
        content=st.text(min_size=0, max_size=10000)
    )
    @settings(max_examples=100, deadline=None)
    def test_document_storage_round_trip(self, neo4j_client, filename, content):
        """Property 1: Document Storage Round-Trip
        
        **Validates: Requirements 2.2, 2.3**
        
        For any valid text file with a filename and content, after uploading and 
        storing in Neo4j, retrieving the Document node should return the exact 
        same filename and content.
        """
        # Create document with generated filename and content
        doc_id = neo4j_client.create_document(name=filename, fulltext=content)
        
        try:
            # Verify document ID was returned
            assert doc_id is not None
            assert isinstance(doc_id, str)
            assert len(doc_id) > 0
            
            # Retrieve the document
            retrieved_doc = neo4j_client.get_document_by_id(doc_id)
            
            # Verify document was retrieved
            assert retrieved_doc is not None, f"Document {doc_id} should be retrievable"
            
            # Verify round-trip: filename and content should match exactly
            assert retrieved_doc.name == filename, \
                f"Filename mismatch: expected '{filename}', got '{retrieved_doc.name}'"
            assert retrieved_doc.fulltext == content, \
                f"Content mismatch: expected length {len(content)}, got {len(retrieved_doc.fulltext)}"
            
            # Verify document ID is preserved
            assert retrieved_doc.id == doc_id, \
                f"Document ID mismatch: expected '{doc_id}', got '{retrieved_doc.id}'"
            
            # Verify created_at timestamp exists
            assert retrieved_doc.created_at is not None, \
                "Document should have a created_at timestamp"
        finally:
            # Clean up the document after each test iteration
            with neo4j_client._get_session() as session:
                try:
                    session.run("MATCH (d:Document {id: $id}) DELETE d", id=doc_id)
                except:
                    pass



class TestEmbeddingVectorProperties:
    """Property-based tests for embedding vector validity."""

    @given(
        chunk_texts=st.lists(
            st.text(
                alphabet=st.characters(
                    whitelist_categories=('Lu', 'Ll', 'Nd', 'Zs'),
                    whitelist_characters='.,!?-'
                ),
                min_size=10,
                max_size=500
            ),
            min_size=1,
            max_size=5  # Test with 1-5 chunks to keep test time reasonable
        )
    )
    @settings(max_examples=100, deadline=None)
    def test_embedding_vector_validity(self, neo4j_client, embedding_client, chunk_texts):
        """Property 4: Embedding Vector Validity
        
        **Validates: Requirements 4.1, 4.3**
        
        For any chunk stored in Neo4j, the vector property should be a non-empty 
        array of floating-point numbers with consistent dimensionality across all chunks.
        """
        # Create a test document to associate chunks with
        doc_id = neo4j_client.create_document(
            name=f"prop_test_embedding_{hash(tuple(chunk_texts))}.txt",
            fulltext=" ".join(chunk_texts)
        )
        
        chunk_ids = []
        vector_dimensions = []
        
        try:
            # Create chunks with embeddings
            for i, chunk_text in enumerate(chunk_texts, start=1):
                # Generate embedding for the chunk text
                vector = embedding_client.generate_embedding(chunk_text)
                
                # Create chunk with the embedding
                chunk_id = neo4j_client.create_chunk(
                    document_id=doc_id,
                    chunk_number=i,
                    fulltext=chunk_text,
                    vector=vector
                )
                chunk_ids.append(chunk_id)
                
                # Verify the vector is valid before storing
                assert isinstance(vector, list), "Vector should be a list"
                assert len(vector) > 0, "Vector should be non-empty"
                assert all(isinstance(x, (int, float)) for x in vector), \
                    "All vector elements should be numbers"
                
                vector_dimensions.append(len(vector))
            
            # Now retrieve all chunks and verify their vectors
            query = """
            MATCH (c:Chunk)
            WHERE c.id IN $chunk_ids
            RETURN c.id as id, c.vector as vector, c.chunkNumber as chunk_number
            ORDER BY c.chunkNumber
            """
            
            with neo4j_client._get_session() as session:
                result = session.run(query, chunk_ids=chunk_ids)
                records = list(result)
                
                # Verify we got all chunks back
                assert len(records) == len(chunk_texts), \
                    f"Expected {len(chunk_texts)} chunks, got {len(records)}"
                
                retrieved_dimensions = []
                
                for record in records:
                    vector = record["vector"]
                    
                    # Property 1: Vector should be non-empty
                    assert vector is not None, \
                        f"Chunk {record['id']} should have a vector"
                    assert isinstance(vector, list), \
                        f"Chunk {record['id']} vector should be a list, got {type(vector)}"
                    assert len(vector) > 0, \
                        f"Chunk {record['id']} vector should be non-empty"
                    
                    # Property 2: All elements should be floating-point numbers
                    assert all(isinstance(x, (int, float)) for x in vector), \
                        f"Chunk {record['id']} vector should contain only numbers"
                    
                    retrieved_dimensions.append(len(vector))
                
                # Property 3: Consistent dimensionality across all chunks
                if len(retrieved_dimensions) > 1:
                    first_dim = retrieved_dimensions[0]
                    assert all(dim == first_dim for dim in retrieved_dimensions), \
                        f"All chunks should have the same vector dimension. Got: {retrieved_dimensions}"
                
                # Verify dimensions match what we stored
                assert retrieved_dimensions == vector_dimensions, \
                    f"Retrieved dimensions {retrieved_dimensions} should match stored {vector_dimensions}"
                
        finally:
            # Clean up: delete all chunks and the document
            with neo4j_client._get_session() as session:
                try:
                    # Delete chunks first (due to relationships)
                    session.run("""
                        MATCH (c:Chunk)
                        WHERE c.id IN $chunk_ids
                        DELETE c
                    """, chunk_ids=chunk_ids)
                    
                    # Delete the document
                    session.run("MATCH (d:Document {id: $id}) DELETE d", id=doc_id)
                except:
                    pass
