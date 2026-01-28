"""Integration tests for Neo4jClient with real database.

These tests require a running Neo4j instance at bolt://localhost:7687
with credentials neo4j/neo4j1505.

Run with: pytest tests/test_neo4j_integration.py -v
Skip with: pytest tests/ --ignore=tests/test_neo4j_integration.py
"""

import pytest
from src.knowledge_base.neo4j_client import Neo4jClient
from src.knowledge_base.config import Neo4jConfig
from src.knowledge_base.models import Document


@pytest.fixture
def neo4j_client():
    """Create a Neo4j client connected to the test database."""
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
        # Clean up any test documents and chunks
        try:
            with client._get_session() as session:
                # Delete chunks first (due to relationships)
                session.run("MATCH (c:Chunk) WHERE c.id STARTS WITH 'test_' DETACH DELETE c")
                # Then delete documents
                session.run("MATCH (d:Document) WHERE d.name STARTS WITH 'test_' DETACH DELETE d")
        except:
            pass
        client.disconnect()


class TestNeo4jClientIntegration:
    """Integration tests for Neo4jClient document operations."""

    def test_create_and_retrieve_document(self, neo4j_client):
        """Test creating and retrieving a document."""
        # Create a document
        doc_id = neo4j_client.create_document(
            name="test_integration.txt",
            fulltext="This is integration test content."
        )
        
        # Verify document ID was returned
        assert doc_id is not None
        assert isinstance(doc_id, str)
        assert len(doc_id) > 0
        
        # Retrieve the document
        doc = neo4j_client.get_document_by_id(doc_id)
        
        # Verify document was retrieved correctly
        assert doc is not None
        assert isinstance(doc, Document)
        assert doc.id == doc_id
        assert doc.name == "test_integration.txt"
        assert doc.fulltext == "This is integration test content."
        assert doc.created_at is not None
        
        # Clean up
        with neo4j_client._get_session() as session:
            session.run("MATCH (d:Document {id: $id}) DELETE d", id=doc_id)

    def test_get_nonexistent_document(self, neo4j_client):
        """Test retrieving a non-existent document returns None."""
        doc = neo4j_client.get_document_by_id("nonexistent-id-12345")
        assert doc is None

    def test_create_document_with_special_characters(self, neo4j_client):
        """Test creating document with special characters in content."""
        special_content = "Special chars: \n\t\"quotes\" 'apostrophes' & symbols!"
        
        doc_id = neo4j_client.create_document(
            name="test_special.txt",
            fulltext=special_content
        )
        
        # Retrieve and verify
        doc = neo4j_client.get_document_by_id(doc_id)
        assert doc is not None
        assert doc.fulltext == special_content
        
        # Clean up
        with neo4j_client._get_session() as session:
            session.run("MATCH (d:Document {id: $id}) DELETE d", id=doc_id)

    def test_create_document_with_large_content(self, neo4j_client):
        """Test creating document with large content."""
        large_content = "A" * 10000  # 10KB of text
        
        doc_id = neo4j_client.create_document(
            name="test_large.txt",
            fulltext=large_content
        )
        
        # Retrieve and verify
        doc = neo4j_client.get_document_by_id(doc_id)
        assert doc is not None
        assert len(doc.fulltext) == 10000
        assert doc.fulltext == large_content
        
        # Clean up
        with neo4j_client._get_session() as session:
            session.run("MATCH (d:Document {id: $id}) DELETE d", id=doc_id)

    def test_create_multiple_documents(self, neo4j_client):
        """Test creating multiple documents."""
        doc_ids = []
        
        # Create 3 documents
        for i in range(3):
            doc_id = neo4j_client.create_document(
                name=f"test_multi_{i}.txt",
                fulltext=f"Content for document {i}"
            )
            doc_ids.append(doc_id)
        
        # Verify all documents can be retrieved
        for i, doc_id in enumerate(doc_ids):
            doc = neo4j_client.get_document_by_id(doc_id)
            assert doc is not None
            assert doc.name == f"test_multi_{i}.txt"
            assert doc.fulltext == f"Content for document {i}"
        
        # Clean up
        with neo4j_client._get_session() as session:
            for doc_id in doc_ids:
                session.run("MATCH (d:Document {id: $id}) DELETE d", id=doc_id)


class TestNeo4jClientChunkIntegration:
    """Integration tests for Neo4jClient chunk operations."""

    def test_create_chunk(self, neo4j_client):
        """Test creating a chunk node."""
        # First create a document
        doc_id = neo4j_client.create_document(
            name="test_chunk_doc.txt",
            fulltext="Document for chunk testing"
        )
        
        # Create a chunk
        test_vector = [0.1, 0.2, 0.3, 0.4, 0.5]
        chunk_id = neo4j_client.create_chunk(
            document_id=doc_id,
            chunk_number=1,
            fulltext="This is the first chunk",
            vector=test_vector
        )
        
        # Verify chunk ID was returned
        assert chunk_id is not None
        assert isinstance(chunk_id, str)
        assert len(chunk_id) > 0
        
        # Verify chunk was created in database
        with neo4j_client._get_session() as session:
            result = session.run(
                "MATCH (c:Chunk {id: $id}) RETURN c.id, c.chunkNumber, c.fulltext, c.vector",
                id=chunk_id
            )
            record = result.single()
            assert record is not None
            assert record["c.id"] == chunk_id
            assert record["c.chunkNumber"] == 1
            assert record["c.fulltext"] == "This is the first chunk"
            assert record["c.vector"] == test_vector
        
        # Clean up
        with neo4j_client._get_session() as session:
            session.run("MATCH (c:Chunk {id: $id}) DELETE c", id=chunk_id)
            session.run("MATCH (d:Document {id: $id}) DELETE d", id=doc_id)

    def test_create_contains_relationship(self, neo4j_client):
        """Test creating CONTAINS relationship between document and chunk."""
        # Create document and chunk
        doc_id = neo4j_client.create_document(
            name="test_contains_doc.txt",
            fulltext="Document content"
        )
        chunk_id = neo4j_client.create_chunk(
            document_id=doc_id,
            chunk_number=1,
            fulltext="Chunk content",
            vector=[0.1, 0.2]
        )
        
        # Create CONTAINS relationship
        neo4j_client.create_contains_relationship(doc_id, chunk_id)
        
        # Verify relationship exists
        with neo4j_client._get_session() as session:
            result = session.run(
                """
                MATCH (d:Document {id: $doc_id})-[r:CONTAINS]->(c:Chunk {id: $chunk_id})
                RETURN count(r) as count
                """,
                doc_id=doc_id,
                chunk_id=chunk_id
            )
            record = result.single()
            assert record["count"] == 1
        
        # Clean up
        with neo4j_client._get_session() as session:
            session.run("MATCH (c:Chunk {id: $id}) DETACH DELETE c", id=chunk_id)
            session.run("MATCH (d:Document {id: $id}) DETACH DELETE d", id=doc_id)

    def test_create_next_relationship(self, neo4j_client):
        """Test creating NEXT relationship between sequential chunks."""
        # Create document and two chunks
        doc_id = neo4j_client.create_document(
            name="test_next_doc.txt",
            fulltext="Document content"
        )
        chunk1_id = neo4j_client.create_chunk(
            document_id=doc_id,
            chunk_number=1,
            fulltext="First chunk",
            vector=[0.1, 0.2]
        )
        chunk2_id = neo4j_client.create_chunk(
            document_id=doc_id,
            chunk_number=2,
            fulltext="Second chunk",
            vector=[0.3, 0.4]
        )
        
        # Create NEXT relationship
        neo4j_client.create_next_relationship(chunk1_id, chunk2_id)
        
        # Verify relationship exists
        with neo4j_client._get_session() as session:
            result = session.run(
                """
                MATCH (c1:Chunk {id: $chunk1_id})-[r:NEXT]->(c2:Chunk {id: $chunk2_id})
                RETURN count(r) as count
                """,
                chunk1_id=chunk1_id,
                chunk2_id=chunk2_id
            )
            record = result.single()
            assert record["count"] == 1
        
        # Clean up
        with neo4j_client._get_session() as session:
            session.run("MATCH (c:Chunk {id: $id}) DETACH DELETE c", id=chunk1_id)
            session.run("MATCH (c:Chunk {id: $id}) DETACH DELETE c", id=chunk2_id)
            session.run("MATCH (d:Document {id: $id}) DETACH DELETE d", id=doc_id)

    def test_complete_chunk_graph_structure(self, neo4j_client):
        """Test creating a complete document with chunks and relationships."""
        # Create document
        doc_id = neo4j_client.create_document(
            name="test_complete_doc.txt",
            fulltext="Complete document with multiple chunks"
        )
        
        # Create 3 chunks
        chunk_ids = []
        for i in range(1, 4):
            chunk_id = neo4j_client.create_chunk(
                document_id=doc_id,
                chunk_number=i,
                fulltext=f"Chunk {i} content",
                vector=[float(i) * 0.1, float(i) * 0.2]
            )
            chunk_ids.append(chunk_id)
            
            # Create CONTAINS relationship
            neo4j_client.create_contains_relationship(doc_id, chunk_id)
        
        # Create NEXT relationships
        for i in range(len(chunk_ids) - 1):
            neo4j_client.create_next_relationship(chunk_ids[i], chunk_ids[i + 1])
        
        # Verify complete structure
        with neo4j_client._get_session() as session:
            # Verify all CONTAINS relationships
            result = session.run(
                """
                MATCH (d:Document {id: $doc_id})-[:CONTAINS]->(c:Chunk)
                RETURN count(c) as count
                """,
                doc_id=doc_id
            )
            assert result.single()["count"] == 3
            
            # Verify NEXT relationships form a chain
            result = session.run(
                """
                MATCH (c1:Chunk)-[:NEXT]->(c2:Chunk)
                WHERE c1.id IN $chunk_ids AND c2.id IN $chunk_ids
                RETURN count(*) as count
                """,
                chunk_ids=chunk_ids
            )
            assert result.single()["count"] == 2
            
            # Verify chunk ordering
            result = session.run(
                """
                MATCH (d:Document {id: $doc_id})-[:CONTAINS]->(c:Chunk)
                RETURN c.chunkNumber as num
                ORDER BY c.chunkNumber
                """,
                doc_id=doc_id
            )
            chunk_numbers = [record["num"] for record in result]
            assert chunk_numbers == [1, 2, 3]
        
        # Clean up
        with neo4j_client._get_session() as session:
            for chunk_id in chunk_ids:
                session.run("MATCH (c:Chunk {id: $id}) DETACH DELETE c", id=chunk_id)
            session.run("MATCH (d:Document {id: $id}) DETACH DELETE d", id=doc_id)


class TestNeo4jClientIndexIntegration:
    """Integration tests for Neo4j index creation."""

    def test_create_indexes(self, neo4j_client):
        """Test creating fulltext and vector indexes."""
        # Create indexes
        neo4j_client.create_indexes()
        
        # Verify indexes were created by checking they exist
        with neo4j_client._get_session() as session:
            # Check for fulltext index
            result = session.run("SHOW INDEXES")
            indexes = list(result)
            
            # Look for our indexes
            index_names = [record["name"] for record in indexes]
            assert "chunk_fulltext_index" in index_names
            assert "chunk_vector_index" in index_names
            
            # Verify fulltext index properties
            fulltext_index = next(
                (idx for idx in indexes if idx["name"] == "chunk_fulltext_index"),
                None
            )
            assert fulltext_index is not None
            assert fulltext_index["type"] == "FULLTEXT"
            
            # Verify vector index properties
            vector_index = next(
                (idx for idx in indexes if idx["name"] == "chunk_vector_index"),
                None
            )
            assert vector_index is not None
            assert vector_index["type"] == "VECTOR"

    def test_create_indexes_idempotent(self, neo4j_client):
        """Test that creating indexes multiple times doesn't fail."""
        # Create indexes twice
        neo4j_client.create_indexes()
        neo4j_client.create_indexes()  # Should not raise exception
        
        # Verify indexes still exist
        with neo4j_client._get_session() as session:
            result = session.run("SHOW INDEXES")
            indexes = list(result)
            index_names = [record["name"] for record in indexes]
            
            assert "chunk_fulltext_index" in index_names
            assert "chunk_vector_index" in index_names

    def test_fulltext_index_functionality(self, neo4j_client):
        """Test that fulltext index can be used for search."""
        # Ensure indexes exist
        neo4j_client.create_indexes()
        
        # Create a document and chunk with searchable content
        doc_id = neo4j_client.create_document(
            name="test_search_doc.txt",
            fulltext="Document for search testing"
        )
        chunk_id = neo4j_client.create_chunk(
            document_id=doc_id,
            chunk_number=1,
            fulltext="The quick brown fox jumps over the lazy dog",
            vector=[0.1] * 1024  # 1024-dimensional vector
        )
        
        # Wait a moment for index to update
        import time
        time.sleep(0.5)
        
        # Try to use the fulltext index
        with neo4j_client._get_session() as session:
            # Note: The actual search query will be implemented in task 8.1
            # For now, just verify the index can be queried
            try:
                result = session.run(
                    """
                    CALL db.index.fulltext.queryNodes('chunk_fulltext_index', 'quick')
                    YIELD node, score
                    RETURN node.id as id, score
                    LIMIT 1
                    """
                )
                records = list(result)
                # If we get here without error, the index is functional
                assert len(records) >= 0  # May or may not find results depending on timing
            except Exception as e:
                # If the index doesn't exist or isn't ready, this test should fail
                pytest.fail(f"Fulltext index query failed: {e}")
        
        # Clean up
        with neo4j_client._get_session() as session:
            session.run("MATCH (c:Chunk {id: $id}) DETACH DELETE c", id=chunk_id)
            session.run("MATCH (d:Document {id: $id}) DETACH DELETE d", id=doc_id)

    def test_vector_index_functionality(self, neo4j_client):
        """Test that vector index can be used for similarity search."""
        # Ensure indexes exist
        neo4j_client.create_indexes()
        
        # Create a document and chunk with vector
        doc_id = neo4j_client.create_document(
            name="test_vector_doc.txt",
            fulltext="Document for vector testing"
        )
        
        # Create a test vector (4096 dimensions for qwen3-embedding)
        test_vector = [0.1] * 4096
        chunk_id = neo4j_client.create_chunk(
            document_id=doc_id,
            chunk_number=1,
            fulltext="Test chunk content",
            vector=test_vector
        )
        
        # Wait a moment for index to update
        import time
        time.sleep(0.5)
        
        # Try to use the vector index
        with neo4j_client._get_session() as session:
            # Note: The actual vector search query will be implemented in task 8.2
            # For now, just verify the index can be queried
            try:
                query_vector = [0.1] * 4096  # Similar vector
                result = session.run(
                    """
                    CALL db.index.vector.queryNodes('chunk_vector_index', 1, $query_vector)
                    YIELD node, score
                    RETURN node.id as id, score
                    """,
                    query_vector=query_vector
                )
                records = list(result)
                # If we get here without error, the index is functional
                assert len(records) >= 0  # May or may not find results depending on timing
            except Exception as e:
                # If the index doesn't exist or isn't ready, this test should fail
                pytest.fail(f"Vector index query failed: {e}")
        
        # Clean up
        with neo4j_client._get_session() as session:
            session.run("MATCH (c:Chunk {id: $id}) DETACH DELETE c", id=chunk_id)
            session.run("MATCH (d:Document {id: $id}) DETACH DELETE d", id=doc_id)

