"""Integration tests for DocumentProcessor with real components."""

import pytest
from src.knowledge_base.document_processor import DocumentProcessor
from src.knowledge_base.neo4j_client import Neo4jClient
from src.knowledge_base.text_chunker import TextChunker
from src.knowledge_base.embedding_client import EmbeddingClient
from src.knowledge_base.config import Neo4jConfig, ChunkerConfig, EmbeddingConfig


@pytest.fixture
def neo4j_client(neo4j_config):
    """Create a real Neo4j client for integration tests."""
    client = Neo4jClient(neo4j_config)
    client.connect()
    yield client
    
    # Cleanup: Delete all test data
    with client._get_session() as session:
        session.run("MATCH (n) DETACH DELETE n")
    
    client.disconnect()


@pytest.fixture
def text_chunker(chunker_config):
    """Create a real TextChunker for integration tests."""
    return TextChunker(chunker_config)


@pytest.fixture
def embedding_client(embedding_config):
    """Create a real EmbeddingClient for integration tests."""
    return EmbeddingClient(embedding_config)


@pytest.fixture
def document_processor(neo4j_client, text_chunker, embedding_client):
    """Create a DocumentProcessor with real components."""
    return DocumentProcessor(
        neo4j_client=neo4j_client,
        text_chunker=text_chunker,
        embedding_client=embedding_client
    )


class TestDocumentProcessorIntegration:
    """Integration tests for DocumentProcessor with real components."""

    def test_process_small_document(self, document_processor, neo4j_client):
        """Test processing a small document that fits in one chunk."""
        # Setup
        filename = "small_doc.txt"
        content = "This is a small test document with minimal content."

        # Execute
        result = document_processor.process_document(filename, content)

        # Verify result
        assert result.success is True
        assert result.document_name == filename
        assert result.chunk_count == 1
        assert result.error is None
        assert result.document_id != ""

        # Verify document was created in Neo4j
        document = neo4j_client.get_document_by_id(result.document_id)
        assert document is not None
        assert document.name == filename
        assert document.fulltext == content

        # Verify chunk was created with proper relationships
        with neo4j_client._get_session() as session:
            # Check chunk exists
            chunk_result = session.run("""
                MATCH (d:Document {id: $doc_id})-[:CONTAINS]->(c:Chunk)
                RETURN c.id as id, c.chunkNumber as chunk_number, 
                       c.fulltext as text, c.vector as vector
            """, doc_id=result.document_id)
            
            chunks = list(chunk_result)
            assert len(chunks) == 1
            
            chunk = chunks[0]
            assert chunk["chunk_number"] == 1
            assert chunk["text"] == content
            assert chunk["vector"] is not None
            assert len(chunk["vector"]) > 0  # Embedding should be non-empty

            # Verify no NEXT relationships for single chunk
            next_result = session.run("""
                MATCH (c1:Chunk)-[:NEXT]->(c2:Chunk)
                WHERE c1.id = $chunk_id
                RETURN count(*) as count
            """, chunk_id=chunk["id"])
            
            assert next_result.single()["count"] == 0

    def test_process_large_document(self, document_processor, neo4j_client):
        """Test processing a large document that spans multiple chunks."""
        # Setup - Create content larger than default chunk size (1000 chars)
        filename = "large_doc.txt"
        content = "A" * 2500  # 2500 characters should create 3 chunks

        # Execute
        result = document_processor.process_document(filename, content)

        # Verify result
        assert result.success is True
        assert result.document_name == filename
        assert result.chunk_count == 3
        assert result.error is None

        # Verify document was created
        document = neo4j_client.get_document_by_id(result.document_id)
        assert document is not None
        assert document.name == filename
        assert document.fulltext == content

        # Verify chunks and relationships
        with neo4j_client._get_session() as session:
            # Check all chunks exist with CONTAINS relationships
            chunk_result = session.run("""
                MATCH (d:Document {id: $doc_id})-[:CONTAINS]->(c:Chunk)
                RETURN c.id as id, c.chunkNumber as chunk_number, 
                       c.fulltext as text, c.vector as vector
                ORDER BY c.chunkNumber
            """, doc_id=result.document_id)
            
            chunks = list(chunk_result)
            assert len(chunks) == 3

            # Verify chunk numbers are sequential
            for i, chunk in enumerate(chunks, start=1):
                assert chunk["chunk_number"] == i
                assert chunk["vector"] is not None
                assert len(chunk["vector"]) > 0

            # Verify NEXT relationships connect chunks sequentially
            next_result = session.run("""
                MATCH (c1:Chunk)-[:NEXT]->(c2:Chunk)
                WHERE c1.id IN $chunk_ids
                RETURN c1.chunkNumber as from_num, c2.chunkNumber as to_num
                ORDER BY c1.chunkNumber
            """, chunk_ids=[c["id"] for c in chunks])
            
            next_rels = list(next_result)
            assert len(next_rels) == 2  # N-1 relationships for N chunks
            
            # Verify sequential ordering
            assert next_rels[0]["from_num"] == 1
            assert next_rels[0]["to_num"] == 2
            assert next_rels[1]["from_num"] == 2
            assert next_rels[1]["to_num"] == 3

    def test_process_empty_document(self, document_processor, neo4j_client):
        """Test processing an empty document."""
        # Setup
        filename = "empty.txt"
        content = ""

        # Execute
        result = document_processor.process_document(filename, content)

        # Verify result
        assert result.success is True
        assert result.document_name == filename
        assert result.chunk_count == 0
        assert result.error is None

        # Verify document was created but no chunks
        document = neo4j_client.get_document_by_id(result.document_id)
        assert document is not None
        assert document.name == filename
        assert document.fulltext == content

        # Verify no chunks were created
        with neo4j_client._get_session() as session:
            chunk_result = session.run("""
                MATCH (d:Document {id: $doc_id})-[:CONTAINS]->(c:Chunk)
                RETURN count(c) as count
            """, doc_id=result.document_id)
            
            assert chunk_result.single()["count"] == 0

    def test_process_multiple_documents(self, document_processor, neo4j_client):
        """Test processing multiple documents in sequence."""
        # Setup
        documents = [
            ("doc1.txt", "First document content"),
            ("doc2.txt", "Second document content"),
            ("doc3.txt", "Third document content")
        ]

        # Execute
        results = []
        for filename, content in documents:
            result = document_processor.process_document(filename, content)
            results.append(result)

        # Verify all succeeded
        assert all(r.success for r in results)
        assert len(set(r.document_id for r in results)) == 3  # All unique IDs

        # Verify all documents exist in Neo4j
        for result, (filename, content) in zip(results, documents):
            document = neo4j_client.get_document_by_id(result.document_id)
            assert document is not None
            assert document.name == filename
            assert document.fulltext == content

    def test_process_document_with_special_characters(self, document_processor, neo4j_client):
        """Test processing a document with special characters."""
        # Setup
        filename = "special_chars.txt"
        content = "Document with special chars: @#$%^&*()[]{}|\\;:'\"<>,.?/~`"

        # Execute
        result = document_processor.process_document(filename, content)

        # Verify
        assert result.success is True
        assert result.chunk_count == 1

        # Verify content is preserved correctly
        document = neo4j_client.get_document_by_id(result.document_id)
        assert document is not None
        assert document.fulltext == content

    def test_process_document_with_unicode(self, document_processor, neo4j_client):
        """Test processing a document with unicode characters."""
        # Setup
        filename = "unicode.txt"
        content = "Unicode test: 你好世界 🌍 Привет мир"

        # Execute
        result = document_processor.process_document(filename, content)

        # Verify
        assert result.success is True
        assert result.chunk_count == 1

        # Verify unicode is preserved
        document = neo4j_client.get_document_by_id(result.document_id)
        assert document is not None
        assert document.fulltext == content

    def test_graph_structure_invariants(self, document_processor, neo4j_client):
        """Test that graph structure invariants are maintained.
        
        This test validates Property 5: Graph Structure Invariants
        - Exactly N CONTAINS relationships for N chunks
        - Exactly N-1 NEXT relationships for N chunks
        - First chunk has no incoming NEXT
        - Last chunk has no outgoing NEXT
        - Following NEXT from first chunk visits all chunks in order
        """
        # Setup - Create document with 5 chunks
        filename = "test.txt"
        content = "X" * 4500  # Should create 5 chunks with default chunk size of 1000

        # Execute
        result = document_processor.process_document(filename, content)

        # Verify basic result
        assert result.success is True
        chunk_count = result.chunk_count
        assert chunk_count == 5

        with neo4j_client._get_session() as session:
            # Invariant 1: Exactly N CONTAINS relationships
            contains_result = session.run("""
                MATCH (d:Document {id: $doc_id})-[:CONTAINS]->(c:Chunk)
                RETURN count(c) as count
            """, doc_id=result.document_id)
            assert contains_result.single()["count"] == chunk_count

            # Invariant 2: Exactly N-1 NEXT relationships
            next_result = session.run("""
                MATCH (d:Document {id: $doc_id})-[:CONTAINS]->(c1:Chunk)
                MATCH (c1)-[:NEXT]->(c2:Chunk)
                RETURN count(*) as count
            """, doc_id=result.document_id)
            assert next_result.single()["count"] == chunk_count - 1

            # Invariant 3: First chunk (chunkNumber=1) has no incoming NEXT
            first_chunk_result = session.run("""
                MATCH (d:Document {id: $doc_id})-[:CONTAINS]->(c:Chunk {chunkNumber: 1})
                OPTIONAL MATCH (prev:Chunk)-[:NEXT]->(c)
                RETURN count(prev) as incoming_count
            """, doc_id=result.document_id)
            assert first_chunk_result.single()["incoming_count"] == 0

            # Invariant 4: Last chunk has no outgoing NEXT
            last_chunk_result = session.run("""
                MATCH (d:Document {id: $doc_id})-[:CONTAINS]->(c:Chunk {chunkNumber: $last_num})
                OPTIONAL MATCH (c)-[:NEXT]->(next:Chunk)
                RETURN count(next) as outgoing_count
            """, doc_id=result.document_id, last_num=chunk_count)
            assert last_chunk_result.single()["outgoing_count"] == 0

            # Invariant 5: Following NEXT from first chunk visits all chunks in order
            path_result = session.run("""
                MATCH path = (d:Document {id: $doc_id})-[:CONTAINS]->(first:Chunk {chunkNumber: 1})
                MATCH (first)-[:NEXT*0..]->(c:Chunk)
                RETURN c.chunkNumber as chunk_number
                ORDER BY c.chunkNumber
            """, doc_id=result.document_id)
            
            visited_chunks = [record["chunk_number"] for record in path_result]
            expected_chunks = list(range(1, chunk_count + 1))
            assert visited_chunks == expected_chunks
