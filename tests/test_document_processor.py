"""Unit tests for DocumentProcessor."""

import pytest
from unittest.mock import Mock, MagicMock, call
from src.knowledge_base.document_processor import DocumentProcessor
from src.knowledge_base.models import ProcessingResult
from src.knowledge_base.text_chunker import Chunk


class TestDocumentProcessor:
    """Unit tests for DocumentProcessor class."""

    @pytest.fixture
    def mock_neo4j_client(self):
        """Create a mock Neo4j client."""
        return Mock()

    @pytest.fixture
    def mock_text_chunker(self):
        """Create a mock text chunker."""
        return Mock()

    @pytest.fixture
    def mock_embedding_client(self):
        """Create a mock embedding client."""
        return Mock()

    @pytest.fixture
    def document_processor(self, mock_neo4j_client, mock_text_chunker, mock_embedding_client):
        """Create a DocumentProcessor instance with mocked dependencies."""
        return DocumentProcessor(
            neo4j_client=mock_neo4j_client,
            text_chunker=mock_text_chunker,
            embedding_client=mock_embedding_client
        )

    def test_process_document_single_chunk(
        self, document_processor, mock_neo4j_client, mock_text_chunker, mock_embedding_client
    ):
        """Test processing a document that results in a single chunk."""
        # Setup
        filename = "test.txt"
        content = "This is a short document."
        document_id = "doc-123"
        chunk_id = "chunk-456"
        embedding = [0.1, 0.2, 0.3]

        mock_neo4j_client.create_document.return_value = document_id
        mock_text_chunker.chunk.return_value = [
            Chunk(chunk_number=1, text=content)
        ]
        mock_embedding_client.generate_embedding.return_value = embedding
        mock_neo4j_client.create_chunk.return_value = chunk_id

        # Execute
        result = document_processor.process_document(filename, content)

        # Verify
        assert result.success is True
        assert result.document_id == document_id
        assert result.document_name == filename
        assert result.chunk_count == 1
        assert result.error is None

        # Verify method calls
        mock_neo4j_client.create_document.assert_called_once_with(filename, content, None)
        mock_text_chunker.chunk.assert_called_once_with(content)
        mock_embedding_client.generate_embedding.assert_called_once_with(content)
        mock_neo4j_client.create_chunk.assert_called_once_with(
            document_id=document_id,
            chunk_number=1,
            fulltext=content,
            vector=embedding
        )
        mock_neo4j_client.create_contains_relationship.assert_called_once_with(document_id, chunk_id)
        # No NEXT relationships for single chunk
        mock_neo4j_client.create_next_relationship.assert_not_called()

    def test_process_document_multiple_chunks(
        self, document_processor, mock_neo4j_client, mock_text_chunker, mock_embedding_client
    ):
        """Test processing a document that results in multiple chunks."""
        # Setup
        filename = "test.txt"
        content = "This is a longer document."
        document_id = "doc-123"
        chunk_ids = ["chunk-1", "chunk-2", "chunk-3"]
        chunks = [
            Chunk(chunk_number=1, text="This is"),
            Chunk(chunk_number=2, text=" a longer"),
            Chunk(chunk_number=3, text=" document.")
        ]
        embeddings = [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]]

        mock_neo4j_client.create_document.return_value = document_id
        mock_text_chunker.chunk.return_value = chunks
        mock_embedding_client.generate_embedding.side_effect = embeddings
        mock_neo4j_client.create_chunk.side_effect = chunk_ids

        # Execute
        result = document_processor.process_document(filename, content)

        # Verify
        assert result.success is True
        assert result.document_id == document_id
        assert result.document_name == filename
        assert result.chunk_count == 3
        assert result.error is None

        # Verify method calls
        mock_neo4j_client.create_document.assert_called_once_with(filename, content, None)
        mock_text_chunker.chunk.assert_called_once_with(content)
        
        # Verify embeddings generated for each chunk
        assert mock_embedding_client.generate_embedding.call_count == 3
        mock_embedding_client.generate_embedding.assert_any_call("This is")
        mock_embedding_client.generate_embedding.assert_any_call(" a longer")
        mock_embedding_client.generate_embedding.assert_any_call(" document.")

        # Verify chunks created
        assert mock_neo4j_client.create_chunk.call_count == 3
        
        # Verify CONTAINS relationships created
        assert mock_neo4j_client.create_contains_relationship.call_count == 3
        mock_neo4j_client.create_contains_relationship.assert_any_call(document_id, chunk_ids[0])
        mock_neo4j_client.create_contains_relationship.assert_any_call(document_id, chunk_ids[1])
        mock_neo4j_client.create_contains_relationship.assert_any_call(document_id, chunk_ids[2])

        # Verify NEXT relationships created (N-1 for N chunks)
        assert mock_neo4j_client.create_next_relationship.call_count == 2
        mock_neo4j_client.create_next_relationship.assert_any_call(chunk_ids[0], chunk_ids[1])
        mock_neo4j_client.create_next_relationship.assert_any_call(chunk_ids[1], chunk_ids[2])

    def test_process_document_empty_content(
        self, document_processor, mock_neo4j_client, mock_text_chunker, mock_embedding_client
    ):
        """Test processing a document with empty content."""
        # Setup
        filename = "empty.txt"
        content = ""
        document_id = "doc-123"

        mock_neo4j_client.create_document.return_value = document_id
        mock_text_chunker.chunk.return_value = []  # Empty list for empty content

        # Execute
        result = document_processor.process_document(filename, content)

        # Verify
        assert result.success is True
        assert result.document_id == document_id
        assert result.document_name == filename
        assert result.chunk_count == 0
        assert result.error is None

        # Verify method calls
        mock_neo4j_client.create_document.assert_called_once_with(filename, content, None)
        mock_text_chunker.chunk.assert_called_once_with(content)
        # No embeddings or chunks should be created for empty content
        mock_embedding_client.generate_embedding.assert_not_called()
        mock_neo4j_client.create_chunk.assert_not_called()
        mock_neo4j_client.create_contains_relationship.assert_not_called()
        mock_neo4j_client.create_next_relationship.assert_not_called()

    def test_process_document_neo4j_failure(
        self, document_processor, mock_neo4j_client, mock_text_chunker, mock_embedding_client
    ):
        """Test handling of Neo4j connection failure."""
        # Setup
        filename = "test.txt"
        content = "Test content"
        error_message = "Neo4j connection failed"

        mock_neo4j_client.create_document.side_effect = Exception(error_message)

        # Execute
        result = document_processor.process_document(filename, content)

        # Verify
        assert result.success is False
        assert result.document_id == ""
        assert result.document_name == filename
        assert result.chunk_count == 0
        assert error_message in result.error

        # Verify only create_document was called
        mock_neo4j_client.create_document.assert_called_once_with(filename, content, None)
        mock_text_chunker.chunk.assert_not_called()
        mock_embedding_client.generate_embedding.assert_not_called()

    def test_process_document_embedding_failure(
        self, document_processor, mock_neo4j_client, mock_text_chunker, mock_embedding_client
    ):
        """Test handling of embedding service failure."""
        # Setup
        filename = "test.txt"
        content = "Test content"
        document_id = "doc-123"
        error_message = "Ollama service unavailable"

        mock_neo4j_client.create_document.return_value = document_id
        mock_text_chunker.chunk.return_value = [
            Chunk(chunk_number=1, text=content)
        ]
        mock_embedding_client.generate_embedding.side_effect = ConnectionError(error_message)

        # Execute
        result = document_processor.process_document(filename, content)

        # Verify
        assert result.success is False
        assert result.document_id == ""
        assert result.document_name == filename
        assert result.chunk_count == 0
        assert error_message in result.error

        # Verify pipeline stopped at embedding generation
        mock_neo4j_client.create_document.assert_called_once()
        mock_text_chunker.chunk.assert_called_once()
        mock_embedding_client.generate_embedding.assert_called_once()
        mock_neo4j_client.create_chunk.assert_not_called()

    def test_process_document_chunk_creation_failure(
        self, document_processor, mock_neo4j_client, mock_text_chunker, mock_embedding_client
    ):
        """Test handling of chunk creation failure."""
        # Setup
        filename = "test.txt"
        content = "Test content"
        document_id = "doc-123"
        embedding = [0.1, 0.2, 0.3]
        error_message = "Failed to create chunk"

        mock_neo4j_client.create_document.return_value = document_id
        mock_text_chunker.chunk.return_value = [
            Chunk(chunk_number=1, text=content)
        ]
        mock_embedding_client.generate_embedding.return_value = embedding
        mock_neo4j_client.create_chunk.side_effect = Exception(error_message)

        # Execute
        result = document_processor.process_document(filename, content)

        # Verify
        assert result.success is False
        assert result.document_id == ""
        assert result.document_name == filename
        assert result.chunk_count == 0
        assert error_message in result.error

    def test_process_document_preserves_chunk_order(
        self, document_processor, mock_neo4j_client, mock_text_chunker, mock_embedding_client
    ):
        """Test that chunks are processed in the correct order."""
        # Setup
        filename = "test.txt"
        content = "Test content"
        document_id = "doc-123"
        chunks = [
            Chunk(chunk_number=1, text="First"),
            Chunk(chunk_number=2, text="Second"),
            Chunk(chunk_number=3, text="Third"),
            Chunk(chunk_number=4, text="Fourth")
        ]
        chunk_ids = ["chunk-1", "chunk-2", "chunk-3", "chunk-4"]
        embeddings = [[0.1], [0.2], [0.3], [0.4]]

        mock_neo4j_client.create_document.return_value = document_id
        mock_text_chunker.chunk.return_value = chunks
        mock_embedding_client.generate_embedding.side_effect = embeddings
        mock_neo4j_client.create_chunk.side_effect = chunk_ids

        # Execute
        result = document_processor.process_document(filename, content)

        # Verify
        assert result.success is True
        assert result.chunk_count == 4

        # Verify NEXT relationships are created in correct order
        expected_next_calls = [
            call(chunk_ids[0], chunk_ids[1]),
            call(chunk_ids[1], chunk_ids[2]),
            call(chunk_ids[2], chunk_ids[3])
        ]
        mock_neo4j_client.create_next_relationship.assert_has_calls(expected_next_calls, any_order=False)
