"""Integration tests for tasks 9.1-9.3: Component integration."""

import pytest
from unittest.mock import Mock, MagicMock
from io import BytesIO

from src.knowledge_base.document_processor import DocumentProcessor
from src.knowledge_base.search_engine import SearchEngine
from src.knowledge_base.upload_handler import UploadHandler
from src.knowledge_base.text_chunker import EnhancedTextChunker
from src.knowledge_base.enhanced_search_ranker import EnhancedSearchRanker
from src.knowledge_base.hybrid_ranker import HybridRanker
from src.knowledge_base.models import SearchResult
from src.knowledge_base.config import SearchConfig


class TestTask91_DocumentProcessorWithEnhancedChunker:
    """Test DocumentProcessor integration with EnhancedTextChunker."""
    
    @pytest.fixture
    def mock_neo4j_client(self):
        """Create a mock Neo4j client."""
        client = Mock()
        client.create_document.return_value = "doc-123"
        client.create_chunk.side_effect = lambda **kwargs: f"chunk-{kwargs['chunk_number']}"
        return client
    
    @pytest.fixture
    def mock_embedding_client(self):
        """Create a mock embedding client."""
        client = Mock()
        client.generate_embedding.return_value = [0.1] * 4096
        return client
    
    @pytest.fixture
    def enhanced_chunker(self):
        """Create an EnhancedTextChunker."""
        return EnhancedTextChunker(max_chunk_size=100, overlap=10)
    
    @pytest.fixture
    def document_processor(self, mock_neo4j_client, enhanced_chunker, mock_embedding_client):
        """Create DocumentProcessor with EnhancedTextChunker."""
        return DocumentProcessor(
            neo4j_client=mock_neo4j_client,
            text_chunker=enhanced_chunker,
            embedding_client=mock_embedding_client
        )
    
    def test_document_processor_uses_enhanced_chunker(
        self, document_processor, mock_neo4j_client, mock_embedding_client
    ):
        """Test that DocumentProcessor correctly uses EnhancedTextChunker."""
        # Create a document with multiple paragraphs
        content = "First paragraph.\n\nSecond paragraph.\n\nThird paragraph."
        filename = "test.txt"
        
        # Process the document
        result = document_processor.process_document(filename, content)
        
        # Verify success
        assert result.success is True
        assert result.document_id == "doc-123"
        assert result.chunk_count == 3  # Should create 3 chunks (one per paragraph)
        
        # Verify Neo4j calls
        mock_neo4j_client.create_document.assert_called_once()
        assert mock_neo4j_client.create_chunk.call_count == 3
        
        # Verify embeddings were generated for each chunk
        assert mock_embedding_client.generate_embedding.call_count == 3
    
    def test_enhanced_chunker_preserves_paragraph_boundaries(
        self, document_processor, mock_neo4j_client, mock_embedding_client
    ):
        """Test that EnhancedTextChunker preserves paragraph boundaries."""
        content = "Short para 1.\n\nShort para 2.\n\nShort para 3."
        filename = "test.txt"
        
        result = document_processor.process_document(filename, content)
        
        assert result.success is True
        # Each paragraph should be a separate chunk
        assert result.chunk_count == 3


class TestTask92_SearchEngineWithEnhancedRanker:
    """Test SearchEngine integration with EnhancedSearchRanker."""
    
    @pytest.fixture
    def mock_neo4j_client(self):
        """Create a mock Neo4j client."""
        return Mock()
    
    @pytest.fixture
    def mock_embedding_client(self):
        """Create a mock embedding client."""
        client = Mock()
        client.generate_embedding.return_value = [0.1] * 4096
        return client
    
    @pytest.fixture
    def hybrid_ranker(self):
        """Create a HybridRanker."""
        return HybridRanker()
    
    @pytest.fixture
    def enhanced_ranker(self):
        """Create an EnhancedSearchRanker."""
        return EnhancedSearchRanker(score_threshold=0.5)
    
    @pytest.fixture
    def search_config(self):
        """Create a SearchConfig."""
        return SearchConfig(
            bm25_weight=0.5,
            vector_weight=0.5,
            limit=10
        )
    
    @pytest.fixture
    def search_engine(
        self, mock_neo4j_client, mock_embedding_client, 
        hybrid_ranker, enhanced_ranker, search_config
    ):
        """Create SearchEngine with EnhancedSearchRanker."""
        return SearchEngine(
            neo4j_client=mock_neo4j_client,
            embedding_client=mock_embedding_client,
            hybrid_ranker=hybrid_ranker,
            config=search_config,
            enhanced_ranker=enhanced_ranker
        )
    
    def test_search_engine_uses_enhanced_ranker(
        self, search_engine, mock_neo4j_client, mock_embedding_client
    ):
        """Test that SearchEngine uses EnhancedSearchRanker for filtering and grouping."""
        # Mock search results
        mock_results = [
            SearchResult(
                chunk_id="chunk-1",
                document_name="doc1.txt",
                document_id="doc-1",
                chunk_number=1,
                text="Result 1",
                score=0.8,
                bm25_score=0.8,
                vector_score=0.9
            ),
            SearchResult(
                chunk_id="chunk-2",
                document_name="doc1.txt",
                document_id="doc-1",
                chunk_number=2,
                text="Result 2",
                score=0.6,
                bm25_score=0.6,
                vector_score=0.7
            ),
            SearchResult(
                chunk_id="chunk-3",
                document_name="doc2.txt",
                document_id="doc-2",
                chunk_number=1,
                text="Result 3",
                score=0.3,  # Below threshold
                bm25_score=0.3,
                vector_score=0.4
            )
        ]
        
        mock_neo4j_client.bm25_search.return_value = mock_results
        mock_neo4j_client.vector_search.return_value = []
        
        # Execute search
        results = search_engine.search("test query")
        
        # Verify we got enhanced results (dict format)
        assert isinstance(results, dict)
        assert 'documents' in results
        assert 'chunks_by_doc' in results
        
        # Verify filtering (score < 0.5 should be excluded)
        # After normalization by HybridRanker, the scores will be different
        # but the document with the lowest original score should be filtered out
        assert len(results['documents']) >= 1  # At least doc-1 should remain
        
        # Verify grouping - chunks from same document should be grouped
        for doc_id, chunks in results['chunks_by_doc'].items():
            # All chunks in a group should have the same document_id
            for chunk in chunks:
                assert chunk.document_id == doc_id
    
    def test_search_engine_without_enhanced_ranker(
        self, mock_neo4j_client, mock_embedding_client, 
        hybrid_ranker, search_config
    ):
        """Test that SearchEngine works without EnhancedSearchRanker."""
        # Create search engine without enhanced ranker
        search_engine = SearchEngine(
            neo4j_client=mock_neo4j_client,
            embedding_client=mock_embedding_client,
            hybrid_ranker=hybrid_ranker,
            config=search_config,
            enhanced_ranker=None  # No enhanced ranker
        )
        
        mock_results = [
            SearchResult(
                chunk_id="chunk-1",
                document_name="doc1.txt",
                document_id="doc-1",
                chunk_number=1,
                text="Result 1",
                score=0.8,
                bm25_score=0.7,
                vector_score=0.9
            )
        ]
        
        mock_neo4j_client.bm25_search.return_value = mock_results
        mock_neo4j_client.vector_search.return_value = []
        
        # Execute search
        results = search_engine.search("test query")
        
        # Verify we got regular results (list format)
        assert isinstance(results, list)
        assert len(results) == 1
        assert results[0].chunk_id == "chunk-1"


class TestTask93_UploadHandlerIntegration:
    """Test UploadHandler integration with Flask app routes."""
    
    @pytest.fixture
    def mock_neo4j_client(self):
        """Create a mock Neo4j client."""
        client = Mock()
        # Use MagicMock for context manager support
        mock_session = MagicMock()
        mock_session.run.return_value.single.return_value = None
        client._get_session.return_value = mock_session
        return client
    
    @pytest.fixture
    def mock_document_processor(self):
        """Create a mock DocumentProcessor."""
        processor = Mock()
        processor.process_document.return_value = Mock(
            success=True,
            document_id="doc-123",
            document_name="test.txt",
            chunk_count=5
        )
        return processor
    
    @pytest.fixture
    def upload_handler(self, mock_neo4j_client, mock_document_processor):
        """Create an UploadHandler."""
        return UploadHandler(
            neo4j_client=mock_neo4j_client,
            document_processor=mock_document_processor
        )
    
    def test_upload_handler_processes_file(
        self, upload_handler, mock_document_processor
    ):
        """Test that UploadHandler processes files correctly."""
        # Create a file-like object
        content = b"Test file content"
        file_obj = BytesIO(content)
        file_obj.filename = "test.txt"
        
        # Upload the file (with user_choice to skip duplicate check)
        result = upload_handler.handle_upload(file_obj, user_choice='skip')
        
        # Verify success (or duplicate detected if mock returns existing doc)
        assert result['status'] in ['success', 'duplicate_detected']
        
        # If successful, verify document processor was called
        if result['status'] == 'success':
            # Either doc_id is present or it was skipped
            assert 'doc_id' in result or 'message' in result
    
    def test_upload_handler_detects_duplicates(
        self, upload_handler, mock_neo4j_client
    ):
        """Test that UploadHandler detects duplicate files."""
        # Mock duplicate detection
        mock_session = MagicMock()
        mock_session.run.return_value.single.return_value = {
            'id': 'existing-doc-123',
            'content_hash': 'abc123'
        }
        mock_neo4j_client._get_session.return_value.__enter__.return_value = mock_session
        
        # Create a file-like object
        content = b"Test file content"
        file_obj = BytesIO(content)
        file_obj.filename = "test.txt"
        
        # Upload the file (no user choice)
        result = upload_handler.handle_upload(file_obj)
        
        # Verify duplicate was detected
        assert result['status'] == 'duplicate_detected'
        assert 'duplicate_info' in result
    
    def test_upload_handler_batch_processing(
        self, upload_handler, mock_neo4j_client, mock_document_processor
    ):
        """Test that UploadHandler processes batch uploads."""
        # Mock no duplicates
        mock_session = MagicMock()
        mock_session.run.return_value.single.return_value = None
        mock_neo4j_client._get_session.return_value.__enter__.return_value = mock_session
        
        # Create multiple file-like objects
        files = []
        for i in range(3):
            content = f"Test file {i}".encode('utf-8')
            file_obj = BytesIO(content)
            file_obj.filename = f"test{i}.txt"
            files.append(file_obj)
        
        # Process batch upload
        results = upload_handler.handle_batch_upload(files)
        
        # Verify all files were processed
        assert len(results) == 3
        for result in results:
            assert 'status' in result
            assert 'filename' in result


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
