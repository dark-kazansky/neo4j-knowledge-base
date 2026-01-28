"""Unit tests for UploadHandler."""

import hashlib
import pytest
from unittest.mock import Mock, MagicMock, patch
from src.knowledge_base.upload_handler import UploadHandler


class TestUploadHandler:
    """Test suite for UploadHandler class."""
    
    @pytest.fixture
    def upload_handler(self):
        """Create an UploadHandler instance for testing."""
        # We don't need real dependencies for compute_content_hash tests
        return UploadHandler(neo4j_client=None, document_processor=None)
    
    @pytest.fixture
    def mock_neo4j_client(self):
        """Create a mock Neo4j client."""
        mock_client = Mock()
        mock_client._get_session = Mock()
        return mock_client
    
    @pytest.fixture
    def upload_handler_with_mocks(self, mock_neo4j_client):
        """Create an UploadHandler instance with mocked dependencies."""
        return UploadHandler(neo4j_client=mock_neo4j_client, document_processor=None)
    
    def test_compute_content_hash_basic(self, upload_handler):
        """Test basic hash computation."""
        content = b"Hello, World!"
        hash_result = upload_handler.compute_content_hash(content)
        
        # Verify it's a valid SHA-256 hash (64 hex characters)
        assert isinstance(hash_result, str)
        assert len(hash_result) == 64
        assert all(c in "0123456789abcdef" for c in hash_result)
    
    def test_compute_content_hash_consistency(self, upload_handler):
        """Test that same content produces same hash."""
        content = b"Test content for consistency"
        hash1 = upload_handler.compute_content_hash(content)
        hash2 = upload_handler.compute_content_hash(content)
        
        assert hash1 == hash2
    
    def test_compute_content_hash_matches_hashlib(self, upload_handler):
        """Test that hash matches direct hashlib computation."""
        content = b"Test content"
        handler_hash = upload_handler.compute_content_hash(content)
        expected_hash = hashlib.sha256(content).hexdigest()
        
        assert handler_hash == expected_hash
    
    def test_compute_content_hash_empty_content(self, upload_handler):
        """Test hash computation with empty content."""
        content = b""
        hash_result = upload_handler.compute_content_hash(content)
        
        # Empty content should still produce a valid hash
        assert isinstance(hash_result, str)
        assert len(hash_result) == 64
        
        # Verify it matches expected hash for empty content
        expected = hashlib.sha256(b"").hexdigest()
        assert hash_result == expected
    
    def test_compute_content_hash_large_content(self, upload_handler):
        """Test hash computation with large content."""
        # Create 1MB of content
        content = b"x" * (1024 * 1024)
        hash_result = upload_handler.compute_content_hash(content)
        
        # Should still produce valid hash
        assert isinstance(hash_result, str)
        assert len(hash_result) == 64
        
        # Verify correctness
        expected = hashlib.sha256(content).hexdigest()
        assert hash_result == expected
    
    def test_compute_content_hash_different_content(self, upload_handler):
        """Test that different content produces different hashes."""
        content1 = b"Content A"
        content2 = b"Content B"
        
        hash1 = upload_handler.compute_content_hash(content1)
        hash2 = upload_handler.compute_content_hash(content2)
        
        assert hash1 != hash2
    
    def test_compute_content_hash_unicode_content(self, upload_handler):
        """Test hash computation with unicode content."""
        # Unicode string encoded as bytes
        content = "Hello 世界 🌍".encode('utf-8')
        hash_result = upload_handler.compute_content_hash(content)
        
        # Should produce valid hash
        assert isinstance(hash_result, str)
        assert len(hash_result) == 64
        
        # Verify correctness
        expected = hashlib.sha256(content).hexdigest()
        assert hash_result == expected
    
    def test_compute_content_hash_binary_content(self, upload_handler):
        """Test hash computation with binary content."""
        # Binary content with null bytes and special characters
        content = bytes(range(256))
        hash_result = upload_handler.compute_content_hash(content)
        
        # Should produce valid hash
        assert isinstance(hash_result, str)
        assert len(hash_result) == 64
        
        # Verify correctness
        expected = hashlib.sha256(content).hexdigest()
        assert hash_result == expected


class TestCheckDuplicates:
    """Test suite for check_duplicates method."""
    
    @pytest.fixture
    def mock_neo4j_client(self):
        """Create a mock Neo4j client."""
        mock_client = Mock()
        return mock_client
    
    @pytest.fixture
    def upload_handler(self, mock_neo4j_client):
        """Create an UploadHandler instance with mocked Neo4j client."""
        return UploadHandler(neo4j_client=mock_neo4j_client, document_processor=None)
    
    def test_check_duplicates_no_duplicates(self, upload_handler, mock_neo4j_client):
        """Test check_duplicates when no duplicates exist."""
        # Setup mock session
        mock_session = MagicMock()
        mock_neo4j_client._get_session = MagicMock(return_value=mock_session)
        
        # Mock query results - no matches
        mock_session.__enter__.return_value.run.return_value.single.return_value = None
        
        # Call check_duplicates
        result = upload_handler.check_duplicates("test.pdf", "abc123hash")
        
        # Verify result
        assert result['filename_duplicate'] is False
        assert result['content_duplicate'] is False
        assert result['existing_doc_id'] is None
        
        # Verify queries were executed
        assert mock_session.__enter__.return_value.run.call_count == 2  # filename query + content query
    
    def test_check_duplicates_filename_only(self, upload_handler, mock_neo4j_client):
        """Test check_duplicates when only filename matches."""
        # Setup mock session
        mock_session = MagicMock()
        mock_neo4j_client._get_session = MagicMock(return_value=mock_session)
        
        # Mock filename query result - match found
        mock_filename_record = Mock()
        mock_filename_record.__getitem__ = lambda self, key: {
            "id": "doc-123",
            "content_hash": "different-hash"
        }[key]
        
        # First call returns filename match, second call returns no content match
        mock_session.__enter__.return_value.run.return_value.single.side_effect = [mock_filename_record, None]
        
        # Call check_duplicates
        result = upload_handler.check_duplicates("test.pdf", "abc123hash")
        
        # Verify result
        assert result['filename_duplicate'] is True
        assert result['content_duplicate'] is False
        assert result['existing_doc_id'] == "doc-123"
    
    def test_check_duplicates_content_only(self, upload_handler, mock_neo4j_client):
        """Test check_duplicates when only content hash matches."""
        # Setup mock session
        mock_session = MagicMock()
        mock_neo4j_client._get_session = MagicMock(return_value=mock_session)
        
        # Mock content query result - match found
        mock_content_record = Mock()
        mock_content_record.__getitem__ = lambda self, key: {
            "id": "doc-456"
        }[key]
        
        # First call returns no filename match, second call returns content match
        mock_session.__enter__.return_value.run.return_value.single.side_effect = [None, mock_content_record]
        
        # Call check_duplicates
        result = upload_handler.check_duplicates("different.pdf", "abc123hash")
        
        # Verify result
        assert result['filename_duplicate'] is False
        assert result['content_duplicate'] is True
        assert result['existing_doc_id'] == "doc-456"
    
    def test_check_duplicates_both_filename_and_content(self, upload_handler, mock_neo4j_client):
        """Test check_duplicates when both filename and content match (same file)."""
        # Setup mock session
        mock_session = MagicMock()
        mock_neo4j_client._get_session = MagicMock(return_value=mock_session)
        
        # Mock filename query result - match found with same content hash
        mock_filename_record = Mock()
        mock_filename_record.__getitem__ = lambda self, key: {
            "id": "doc-789",
            "content_hash": "abc123hash"
        }[key]
        
        # Only filename query is executed since content match is detected
        mock_session.__enter__.return_value.run.return_value.single.return_value = mock_filename_record
        
        # Call check_duplicates
        result = upload_handler.check_duplicates("test.pdf", "abc123hash")
        
        # Verify result
        assert result['filename_duplicate'] is True
        assert result['content_duplicate'] is True
        assert result['existing_doc_id'] == "doc-789"
        
        # Verify only one query was executed (filename query)
        assert mock_session.__enter__.return_value.run.call_count == 1
    
    def test_check_duplicates_empty_filename(self, upload_handler, mock_neo4j_client):
        """Test check_duplicates with empty filename."""
        # Setup mock session
        mock_session = MagicMock()
        mock_neo4j_client._get_session = MagicMock(return_value=mock_session)
        
        # Mock query results - no matches
        mock_session.__enter__.return_value.run.return_value.single.return_value = None
        
        # Call check_duplicates with empty filename
        result = upload_handler.check_duplicates("", "abc123hash")
        
        # Verify result
        assert result['filename_duplicate'] is False
        assert result['content_duplicate'] is False
        assert result['existing_doc_id'] is None
    
    def test_check_duplicates_empty_content_hash(self, upload_handler, mock_neo4j_client):
        """Test check_duplicates with empty content hash."""
        # Setup mock session
        mock_session = MagicMock()
        mock_neo4j_client._get_session = MagicMock(return_value=mock_session)
        
        # Mock query results - no matches
        mock_session.__enter__.return_value.run.return_value.single.return_value = None
        
        # Call check_duplicates with empty content hash
        result = upload_handler.check_duplicates("test.pdf", "")
        
        # Verify result
        assert result['filename_duplicate'] is False
        assert result['content_duplicate'] is False
        assert result['existing_doc_id'] is None
    
    def test_check_duplicates_special_characters_in_filename(self, upload_handler, mock_neo4j_client):
        """Test check_duplicates with special characters in filename."""
        # Setup mock session
        mock_session = MagicMock()
        mock_neo4j_client._get_session = MagicMock(return_value=mock_session)
        
        # Mock query results - no matches
        mock_session.__enter__.return_value.run.return_value.single.return_value = None
        
        # Call check_duplicates with special characters
        result = upload_handler.check_duplicates("test (1) [copy].pdf", "abc123hash")
        
        # Verify result
        assert result['filename_duplicate'] is False
        assert result['content_duplicate'] is False
        assert result['existing_doc_id'] is None
    
    def test_check_duplicates_database_error(self, upload_handler, mock_neo4j_client):
        """Test check_duplicates handles database errors."""
        # Setup mock session to raise an exception
        mock_session = MagicMock()
        mock_neo4j_client._get_session = MagicMock(return_value=mock_session)
        mock_session.__enter__.return_value.run.side_effect = Exception("Database connection error")
        
        # Call check_duplicates and expect exception to be raised
        with pytest.raises(Exception) as exc_info:
            upload_handler.check_duplicates("test.pdf", "abc123hash")
        
        assert "Database connection error" in str(exc_info.value)
    
    def test_check_duplicates_multiple_documents_same_content(self, upload_handler, mock_neo4j_client):
        """Test check_duplicates when multiple documents have same content (returns first match)."""
        # Setup mock session
        mock_session = MagicMock()
        mock_neo4j_client._get_session = MagicMock(return_value=mock_session)
        
        # Mock content query result - match found (LIMIT 1 ensures only one result)
        mock_content_record = Mock()
        mock_content_record.__getitem__ = lambda self, key: {
            "id": "doc-first"
        }[key]
        
        # First call returns no filename match, second call returns content match
        mock_session.__enter__.return_value.run.return_value.single.side_effect = [None, mock_content_record]
        
        # Call check_duplicates
        result = upload_handler.check_duplicates("new-file.pdf", "abc123hash")
        
        # Verify result - should return first matching document
        assert result['filename_duplicate'] is False
        assert result['content_duplicate'] is True
        assert result['existing_doc_id'] == "doc-first"



class TestHandleUpload:
    """Test suite for handle_upload method."""
    
    @pytest.fixture
    def mock_neo4j_client(self):
        """Create a mock Neo4j client."""
        mock_client = Mock()
        mock_client._get_session = Mock()
        return mock_client
    
    @pytest.fixture
    def mock_document_processor(self):
        """Create a mock document processor."""
        mock_processor = Mock()
        return mock_processor
    
    @pytest.fixture
    def upload_handler(self, mock_neo4j_client, mock_document_processor):
        """Create an UploadHandler instance with mocked dependencies."""
        return UploadHandler(neo4j_client=mock_neo4j_client, document_processor=mock_document_processor)
    
    @pytest.fixture
    def mock_file(self):
        """Create a mock file object."""
        mock_file = Mock()
        mock_file.filename = "test.txt"
        mock_file.read.return_value = b"Test file content"
        mock_file.seek = Mock()
        return mock_file
    
    def test_handle_upload_no_duplicates(self, upload_handler, mock_file, mock_document_processor):
        """Test uploading a file with no duplicates."""
        # Mock check_duplicates to return no duplicates
        upload_handler.check_duplicates = Mock(return_value={
            'filename_duplicate': False,
            'content_duplicate': False,
            'existing_doc_id': None
        })
        
        # Mock document processor to return success
        from src.knowledge_base.models import ProcessingResult
        mock_document_processor.process_document.return_value = ProcessingResult(
            document_id="doc-123",
            document_name="test.txt",
            chunk_count=5,
            success=True
        )
        
        # Call handle_upload
        result = upload_handler.handle_upload(mock_file)
        
        # Verify result
        assert result['status'] == 'success'
        assert result['message'] == 'File uploaded successfully'
        assert result['doc_id'] == 'doc-123'
        
        # Verify file was read
        mock_file.seek.assert_called_once_with(0)
        mock_file.read.assert_called_once()
        
        # Verify document processor was called
        mock_document_processor.process_document.assert_called_once()
    
    def test_handle_upload_duplicate_detected_no_choice(self, upload_handler, mock_file):
        """Test that duplicate detection returns duplicate_detected status when no user_choice provided."""
        # Mock check_duplicates to return duplicate
        upload_handler.check_duplicates = Mock(return_value={
            'filename_duplicate': True,
            'content_duplicate': False,
            'existing_doc_id': 'doc-existing'
        })
        
        # Call handle_upload without user_choice
        result = upload_handler.handle_upload(mock_file)
        
        # Verify result
        assert result['status'] == 'duplicate_detected'
        assert result['message'] == 'Duplicate file detected'
        assert 'duplicate_info' in result
        assert result['duplicate_info']['filename_duplicate'] is True
    
    def test_handle_upload_skip_choice(self, upload_handler, mock_file):
        """Test skip choice preserves existing document."""
        # Mock check_duplicates to return duplicate
        upload_handler.check_duplicates = Mock(return_value={
            'filename_duplicate': True,
            'content_duplicate': True,
            'existing_doc_id': 'doc-existing'
        })
        
        # Call handle_upload with skip choice
        result = upload_handler.handle_upload(mock_file, user_choice='skip')
        
        # Verify result
        assert result['status'] == 'success'
        assert result['message'] == 'File skipped, existing document preserved'
        assert result['doc_id'] == 'doc-existing'
    
    def test_handle_upload_replace_choice(self, upload_handler, mock_file, mock_document_processor):
        """Test replace choice deletes old document and uploads new one."""
        # Mock check_duplicates to return duplicate
        upload_handler.check_duplicates = Mock(return_value={
            'filename_duplicate': True,
            'content_duplicate': False,
            'existing_doc_id': 'doc-old'
        })
        
        # Mock _delete_document
        upload_handler._delete_document = Mock()
        
        # Mock document processor to return success
        from src.knowledge_base.models import ProcessingResult
        mock_document_processor.process_document.return_value = ProcessingResult(
            document_id="doc-new",
            document_name="test.txt",
            chunk_count=5,
            success=True
        )
        
        # Call handle_upload with replace choice
        result = upload_handler.handle_upload(mock_file, user_choice='replace')
        
        # Verify result
        assert result['status'] == 'success'
        assert result['message'] == 'File uploaded successfully'
        assert result['doc_id'] == 'doc-new'
        
        # Verify old document was deleted
        upload_handler._delete_document.assert_called_once_with('doc-old')
        
        # Verify new document was uploaded
        mock_document_processor.process_document.assert_called_once()
    
    def test_handle_upload_keep_both_choice(self, upload_handler, mock_file, mock_document_processor):
        """Test keep_both choice generates unique filename."""
        # Mock check_duplicates to return duplicate
        upload_handler.check_duplicates = Mock(return_value={
            'filename_duplicate': True,
            'content_duplicate': False,
            'existing_doc_id': 'doc-existing'
        })
        
        # Mock generate_unique_filename
        upload_handler.generate_unique_filename = Mock(return_value="test_20240101_120000.txt")
        
        # Mock document processor to return success
        from src.knowledge_base.models import ProcessingResult
        mock_document_processor.process_document.return_value = ProcessingResult(
            document_id="doc-new",
            document_name="test_20240101_120000.txt",
            chunk_count=5,
            success=True
        )
        
        # Call handle_upload with keep_both choice
        result = upload_handler.handle_upload(mock_file, user_choice='keep_both')
        
        # Verify result
        assert result['status'] == 'success'
        assert result['message'] == 'File uploaded successfully'
        assert result['doc_id'] == 'doc-new'
        
        # Verify unique filename was generated
        upload_handler.generate_unique_filename.assert_called_once_with('test.txt')
        
        # Verify document processor was called with unique filename
        call_args = mock_document_processor.process_document.call_args
        assert call_args[0][0] == "test_20240101_120000.txt"  # filename argument
    
    def test_handle_upload_invalid_choice(self, upload_handler, mock_file):
        """Test invalid user_choice returns error."""
        # Mock check_duplicates to return duplicate
        upload_handler.check_duplicates = Mock(return_value={
            'filename_duplicate': True,
            'content_duplicate': False,
            'existing_doc_id': 'doc-existing'
        })
        
        # Call handle_upload with invalid choice
        result = upload_handler.handle_upload(mock_file, user_choice='invalid')
        
        # Verify result
        assert result['status'] == 'error'
        assert 'Invalid user_choice' in result['message']
    
    def test_handle_upload_processing_failure(self, upload_handler, mock_file, mock_document_processor):
        """Test handling of document processing failure."""
        # Mock check_duplicates to return no duplicates
        upload_handler.check_duplicates = Mock(return_value={
            'filename_duplicate': False,
            'content_duplicate': False,
            'existing_doc_id': None
        })
        
        # Mock document processor to return failure
        from src.knowledge_base.models import ProcessingResult
        mock_document_processor.process_document.return_value = ProcessingResult(
            document_id="",
            document_name="test.txt",
            chunk_count=0,
            success=False,
            error="Processing failed"
        )
        
        # Call handle_upload
        result = upload_handler.handle_upload(mock_file)
        
        # Verify result
        assert result['status'] == 'error'
        assert 'Processing failed' in result['message']
    
    def test_handle_upload_unicode_decode_error(self, upload_handler):
        """Test handling of non-UTF-8 file content."""
        # Create mock file with non-UTF-8 content
        mock_file = Mock()
        mock_file.filename = "binary.dat"
        mock_file.read.return_value = b'\xff\xfe\x00\x00'  # Invalid UTF-8
        mock_file.seek = Mock()
        
        # Mock check_duplicates to return no duplicates
        upload_handler.check_duplicates = Mock(return_value={
            'filename_duplicate': False,
            'content_duplicate': False,
            'existing_doc_id': None
        })
        
        # Call handle_upload
        result = upload_handler.handle_upload(mock_file)
        
        # Verify result
        assert result['status'] == 'error'
        assert 'UTF-8' in result['message']
    
    def test_handle_upload_exception_handling(self, upload_handler, mock_file):
        """Test general exception handling."""
        # Mock check_duplicates to raise exception
        upload_handler.check_duplicates = Mock(side_effect=Exception("Database error"))
        
        # Call handle_upload
        result = upload_handler.handle_upload(mock_file)
        
        # Verify result
        assert result['status'] == 'error'
        assert 'Database error' in result['message']


class TestGenerateUniqueFilename:
    """Test suite for generate_unique_filename method."""
    
    @pytest.fixture
    def upload_handler(self):
        """Create an UploadHandler instance for testing."""
        return UploadHandler(neo4j_client=None, document_processor=None)
    
    def test_generate_unique_filename_with_extension(self, upload_handler):
        """Test generating unique filename with extension."""
        result = upload_handler.generate_unique_filename("test.txt")
        
        # Verify format: name_YYYYMMDD_HHMMSS.ext
        assert result.startswith("test_")
        assert result.endswith(".txt")
        assert len(result) == len("test_20240101_120000.txt")
    
    def test_generate_unique_filename_without_extension(self, upload_handler):
        """Test generating unique filename without extension."""
        result = upload_handler.generate_unique_filename("testfile")
        
        # Verify format: name_YYYYMMDD_HHMMSS
        assert result.startswith("testfile_")
        assert len(result) == len("testfile_20240101_120000")
    
    def test_generate_unique_filename_multiple_dots(self, upload_handler):
        """Test generating unique filename with multiple dots."""
        result = upload_handler.generate_unique_filename("file.tar.gz")
        
        # Verify format: name_YYYYMMDD_HHMMSS.ext (preserves last extension)
        assert result.startswith("file.tar_")
        assert result.endswith(".gz")
    
    def test_generate_unique_filename_consistency(self, upload_handler):
        """Test that generated filenames are unique over time."""
        import time
        
        result1 = upload_handler.generate_unique_filename("test.txt")
        time.sleep(1.1)  # Wait to ensure different timestamp
        result2 = upload_handler.generate_unique_filename("test.txt")
        
        # Verify filenames are different
        assert result1 != result2
    
    def test_generate_unique_filename_empty_string(self, upload_handler):
        """Test generating unique filename with empty string."""
        result = upload_handler.generate_unique_filename("")
        
        # Verify format: _YYYYMMDD_HHMMSS
        assert result.startswith("_")
        assert len(result) == len("_20240101_120000")



class TestHandleBatchUpload:
    """Test suite for handle_batch_upload method."""
    
    @pytest.fixture
    def mock_neo4j_client(self):
        """Create a mock Neo4j client."""
        mock_client = Mock()
        mock_client._get_session = Mock()
        return mock_client
    
    @pytest.fixture
    def mock_document_processor(self):
        """Create a mock document processor."""
        mock_processor = Mock()
        return mock_processor
    
    @pytest.fixture
    def upload_handler(self, mock_neo4j_client, mock_document_processor):
        """Create an UploadHandler instance with mocked dependencies."""
        return UploadHandler(neo4j_client=mock_neo4j_client, document_processor=mock_document_processor)
    
    def create_mock_file(self, filename, content=b"Test content"):
        """Helper to create a mock file object."""
        mock_file = Mock()
        mock_file.filename = filename
        mock_file.read.return_value = content
        mock_file.seek = Mock()
        return mock_file
    
    def test_handle_batch_upload_empty_list(self, upload_handler):
        """Test batch upload with empty file list."""
        results = upload_handler.handle_batch_upload([])
        
        # Verify empty results
        assert results == []
    
    def test_handle_batch_upload_single_file(self, upload_handler, mock_document_processor):
        """Test batch upload with single file."""
        # Create mock file
        mock_file = self.create_mock_file("test1.txt")
        
        # Mock check_duplicates to return no duplicates
        upload_handler.check_duplicates = Mock(return_value={
            'filename_duplicate': False,
            'content_duplicate': False,
            'existing_doc_id': None
        })
        
        # Mock document processor to return success
        from src.knowledge_base.models import ProcessingResult
        mock_document_processor.process_document.return_value = ProcessingResult(
            document_id="doc-1",
            document_name="test1.txt",
            chunk_count=5,
            success=True
        )
        
        # Call handle_batch_upload
        results = upload_handler.handle_batch_upload([mock_file])
        
        # Verify results
        assert len(results) == 1
        assert results[0]['status'] == 'success'
        assert results[0]['filename'] == 'test1.txt'
        assert results[0]['doc_id'] == 'doc-1'
    
    def test_handle_batch_upload_multiple_files_no_duplicates(self, upload_handler, mock_document_processor):
        """Test batch upload with multiple files, no duplicates."""
        # Create mock files
        mock_files = [
            self.create_mock_file("test1.txt", b"Content 1"),
            self.create_mock_file("test2.txt", b"Content 2"),
            self.create_mock_file("test3.txt", b"Content 3")
        ]
        
        # Mock check_duplicates to return no duplicates
        upload_handler.check_duplicates = Mock(return_value={
            'filename_duplicate': False,
            'content_duplicate': False,
            'existing_doc_id': None
        })
        
        # Mock document processor to return success
        from src.knowledge_base.models import ProcessingResult
        mock_document_processor.process_document.side_effect = [
            ProcessingResult(document_id="doc-1", document_name="test1.txt", chunk_count=5, success=True),
            ProcessingResult(document_id="doc-2", document_name="test2.txt", chunk_count=3, success=True),
            ProcessingResult(document_id="doc-3", document_name="test3.txt", chunk_count=7, success=True)
        ]
        
        # Call handle_batch_upload
        results = upload_handler.handle_batch_upload(mock_files)
        
        # Verify results
        assert len(results) == 3
        
        # Verify each result
        assert results[0]['status'] == 'success'
        assert results[0]['filename'] == 'test1.txt'
        assert results[0]['doc_id'] == 'doc-1'
        
        assert results[1]['status'] == 'success'
        assert results[1]['filename'] == 'test2.txt'
        assert results[1]['doc_id'] == 'doc-2'
        
        assert results[2]['status'] == 'success'
        assert results[2]['filename'] == 'test3.txt'
        assert results[2]['doc_id'] == 'doc-3'
        
        # Verify document processor was called 3 times
        assert mock_document_processor.process_document.call_count == 3
    
    def test_handle_batch_upload_with_duplicates(self, upload_handler):
        """Test batch upload with some duplicate files."""
        # Create mock files
        mock_files = [
            self.create_mock_file("test1.txt", b"Content 1"),
            self.create_mock_file("test2.txt", b"Content 2"),  # This will be a duplicate
            self.create_mock_file("test3.txt", b"Content 3")
        ]
        
        # Mock check_duplicates to return different results for each file
        upload_handler.check_duplicates = Mock(side_effect=[
            {'filename_duplicate': False, 'content_duplicate': False, 'existing_doc_id': None},
            {'filename_duplicate': True, 'content_duplicate': True, 'existing_doc_id': 'doc-existing'},
            {'filename_duplicate': False, 'content_duplicate': False, 'existing_doc_id': None}
        ])
        
        # Mock document processor to return success for non-duplicates
        from src.knowledge_base.models import ProcessingResult
        upload_handler.document_processor.process_document.side_effect = [
            ProcessingResult(document_id="doc-1", document_name="test1.txt", chunk_count=5, success=True),
            ProcessingResult(document_id="doc-3", document_name="test3.txt", chunk_count=7, success=True)
        ]
        
        # Call handle_batch_upload
        results = upload_handler.handle_batch_upload(mock_files)
        
        # Verify results
        assert len(results) == 3
        
        # First file: success
        assert results[0]['status'] == 'success'
        assert results[0]['filename'] == 'test1.txt'
        
        # Second file: duplicate detected
        assert results[1]['status'] == 'duplicate_detected'
        assert results[1]['filename'] == 'test2.txt'
        assert 'duplicate_info' in results[1]
        
        # Third file: success
        assert results[2]['status'] == 'success'
        assert results[2]['filename'] == 'test3.txt'
    
    def test_handle_batch_upload_independent_duplicate_checking(self, upload_handler, mock_document_processor):
        """Test that each file is checked for duplicates independently."""
        # Create mock files with same content but different names
        mock_files = [
            self.create_mock_file("file1.txt", b"Same content"),
            self.create_mock_file("file2.txt", b"Same content"),
            self.create_mock_file("file3.txt", b"Different content")
        ]
        
        # Track check_duplicates calls
        check_calls = []
        
        def track_check_duplicates(filename, content_hash):
            check_calls.append((filename, content_hash))
            # First two files have same content hash, third is different
            if filename in ["file1.txt", "file2.txt"]:
                return {'filename_duplicate': False, 'content_duplicate': False, 'existing_doc_id': None}
            else:
                return {'filename_duplicate': False, 'content_duplicate': False, 'existing_doc_id': None}
        
        upload_handler.check_duplicates = Mock(side_effect=track_check_duplicates)
        
        # Mock document processor to return success
        from src.knowledge_base.models import ProcessingResult
        mock_document_processor.process_document.side_effect = [
            ProcessingResult(document_id="doc-1", document_name="file1.txt", chunk_count=5, success=True),
            ProcessingResult(document_id="doc-2", document_name="file2.txt", chunk_count=5, success=True),
            ProcessingResult(document_id="doc-3", document_name="file3.txt", chunk_count=5, success=True)
        ]
        
        # Call handle_batch_upload
        results = upload_handler.handle_batch_upload(mock_files)
        
        # Verify check_duplicates was called for each file independently
        assert len(check_calls) == 3
        assert check_calls[0][0] == "file1.txt"
        assert check_calls[1][0] == "file2.txt"
        assert check_calls[2][0] == "file3.txt"
        
        # Verify all files were processed successfully
        assert len(results) == 3
        assert all(r['status'] == 'success' for r in results)
    
    def test_handle_batch_upload_sequential_processing(self, upload_handler, mock_document_processor):
        """Test that files are processed sequentially, not in parallel."""
        # Create mock files
        mock_files = [
            self.create_mock_file("test1.txt"),
            self.create_mock_file("test2.txt"),
            self.create_mock_file("test3.txt")
        ]
        
        # Track processing order
        processing_order = []
        
        def track_processing(filename, content, content_hash):
            processing_order.append(filename)
            from src.knowledge_base.models import ProcessingResult
            return ProcessingResult(
                document_id=f"doc-{len(processing_order)}",
                document_name=filename,
                chunk_count=5,
                success=True
            )
        
        # Mock check_duplicates to return no duplicates
        upload_handler.check_duplicates = Mock(return_value={
            'filename_duplicate': False,
            'content_duplicate': False,
            'existing_doc_id': None
        })
        
        mock_document_processor.process_document.side_effect = track_processing
        
        # Call handle_batch_upload
        results = upload_handler.handle_batch_upload(mock_files)
        
        # Verify files were processed in order
        assert processing_order == ["test1.txt", "test2.txt", "test3.txt"]
        
        # Verify results are in order
        assert results[0]['filename'] == 'test1.txt'
        assert results[1]['filename'] == 'test2.txt'
        assert results[2]['filename'] == 'test3.txt'
    
    def test_handle_batch_upload_with_errors(self, upload_handler, mock_document_processor):
        """Test batch upload continues processing after errors."""
        # Create mock files
        mock_files = [
            self.create_mock_file("test1.txt"),
            self.create_mock_file("test2.txt"),  # This will fail
            self.create_mock_file("test3.txt")
        ]
        
        # Mock check_duplicates to return no duplicates
        upload_handler.check_duplicates = Mock(return_value={
            'filename_duplicate': False,
            'content_duplicate': False,
            'existing_doc_id': None
        })
        
        # Mock document processor to fail on second file
        from src.knowledge_base.models import ProcessingResult
        mock_document_processor.process_document.side_effect = [
            ProcessingResult(document_id="doc-1", document_name="test1.txt", chunk_count=5, success=True),
            ProcessingResult(document_id="", document_name="test2.txt", chunk_count=0, success=False, error="Processing failed"),
            ProcessingResult(document_id="doc-3", document_name="test3.txt", chunk_count=5, success=True)
        ]
        
        # Call handle_batch_upload
        results = upload_handler.handle_batch_upload(mock_files)
        
        # Verify all files were attempted
        assert len(results) == 3
        
        # First file: success
        assert results[0]['status'] == 'success'
        assert results[0]['filename'] == 'test1.txt'
        
        # Second file: error
        assert results[1]['status'] == 'error'
        assert results[1]['filename'] == 'test2.txt'
        
        # Third file: success (processing continued after error)
        assert results[2]['status'] == 'success'
        assert results[2]['filename'] == 'test3.txt'
    
    def test_handle_batch_upload_all_duplicates(self, upload_handler):
        """Test batch upload where all files are duplicates."""
        # Create mock files
        mock_files = [
            self.create_mock_file("test1.txt"),
            self.create_mock_file("test2.txt"),
            self.create_mock_file("test3.txt")
        ]
        
        # Mock check_duplicates to return duplicates for all files
        upload_handler.check_duplicates = Mock(return_value={
            'filename_duplicate': True,
            'content_duplicate': True,
            'existing_doc_id': 'doc-existing'
        })
        
        # Call handle_batch_upload
        results = upload_handler.handle_batch_upload(mock_files)
        
        # Verify all files were detected as duplicates
        assert len(results) == 3
        assert all(r['status'] == 'duplicate_detected' for r in results)
        assert all('duplicate_info' in r for r in results)
    
    def test_handle_batch_upload_mixed_scenarios(self, upload_handler, mock_document_processor):
        """Test batch upload with mixed scenarios: success, duplicate, error."""
        # Create mock files
        mock_files = [
            self.create_mock_file("success.txt", b"Content 1"),
            self.create_mock_file("duplicate.txt", b"Content 2"),
            self.create_mock_file("error.txt", b"Content 3"),
            self.create_mock_file("success2.txt", b"Content 4")
        ]
        
        # Mock check_duplicates with different results
        upload_handler.check_duplicates = Mock(side_effect=[
            {'filename_duplicate': False, 'content_duplicate': False, 'existing_doc_id': None},
            {'filename_duplicate': True, 'content_duplicate': False, 'existing_doc_id': 'doc-dup'},
            {'filename_duplicate': False, 'content_duplicate': False, 'existing_doc_id': None},
            {'filename_duplicate': False, 'content_duplicate': False, 'existing_doc_id': None}
        ])
        
        # Mock document processor with different results
        from src.knowledge_base.models import ProcessingResult
        mock_document_processor.process_document.side_effect = [
            ProcessingResult(document_id="doc-1", document_name="success.txt", chunk_count=5, success=True),
            ProcessingResult(document_id="", document_name="error.txt", chunk_count=0, success=False, error="Failed"),
            ProcessingResult(document_id="doc-4", document_name="success2.txt", chunk_count=3, success=True)
        ]
        
        # Call handle_batch_upload
        results = upload_handler.handle_batch_upload(mock_files)
        
        # Verify results
        assert len(results) == 4
        
        assert results[0]['status'] == 'success'
        assert results[0]['filename'] == 'success.txt'
        
        assert results[1]['status'] == 'duplicate_detected'
        assert results[1]['filename'] == 'duplicate.txt'
        
        assert results[2]['status'] == 'error'
        assert results[2]['filename'] == 'error.txt'
        
        assert results[3]['status'] == 'success'
        assert results[3]['filename'] == 'success2.txt'
