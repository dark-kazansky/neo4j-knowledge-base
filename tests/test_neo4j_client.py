"""Unit tests for Neo4jClient."""

import pytest
from unittest.mock import Mock, patch, MagicMock
from datetime import datetime
from src.knowledge_base.neo4j_client import Neo4jClient
from src.knowledge_base.config import Neo4jConfig
from src.knowledge_base.models import Document


class TestNeo4jClientConnection:
    """Test Neo4jClient connection management."""

    def test_init_creates_client_without_connection(self, neo4j_config):
        """Test that initializing client doesn't automatically connect."""
        client = Neo4jClient(neo4j_config)
        assert client.config == neo4j_config
        assert client._driver is None

    @patch('src.knowledge_base.neo4j_client.GraphDatabase')
    def test_connect_establishes_connection(self, mock_graph_db, neo4j_config):
        """Test that connect() establishes a connection to Neo4j."""
        # Setup mock
        mock_driver = Mock()
        mock_graph_db.driver.return_value = mock_driver
        
        # Create client and connect
        client = Neo4jClient(neo4j_config)
        client.connect()
        
        # Verify driver was created with correct parameters
        mock_graph_db.driver.assert_called_once_with(
            neo4j_config.uri,
            auth=(neo4j_config.username, neo4j_config.password)
        )
        
        # Verify connectivity was checked
        mock_driver.verify_connectivity.assert_called_once()
        
        # Verify driver is stored
        assert client._driver == mock_driver

    @patch('src.knowledge_base.neo4j_client.GraphDatabase')
    def test_connect_idempotent(self, mock_graph_db, neo4j_config):
        """Test that calling connect() multiple times doesn't create multiple connections."""
        # Setup mock
        mock_driver = Mock()
        mock_graph_db.driver.return_value = mock_driver
        
        # Create client and connect twice
        client = Neo4jClient(neo4j_config)
        client.connect()
        client.connect()
        
        # Verify driver was created only once
        mock_graph_db.driver.assert_called_once()

    @patch('src.knowledge_base.neo4j_client.GraphDatabase')
    def test_disconnect_closes_connection(self, mock_graph_db, neo4j_config):
        """Test that disconnect() closes the connection."""
        # Setup mock
        mock_driver = Mock()
        mock_graph_db.driver.return_value = mock_driver
        
        # Create client, connect, then disconnect
        client = Neo4jClient(neo4j_config)
        client.connect()
        client.disconnect()
        
        # Verify driver was closed
        mock_driver.close.assert_called_once()
        
        # Verify driver is cleared
        assert client._driver is None

    def test_disconnect_when_not_connected(self, neo4j_config):
        """Test that disconnect() is safe to call when not connected."""
        client = Neo4jClient(neo4j_config)
        # Should not raise an exception
        client.disconnect()
        assert client._driver is None

    @patch('src.knowledge_base.neo4j_client.GraphDatabase')
    def test_driver_property_returns_driver_when_connected(self, mock_graph_db, neo4j_config):
        """Test that driver property returns the driver when connected."""
        # Setup mock
        mock_driver = Mock()
        mock_graph_db.driver.return_value = mock_driver
        
        # Create client and connect
        client = Neo4jClient(neo4j_config)
        client.connect()
        
        # Verify driver property returns the driver
        assert client.driver == mock_driver

    def test_driver_property_raises_when_not_connected(self, neo4j_config):
        """Test that driver property raises RuntimeError when not connected."""
        client = Neo4jClient(neo4j_config)
        
        with pytest.raises(RuntimeError, match="Not connected to Neo4j"):
            _ = client.driver

    @patch('src.knowledge_base.neo4j_client.GraphDatabase')
    def test_get_session_returns_session(self, mock_graph_db, neo4j_config):
        """Test that _get_session() returns a session with correct database."""
        # Setup mock
        mock_driver = Mock()
        mock_session = Mock()
        mock_driver.session.return_value = mock_session
        mock_graph_db.driver.return_value = mock_driver
        
        # Create client and connect
        client = Neo4jClient(neo4j_config)
        client.connect()
        
        # Get session
        session = client._get_session()
        
        # Verify session was created with correct database
        mock_driver.session.assert_called_once_with(database=neo4j_config.database)
        assert session == mock_session

    def test_get_session_raises_when_not_connected(self, neo4j_config):
        """Test that _get_session() raises RuntimeError when not connected."""
        client = Neo4jClient(neo4j_config)
        
        with pytest.raises(RuntimeError, match="Not connected to Neo4j"):
            client._get_session()

    @patch('src.knowledge_base.neo4j_client.GraphDatabase')
    def test_connection_with_custom_config(self, mock_graph_db):
        """Test connection with custom configuration values."""
        # Create custom config
        custom_config = Neo4jConfig(
            uri="bolt://custom-host:7687",
            database="custom_db",
            username="custom_user",
            password="custom_pass"
        )
        
        # Setup mock
        mock_driver = Mock()
        mock_graph_db.driver.return_value = mock_driver
        
        # Create client and connect
        client = Neo4jClient(custom_config)
        client.connect()
        
        # Verify driver was created with custom parameters
        mock_graph_db.driver.assert_called_once_with(
            "bolt://custom-host:7687",
            auth=("custom_user", "custom_pass")
        )


class TestNeo4jClientDocumentOperations:
    """Test Neo4jClient document operations."""

    @patch('src.knowledge_base.neo4j_client.GraphDatabase')
    @patch('src.knowledge_base.neo4j_client.uuid.uuid4')
    def test_create_document_success(self, mock_uuid, mock_graph_db, neo4j_config):
        """Test successful document creation."""
        # Setup mocks
        mock_driver = Mock()
        mock_session = MagicMock()
        mock_result = Mock()
        mock_record = Mock()
        
        test_id = "test-uuid-123"
        mock_uuid.return_value = Mock(hex=test_id)
        mock_record.__getitem__ = Mock(return_value=test_id)
        mock_result.single.return_value = mock_record
        mock_session.run.return_value = mock_result
        mock_driver.session.return_value.__enter__ = Mock(return_value=mock_session)
        mock_driver.session.return_value.__exit__ = Mock(return_value=False)
        mock_graph_db.driver.return_value = mock_driver
        
        # Create client and connect
        client = Neo4jClient(neo4j_config)
        client.connect()
        
        # Create document
        doc_id = client.create_document("test.txt", "This is test content")
        
        # Verify the query was executed
        assert mock_session.run.called
        call_args = mock_session.run.call_args
        query = call_args[0][0]
        params = call_args[1]
        
        # Verify query structure
        assert "CREATE (d:Document" in query
        assert "id: $id" in query
        assert "name: $name" in query
        assert "fulltext: $fulltext" in query
        assert "createdAt: datetime()" in query
        
        # Verify parameters
        assert params["name"] == "test.txt"
        assert params["fulltext"] == "This is test content"
        assert "id" in params
        
        # Verify return value
        assert doc_id == test_id

    @patch('src.knowledge_base.neo4j_client.GraphDatabase')
    def test_create_document_with_empty_content(self, mock_graph_db, neo4j_config):
        """Test creating document with empty content."""
        # Setup mocks
        mock_driver = Mock()
        mock_session = MagicMock()
        mock_result = Mock()
        mock_record = Mock()
        
        test_id = "test-uuid-456"
        mock_record.__getitem__ = Mock(return_value=test_id)
        mock_result.single.return_value = mock_record
        mock_session.run.return_value = mock_result
        mock_driver.session.return_value.__enter__ = Mock(return_value=mock_session)
        mock_driver.session.return_value.__exit__ = Mock(return_value=False)
        mock_graph_db.driver.return_value = mock_driver
        
        # Create client and connect
        client = Neo4jClient(neo4j_config)
        client.connect()
        
        # Create document with empty content
        doc_id = client.create_document("empty.txt", "")
        
        # Verify it was created
        assert doc_id == test_id
        call_args = mock_session.run.call_args
        params = call_args[1]
        assert params["fulltext"] == ""

    @patch('src.knowledge_base.neo4j_client.GraphDatabase')
    def test_get_document_by_id_success(self, mock_graph_db, neo4j_config):
        """Test successful document retrieval."""
        # Setup mocks
        mock_driver = Mock()
        mock_session = MagicMock()
        mock_result = Mock()
        mock_record = Mock()
        
        test_id = "test-uuid-789"
        test_name = "retrieved.txt"
        test_content = "Retrieved content"
        test_datetime = datetime(2024, 1, 1, 12, 0, 0)
        
        # Mock the record to return values
        def getitem(key):
            return {
                "id": test_id,
                "name": test_name,
                "fulltext": test_content,
                "created_at": test_datetime
            }[key]
        
        mock_record.__getitem__ = Mock(side_effect=getitem)
        mock_result.single.return_value = mock_record
        mock_session.run.return_value = mock_result
        mock_driver.session.return_value.__enter__ = Mock(return_value=mock_session)
        mock_driver.session.return_value.__exit__ = Mock(return_value=False)
        mock_graph_db.driver.return_value = mock_driver
        
        # Create client and connect
        client = Neo4jClient(neo4j_config)
        client.connect()
        
        # Get document
        doc = client.get_document_by_id(test_id)
        
        # Verify the query was executed
        assert mock_session.run.called
        call_args = mock_session.run.call_args
        query = call_args[0][0]
        params = call_args[1]
        
        # Verify query structure
        assert "MATCH (d:Document {id: $id})" in query
        assert "RETURN" in query
        
        # Verify parameters
        assert params["id"] == test_id
        
        # Verify returned document
        assert doc is not None
        assert isinstance(doc, Document)
        assert doc.id == test_id
        assert doc.name == test_name
        assert doc.fulltext == test_content
        assert doc.created_at == test_datetime

    @patch('src.knowledge_base.neo4j_client.GraphDatabase')
    def test_get_document_by_id_not_found(self, mock_graph_db, neo4j_config):
        """Test retrieving non-existent document returns None."""
        # Setup mocks
        mock_driver = Mock()
        mock_session = MagicMock()
        mock_result = Mock()
        
        # Return None for single() to indicate no record found
        mock_result.single.return_value = None
        mock_session.run.return_value = mock_result
        mock_driver.session.return_value.__enter__ = Mock(return_value=mock_session)
        mock_driver.session.return_value.__exit__ = Mock(return_value=False)
        mock_graph_db.driver.return_value = mock_driver
        
        # Create client and connect
        client = Neo4jClient(neo4j_config)
        client.connect()
        
        # Try to get non-existent document
        doc = client.get_document_by_id("non-existent-id")
        
        # Verify None is returned
        assert doc is None

    @patch('src.knowledge_base.neo4j_client.GraphDatabase')
    def test_get_document_by_id_with_neo4j_datetime(self, mock_graph_db, neo4j_config):
        """Test document retrieval with Neo4j datetime object."""
        # Setup mocks
        mock_driver = Mock()
        mock_session = MagicMock()
        mock_result = Mock()
        mock_record = Mock()
        
        test_id = "test-uuid-neo4j"
        test_datetime = datetime(2024, 1, 1, 12, 0, 0)
        
        # Mock Neo4j datetime object with to_native method
        mock_neo4j_datetime = Mock()
        mock_neo4j_datetime.to_native.return_value = test_datetime
        
        # Mock the record to return values
        def getitem(key):
            return {
                "id": test_id,
                "name": "test.txt",
                "fulltext": "content",
                "created_at": mock_neo4j_datetime
            }[key]
        
        mock_record.__getitem__ = Mock(side_effect=getitem)
        mock_result.single.return_value = mock_record
        mock_session.run.return_value = mock_result
        mock_driver.session.return_value.__enter__ = Mock(return_value=mock_session)
        mock_driver.session.return_value.__exit__ = Mock(return_value=False)
        mock_graph_db.driver.return_value = mock_driver
        
        # Create client and connect
        client = Neo4jClient(neo4j_config)
        client.connect()
        
        # Get document
        doc = client.get_document_by_id(test_id)
        
        # Verify datetime was converted
        assert doc is not None
        assert doc.created_at == test_datetime
        mock_neo4j_datetime.to_native.assert_called_once()


class TestNeo4jClientChunkOperations:
    """Test Neo4jClient chunk operations."""

    @patch('src.knowledge_base.neo4j_client.GraphDatabase')
    @patch('src.knowledge_base.neo4j_client.uuid.uuid4')
    def test_create_chunk_success(self, mock_uuid, mock_graph_db, neo4j_config):
        """Test successful chunk creation."""
        # Setup mocks
        mock_driver = Mock()
        mock_session = MagicMock()
        mock_result = Mock()
        mock_record = Mock()
        
        test_chunk_id = "chunk-uuid-123"
        mock_uuid.return_value = Mock(hex=test_chunk_id)
        mock_record.__getitem__ = Mock(return_value=test_chunk_id)
        mock_result.single.return_value = mock_record
        mock_session.run.return_value = mock_result
        mock_driver.session.return_value.__enter__ = Mock(return_value=mock_session)
        mock_driver.session.return_value.__exit__ = Mock(return_value=False)
        mock_graph_db.driver.return_value = mock_driver
        
        # Create client and connect
        client = Neo4jClient(neo4j_config)
        client.connect()
        
        # Create chunk
        test_vector = [0.1, 0.2, 0.3, 0.4]
        chunk_id = client.create_chunk("doc-id-123", 1, "This is chunk text", test_vector)
        
        # Verify the query was executed
        assert mock_session.run.called
        call_args = mock_session.run.call_args
        query = call_args[0][0]
        params = call_args[1]
        
        # Verify query structure
        assert "CREATE (c:Chunk" in query
        assert "id: $id" in query
        assert "chunkNumber: $chunk_number" in query
        assert "fulltext: $fulltext" in query
        assert "vector: $vector" in query
        assert "createdAt: datetime()" in query
        
        # Verify parameters
        assert params["chunk_number"] == 1
        assert params["fulltext"] == "This is chunk text"
        assert params["vector"] == test_vector
        assert "id" in params
        
        # Verify return value
        assert chunk_id == test_chunk_id

    @patch('src.knowledge_base.neo4j_client.GraphDatabase')
    def test_create_chunk_with_empty_vector(self, mock_graph_db, neo4j_config):
        """Test creating chunk with empty vector."""
        # Setup mocks
        mock_driver = Mock()
        mock_session = MagicMock()
        mock_result = Mock()
        mock_record = Mock()
        
        test_chunk_id = "chunk-uuid-456"
        mock_record.__getitem__ = Mock(return_value=test_chunk_id)
        mock_result.single.return_value = mock_record
        mock_session.run.return_value = mock_result
        mock_driver.session.return_value.__enter__ = Mock(return_value=mock_session)
        mock_driver.session.return_value.__exit__ = Mock(return_value=False)
        mock_graph_db.driver.return_value = mock_driver
        
        # Create client and connect
        client = Neo4jClient(neo4j_config)
        client.connect()
        
        # Create chunk with empty vector
        chunk_id = client.create_chunk("doc-id", 1, "text", [])
        
        # Verify it was created
        assert chunk_id == test_chunk_id
        call_args = mock_session.run.call_args
        params = call_args[1]
        assert params["vector"] == []

    @patch('src.knowledge_base.neo4j_client.GraphDatabase')
    def test_create_contains_relationship_success(self, mock_graph_db, neo4j_config):
        """Test successful CONTAINS relationship creation."""
        # Setup mocks
        mock_driver = Mock()
        mock_session = MagicMock()
        mock_result = Mock()
        
        mock_session.run.return_value = mock_result
        mock_driver.session.return_value.__enter__ = Mock(return_value=mock_session)
        mock_driver.session.return_value.__exit__ = Mock(return_value=False)
        mock_graph_db.driver.return_value = mock_driver
        
        # Create client and connect
        client = Neo4jClient(neo4j_config)
        client.connect()
        
        # Create CONTAINS relationship
        client.create_contains_relationship("doc-id-123", "chunk-id-456")
        
        # Verify the query was executed
        assert mock_session.run.called
        call_args = mock_session.run.call_args
        query = call_args[0][0]
        params = call_args[1]
        
        # Verify query structure
        assert "MATCH (d:Document {id: $document_id})" in query
        assert "MATCH (c:Chunk {id: $chunk_id})" in query
        assert "CREATE (d)-[:CONTAINS]->(c)" in query
        
        # Verify parameters
        assert params["document_id"] == "doc-id-123"
        assert params["chunk_id"] == "chunk-id-456"

    @patch('src.knowledge_base.neo4j_client.GraphDatabase')
    def test_create_next_relationship_success(self, mock_graph_db, neo4j_config):
        """Test successful NEXT relationship creation."""
        # Setup mocks
        mock_driver = Mock()
        mock_session = MagicMock()
        mock_result = Mock()
        
        mock_session.run.return_value = mock_result
        mock_driver.session.return_value.__enter__ = Mock(return_value=mock_session)
        mock_driver.session.return_value.__exit__ = Mock(return_value=False)
        mock_graph_db.driver.return_value = mock_driver
        
        # Create client and connect
        client = Neo4jClient(neo4j_config)
        client.connect()
        
        # Create NEXT relationship
        client.create_next_relationship("chunk-id-1", "chunk-id-2")
        
        # Verify the query was executed
        assert mock_session.run.called
        call_args = mock_session.run.call_args
        query = call_args[0][0]
        params = call_args[1]
        
        # Verify query structure
        assert "MATCH (c1:Chunk {id: $from_chunk_id})" in query
        assert "MATCH (c2:Chunk {id: $to_chunk_id})" in query
        assert "CREATE (c1)-[:NEXT]->(c2)" in query
        
        # Verify parameters
        assert params["from_chunk_id"] == "chunk-id-1"
        assert params["to_chunk_id"] == "chunk-id-2"


class TestNeo4jClientIndexOperations:
    """Test Neo4jClient index operations."""

    @patch('src.knowledge_base.neo4j_client.GraphDatabase')
    def test_create_indexes_success(self, mock_graph_db, neo4j_config):
        """Test successful index creation."""
        # Setup mocks
        mock_driver = Mock()
        mock_session = MagicMock()
        mock_result = Mock()
        
        mock_session.run.return_value = mock_result
        mock_driver.session.return_value.__enter__ = Mock(return_value=mock_session)
        mock_driver.session.return_value.__exit__ = Mock(return_value=False)
        mock_graph_db.driver.return_value = mock_driver
        
        # Create client and connect
        client = Neo4jClient(neo4j_config)
        client.connect()
        
        # Create indexes
        client.create_indexes()
        
        # Verify all 4 index creation queries were executed
        assert mock_session.run.call_count == 4
        
        # Check first call (fulltext index)
        first_call = mock_session.run.call_args_list[0]
        fulltext_query = first_call[0][0]
        assert "CREATE FULLTEXT INDEX chunk_fulltext_index" in fulltext_query
        assert "FOR (c:Chunk) ON EACH [c.fulltext]" in fulltext_query
        
        # Check second call (vector index)
        second_call = mock_session.run.call_args_list[1]
        vector_query = second_call[0][0]
        assert "CREATE VECTOR INDEX chunk_vector_index" in vector_query
        assert "FOR (c:Chunk) ON c.vector" in vector_query
        assert "vector.dimensions" in vector_query
        assert "4096" in vector_query
        assert "vector.similarity_function" in vector_query
        assert "cosine" in vector_query
        
        # Check third call (document name index)
        third_call = mock_session.run.call_args_list[2]
        name_query = third_call[0][0]
        assert "CREATE INDEX document_name_index" in name_query
        assert "FOR (d:Document) ON (d.name)" in name_query
        
        # Check fourth call (document content_hash index)
        fourth_call = mock_session.run.call_args_list[3]
        hash_query = fourth_call[0][0]
        assert "CREATE INDEX document_content_hash_index" in hash_query
        assert "FOR (d:Document) ON (d.content_hash)" in hash_query

    @patch('src.knowledge_base.neo4j_client.GraphDatabase')
    def test_create_indexes_idempotent(self, mock_graph_db, neo4j_config):
        """Test that create_indexes is idempotent and doesn't fail if indexes exist."""
        # Setup mocks
        mock_driver = Mock()
        mock_session = MagicMock()
        
        # Mock that indexes already exist (no exception raised)
        mock_session.run.return_value = Mock()
        mock_driver.session.return_value.__enter__ = Mock(return_value=mock_session)
        mock_driver.session.return_value.__exit__ = Mock(return_value=False)
        mock_graph_db.driver.return_value = mock_driver
        
        # Create client and connect
        client = Neo4jClient(neo4j_config)
        client.connect()
        
        # Create indexes twice - should not raise exception
        client.create_indexes()
        client.create_indexes()
        
        # Verify queries were executed both times
        assert mock_session.run.call_count == 8  # 4 indexes * 2 calls

    @patch('src.knowledge_base.neo4j_client.GraphDatabase')
    def test_create_indexes_handles_already_exists_error(self, mock_graph_db, neo4j_config):
        """Test that create_indexes handles 'already exists' errors gracefully."""
        # Setup mocks
        mock_driver = Mock()
        mock_session = MagicMock()
        
        # Mock that first index creation raises "already exists" error
        mock_session.run.side_effect = [
            Exception("Index already exists"),
            Mock(),  # Second call succeeds
            Mock(),  # Third call succeeds
            Mock()   # Fourth call succeeds
        ]
        mock_driver.session.return_value.__enter__ = Mock(return_value=mock_session)
        mock_driver.session.return_value.__exit__ = Mock(return_value=False)
        mock_graph_db.driver.return_value = mock_driver
        
        # Create client and connect
        client = Neo4jClient(neo4j_config)
        client.connect()
        
        # Create indexes - should not raise exception
        client.create_indexes()
        
        # Verify all 4 queries were attempted
        assert mock_session.run.call_count == 4

    @patch('src.knowledge_base.neo4j_client.GraphDatabase')
    def test_create_indexes_handles_equivalent_error(self, mock_graph_db, neo4j_config):
        """Test that create_indexes handles 'equivalent' errors gracefully."""
        # Setup mocks
        mock_driver = Mock()
        mock_session = MagicMock()
        
        # Mock that index creation raises "equivalent" error
        mock_session.run.side_effect = [
            Exception("An equivalent index already exists"),
            Mock(),  # Second call succeeds
            Mock(),  # Third call succeeds
            Mock()   # Fourth call succeeds
        ]
        mock_driver.session.return_value.__enter__ = Mock(return_value=mock_session)
        mock_driver.session.return_value.__exit__ = Mock(return_value=False)
        mock_graph_db.driver.return_value = mock_driver
        
        # Create client and connect
        client = Neo4jClient(neo4j_config)
        client.connect()
        
        # Create indexes - should not raise exception
        client.create_indexes()
        
        # Verify all 4 queries were attempted
        assert mock_session.run.call_count == 4

    @patch('src.knowledge_base.neo4j_client.GraphDatabase')
    def test_create_indexes_raises_other_errors(self, mock_graph_db, neo4j_config):
        """Test that create_indexes raises non-existence errors."""
        # Setup mocks
        mock_driver = Mock()
        mock_session = MagicMock()
        
        # Mock that index creation raises a different error
        mock_session.run.side_effect = Exception("Connection timeout")
        mock_driver.session.return_value.__enter__ = Mock(return_value=mock_session)
        mock_driver.session.return_value.__exit__ = Mock(return_value=False)
        mock_graph_db.driver.return_value = mock_driver
        
        # Create client and connect
        client = Neo4jClient(neo4j_config)
        client.connect()
        
        # Create indexes - should raise the exception
        with pytest.raises(Exception, match="Connection timeout"):
            client.create_indexes()


class TestNeo4jClientSearchOperations:
    """Test Neo4jClient search operations."""

    @patch('src.knowledge_base.neo4j_client.GraphDatabase')
    def test_bm25_search_success(self, mock_graph_db, neo4j_config):
        """Test successful BM25 search."""
        # Setup mocks
        mock_driver = Mock()
        mock_session = MagicMock()
        mock_result = Mock()
        
        # Mock search results
        mock_records = [
            {
                "chunk_id": "chunk-1",
                "document_id": "doc-1",
                "document_name": "doc1.txt",
                "chunk_number": 1,
                "text": "This is the first chunk",
                "score": 0.95
            },
            {
                "chunk_id": "chunk-2",
                "document_id": "doc-2",
                "document_name": "doc2.txt",
                "chunk_number": 2,
                "text": "This is the second chunk",
                "score": 0.75
            }
        ]
        
        # Mock the result iterator
        mock_result.__iter__ = Mock(return_value=iter(mock_records))
        mock_session.run.return_value = mock_result
        mock_driver.session.return_value.__enter__ = Mock(return_value=mock_session)
        mock_driver.session.return_value.__exit__ = Mock(return_value=False)
        mock_graph_db.driver.return_value = mock_driver
        
        # Create client and connect
        client = Neo4jClient(neo4j_config)
        client.connect()
        
        # Execute BM25 search
        results = client.bm25_search("test query", 10)
        
        # Verify the query was executed
        assert mock_session.run.called
        call_args = mock_session.run.call_args
        query = call_args[0][0]
        params = call_args[1]
        
        # Verify query structure
        assert "CALL db.index.fulltext.queryNodes('chunk_fulltext_index'" in query
        assert "MATCH (d:Document)-[:CONTAINS]->(node)" in query
        assert "ORDER BY score DESC" in query
        assert "LIMIT $limit" in query
        
        # Verify parameters
        assert params["search_query"] == "test query"
        assert params["limit"] == 10
        
        # Verify results
        assert len(results) == 2
        assert results[0].chunk_id == "chunk-1"
        assert results[0].document_name == "doc1.txt"
        assert results[0].chunk_number == 1
        assert results[0].text == "This is the first chunk"
        assert results[0].score == 0.95
        assert results[0].bm25_score == 0.95
        assert results[1].chunk_id == "chunk-2"
        assert results[1].score == 0.75

    @patch('src.knowledge_base.neo4j_client.GraphDatabase')
    def test_bm25_search_empty_results(self, mock_graph_db, neo4j_config):
        """Test BM25 search with no results."""
        # Setup mocks
        mock_driver = Mock()
        mock_session = MagicMock()
        mock_result = Mock()
        
        # Mock empty results
        mock_result.__iter__ = Mock(return_value=iter([]))
        mock_session.run.return_value = mock_result
        mock_driver.session.return_value.__enter__ = Mock(return_value=mock_session)
        mock_driver.session.return_value.__exit__ = Mock(return_value=False)
        mock_graph_db.driver.return_value = mock_driver
        
        # Create client and connect
        client = Neo4jClient(neo4j_config)
        client.connect()
        
        # Execute BM25 search
        results = client.bm25_search("nonexistent query", 10)
        
        # Verify empty results
        assert len(results) == 0
        assert results == []

    @patch('src.knowledge_base.neo4j_client.GraphDatabase')
    def test_bm25_search_with_limit(self, mock_graph_db, neo4j_config):
        """Test BM25 search respects limit parameter."""
        # Setup mocks
        mock_driver = Mock()
        mock_session = MagicMock()
        mock_result = Mock()
        
        # Mock search results (only 3 results even though we might have more)
        mock_records = [
            {
                "chunk_id": f"chunk-{i}",
                "document_id": f"doc-{i}",
                "document_name": f"doc{i}.txt",
                "chunk_number": i,
                "text": f"Chunk {i}",
                "score": 1.0 - (i * 0.1)
            }
            for i in range(1, 4)
        ]
        
        mock_result.__iter__ = Mock(return_value=iter(mock_records))
        mock_session.run.return_value = mock_result
        mock_driver.session.return_value.__enter__ = Mock(return_value=mock_session)
        mock_driver.session.return_value.__exit__ = Mock(return_value=False)
        mock_graph_db.driver.return_value = mock_driver
        
        # Create client and connect
        client = Neo4jClient(neo4j_config)
        client.connect()
        
        # Execute BM25 search with limit of 3
        results = client.bm25_search("test", 3)
        
        # Verify limit was passed
        call_args = mock_session.run.call_args
        params = call_args[1]
        assert params["limit"] == 3
        
        # Verify results
        assert len(results) == 3

    @patch('src.knowledge_base.neo4j_client.GraphDatabase')
    def test_bm25_search_score_ordering(self, mock_graph_db, neo4j_config):
        """Test BM25 search returns results ordered by score."""
        # Setup mocks
        mock_driver = Mock()
        mock_session = MagicMock()
        mock_result = Mock()
        
        # Mock search results in descending score order
        mock_records = [
            {"chunk_id": "chunk-1", "document_id": "doc-1", "document_name": "doc.txt", "chunk_number": 1, "text": "text1", "score": 0.95},
            {"chunk_id": "chunk-2", "document_id": "doc-1", "document_name": "doc.txt", "chunk_number": 2, "text": "text2", "score": 0.85},
            {"chunk_id": "chunk-3", "document_id": "doc-1", "document_name": "doc.txt", "chunk_number": 3, "text": "text3", "score": 0.75},
        ]
        
        mock_result.__iter__ = Mock(return_value=iter(mock_records))
        mock_session.run.return_value = mock_result
        mock_driver.session.return_value.__enter__ = Mock(return_value=mock_session)
        mock_driver.session.return_value.__exit__ = Mock(return_value=False)
        mock_graph_db.driver.return_value = mock_driver
        
        # Create client and connect
        client = Neo4jClient(neo4j_config)
        client.connect()
        
        # Execute BM25 search
        results = client.bm25_search("test", 10)
        
        # Verify results are in descending score order
        assert len(results) == 3
        assert results[0].score == 0.95
        assert results[1].score == 0.85
        assert results[2].score == 0.75
        # Verify scores are descending
        for i in range(len(results) - 1):
            assert results[i].score >= results[i + 1].score

    @patch('src.knowledge_base.neo4j_client.GraphDatabase')
    def test_vector_search_success(self, mock_graph_db, neo4j_config):
        """Test successful vector similarity search."""
        # Setup mocks
        mock_driver = Mock()
        mock_session = MagicMock()
        mock_result = Mock()
        
        # Mock search results
        mock_records = [
            {
                "chunk_id": "chunk-1",
                "document_id": "doc-1",
                "document_name": "doc1.txt",
                "chunk_number": 1,
                "text": "This is the first chunk",
                "score": 0.92
            },
            {
                "chunk_id": "chunk-2",
                "document_id": "doc-2",
                "document_name": "doc2.txt",
                "chunk_number": 2,
                "text": "This is the second chunk",
                "score": 0.85
            }
        ]
        
        # Mock the result iterator
        mock_result.__iter__ = Mock(return_value=iter(mock_records))
        mock_session.run.return_value = mock_result
        mock_driver.session.return_value.__enter__ = Mock(return_value=mock_session)
        mock_driver.session.return_value.__exit__ = Mock(return_value=False)
        mock_graph_db.driver.return_value = mock_driver
        
        # Create client and connect
        client = Neo4jClient(neo4j_config)
        client.connect()
        
        # Execute vector search
        test_vector = [0.1] * 4096
        results = client.vector_search(test_vector, 10)
        
        # Verify the query was executed
        assert mock_session.run.called
        call_args = mock_session.run.call_args
        query = call_args[0][0]
        params = call_args[1]
        
        # Verify query structure
        assert "CALL db.index.vector.queryNodes('chunk_vector_index'" in query
        assert "MATCH (d:Document)-[:CONTAINS]->(node)" in query
        assert "ORDER BY score DESC" in query
        
        # Verify parameters
        assert params["query_vector"] == test_vector
        assert params["limit"] == 10
        
        # Verify results
        assert len(results) == 2
        assert results[0].chunk_id == "chunk-1"
        assert results[0].document_name == "doc1.txt"
        assert results[0].chunk_number == 1
        assert results[0].text == "This is the first chunk"
        assert results[0].score == 0.92
        assert results[0].vector_score == 0.92
        assert results[1].chunk_id == "chunk-2"
        assert results[1].score == 0.85

    @patch('src.knowledge_base.neo4j_client.GraphDatabase')
    def test_vector_search_empty_results(self, mock_graph_db, neo4j_config):
        """Test vector search with no results."""
        # Setup mocks
        mock_driver = Mock()
        mock_session = MagicMock()
        mock_result = Mock()
        
        # Mock empty results
        mock_result.__iter__ = Mock(return_value=iter([]))
        mock_session.run.return_value = mock_result
        mock_driver.session.return_value.__enter__ = Mock(return_value=mock_session)
        mock_driver.session.return_value.__exit__ = Mock(return_value=False)
        mock_graph_db.driver.return_value = mock_driver
        
        # Create client and connect
        client = Neo4jClient(neo4j_config)
        client.connect()
        
        # Execute vector search
        test_vector = [0.1] * 4096
        results = client.vector_search(test_vector, 10)
        
        # Verify empty results
        assert len(results) == 0
        assert results == []

    @patch('src.knowledge_base.neo4j_client.GraphDatabase')
    def test_vector_search_with_limit(self, mock_graph_db, neo4j_config):
        """Test vector search respects limit parameter."""
        # Setup mocks
        mock_driver = Mock()
        mock_session = MagicMock()
        mock_result = Mock()
        
        # Mock search results (only 3 results even though we might have more)
        mock_records = [
            {
                "chunk_id": f"chunk-{i}",
                "document_id": f"doc-{i}",
                "document_name": f"doc{i}.txt",
                "chunk_number": i,
                "text": f"Chunk {i}",
                "score": 1.0 - (i * 0.1)
            }
            for i in range(1, 4)
        ]
        
        mock_result.__iter__ = Mock(return_value=iter(mock_records))
        mock_session.run.return_value = mock_result
        mock_driver.session.return_value.__enter__ = Mock(return_value=mock_session)
        mock_driver.session.return_value.__exit__ = Mock(return_value=False)
        mock_graph_db.driver.return_value = mock_driver
        
        # Create client and connect
        client = Neo4jClient(neo4j_config)
        client.connect()
        
        # Execute vector search with limit of 3
        test_vector = [0.1] * 4096
        results = client.vector_search(test_vector, 3)
        
        # Verify limit was passed
        call_args = mock_session.run.call_args
        params = call_args[1]
        assert params["limit"] == 3
        
        # Verify results
        assert len(results) == 3

    @patch('src.knowledge_base.neo4j_client.GraphDatabase')
    def test_vector_search_score_ordering(self, mock_graph_db, neo4j_config):
        """Test vector search returns results ordered by score."""
        # Setup mocks
        mock_driver = Mock()
        mock_session = MagicMock()
        mock_result = Mock()
        
        # Mock search results in descending score order
        mock_records = [
            {"chunk_id": "chunk-1", "document_id": "doc-1", "document_name": "doc.txt", "chunk_number": 1, "text": "text1", "score": 0.95},
            {"chunk_id": "chunk-2", "document_id": "doc-1", "document_name": "doc.txt", "chunk_number": 2, "text": "text2", "score": 0.88},
            {"chunk_id": "chunk-3", "document_id": "doc-1", "document_name": "doc.txt", "chunk_number": 3, "text": "text3", "score": 0.72},
        ]
        
        mock_result.__iter__ = Mock(return_value=iter(mock_records))
        mock_session.run.return_value = mock_result
        mock_driver.session.return_value.__enter__ = Mock(return_value=mock_session)
        mock_driver.session.return_value.__exit__ = Mock(return_value=False)
        mock_graph_db.driver.return_value = mock_driver
        
        # Create client and connect
        client = Neo4jClient(neo4j_config)
        client.connect()
        
        # Execute vector search
        test_vector = [0.1] * 4096
        results = client.vector_search(test_vector, 10)
        
        # Verify results are in descending score order
        assert len(results) == 3
        assert results[0].score == 0.95
        assert results[1].score == 0.88
        assert results[2].score == 0.72
        # Verify scores are descending
        for i in range(len(results) - 1):
            assert results[i].score >= results[i + 1].score
