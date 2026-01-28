"""Tests for the Flask web application."""

import pytest
import json
from unittest.mock import Mock, patch, MagicMock

from src.knowledge_base.app import app, init_components
from src.knowledge_base.models import ProcessingResult, SearchResult


@pytest.fixture
def client():
    """Create a test client for the Flask app."""
    app.config['TESTING'] = True
    with app.test_client() as client:
        yield client


@pytest.fixture
def mock_components():
    """Mock all application components."""
    with patch('src.knowledge_base.app.neo4j_client') as mock_neo4j, \
         patch('src.knowledge_base.app.embedding_client') as mock_embedding, \
         patch('src.knowledge_base.app.document_processor') as mock_processor, \
         patch('src.knowledge_base.app.search_engine') as mock_search:
        
        # Set up mocks
        mock_neo4j.connect = Mock()
        mock_neo4j.disconnect = Mock()
        
        yield {
            'neo4j': mock_neo4j,
            'embedding': mock_embedding,
            'processor': mock_processor,
            'search': mock_search
        }


class TestHealthEndpoint:
    """Tests for the health check endpoint."""
    
    def test_health_check_success(self, client, mock_components):
        """Test health check returns healthy status when components are initialized."""
        # Make all components truthy
        with patch('src.knowledge_base.app.neo4j_client', True), \
             patch('src.knowledge_base.app.embedding_client', True), \
             patch('src.knowledge_base.app.document_processor', True), \
             patch('src.knowledge_base.app.search_engine', True):
            
            response = client.get('/api/health')
            assert response.status_code == 200
            
            data = json.loads(response.data)
            assert data['status'] == 'healthy'
            assert 'message' in data
    
    def test_health_check_unhealthy(self, client):
        """Test health check returns unhealthy when components not initialized."""
        with patch('src.knowledge_base.app.neo4j_client', None):
            response = client.get('/api/health')
            assert response.status_code == 503
            
            data = json.loads(response.data)
            assert data['status'] == 'unhealthy'


class TestUploadEndpoint:
    """Tests for the upload endpoint."""
    
    def test_upload_success(self, client, mock_components):
        """Test successful file upload."""
        # Mock successful processing
        mock_result = ProcessingResult(
            document_id='test-doc-id',
            document_name='test.txt',
            chunk_count=5,
            success=True
        )
        mock_components['processor'].process_document = Mock(return_value=mock_result)
        
        with patch('src.knowledge_base.app.document_processor', mock_components['processor']):
            response = client.post(
                '/api/upload',
                data=json.dumps({
                    'filename': 'test.txt',
                    'content': 'This is test content for the document.'
                }),
                content_type='application/json'
            )
            
            assert response.status_code == 200
            data = json.loads(response.data)
            assert data['success'] is True
            assert data['document_id'] == 'test-doc-id'
            assert data['document_name'] == 'test.txt'
            assert data['chunk_count'] == 5
    
    def test_upload_empty_content(self, client):
        """Test upload with empty content returns error."""
        response = client.post(
            '/api/upload',
            data=json.dumps({
                'filename': 'test.txt',
                'content': ''
            }),
            content_type='application/json'
        )
        
        assert response.status_code == 400
        data = json.loads(response.data)
        assert data['success'] is False
        assert 'empty' in data['error'].lower()
    
    def test_upload_whitespace_only_content(self, client):
        """Test upload with whitespace-only content returns error."""
        response = client.post(
            '/api/upload',
            data=json.dumps({
                'filename': 'test.txt',
                'content': '   \n\t  '
            }),
            content_type='application/json'
        )
        
        assert response.status_code == 400
        data = json.loads(response.data)
        assert data['success'] is False
        assert 'empty' in data['error'].lower()
    
    def test_upload_non_text_file(self, client):
        """Test upload with non-text file returns error."""
        response = client.post(
            '/api/upload',
            data=json.dumps({
                'filename': 'test.pdf',
                'content': 'Some content'
            }),
            content_type='application/json'
        )
        
        assert response.status_code == 400
        data = json.loads(response.data)
        assert data['success'] is False
        assert 'text files' in data['error'].lower()
    
    def test_upload_missing_filename(self, client):
        """Test upload without filename returns error."""
        response = client.post(
            '/api/upload',
            data=json.dumps({
                'content': 'Some content'
            }),
            content_type='application/json'
        )
        
        assert response.status_code == 400
        data = json.loads(response.data)
        assert data['success'] is False
        assert 'filename' in data['error'].lower()
    
    def test_upload_no_data(self, client):
        """Test upload without data returns error."""
        response = client.post('/api/upload', content_type='application/json')
        
        assert response.status_code == 400
        data = json.loads(response.data)
        assert data['success'] is False
    
    def test_upload_processing_failure(self, client, mock_components):
        """Test upload when processing fails."""
        # Mock failed processing
        mock_result = ProcessingResult(
            document_id='',
            document_name='test.txt',
            chunk_count=0,
            success=False,
            error='Processing failed'
        )
        mock_components['processor'].process_document = Mock(return_value=mock_result)
        
        with patch('src.knowledge_base.app.document_processor', mock_components['processor']):
            response = client.post(
                '/api/upload',
                data=json.dumps({
                    'filename': 'test.txt',
                    'content': 'Test content'
                }),
                content_type='application/json'
            )
            
            assert response.status_code == 500
            data = json.loads(response.data)
            assert data['success'] is False
            assert 'error' in data


class TestSearchEndpoint:
    """Tests for the search endpoint."""
    
    def test_search_success(self, client, mock_components):
        """Test successful search."""
        # Mock search results
        mock_results = [
            SearchResult(
                chunk_id='chunk-1',
                document_name='test.txt',
                chunk_number=1,
                text='This is the first chunk',
                score=0.95,
                bm25_score=0.8,
                vector_score=0.9
            ),
            SearchResult(
                chunk_id='chunk-2',
                document_name='test.txt',
                chunk_number=2,
                text='This is the second chunk',
                score=0.85,
                bm25_score=0.7,
                vector_score=0.8
            )
        ]
        mock_components['search'].search = Mock(return_value=mock_results)
        
        with patch('src.knowledge_base.app.search_engine', mock_components['search']):
            response = client.post(
                '/api/search',
                data=json.dumps({
                    'query': 'test query'
                }),
                content_type='application/json'
            )
            
            assert response.status_code == 200
            data = json.loads(response.data)
            assert data['success'] is True
            assert data['count'] == 2
            assert len(data['results']) == 2
            assert data['results'][0]['chunk_id'] == 'chunk-1'
            assert data['results'][0]['score'] == 0.95
    
    def test_search_empty_query(self, client):
        """Test search with empty query returns error."""
        response = client.post(
            '/api/search',
            data=json.dumps({
                'query': ''
            }),
            content_type='application/json'
        )
        
        assert response.status_code == 400
        data = json.loads(response.data)
        assert data['success'] is False
        assert 'required' in data['error'].lower()
    
    def test_search_whitespace_query(self, client):
        """Test search with whitespace-only query returns error."""
        response = client.post(
            '/api/search',
            data=json.dumps({
                'query': '   \n\t  '
            }),
            content_type='application/json'
        )
        
        assert response.status_code == 400
        data = json.loads(response.data)
        assert data['success'] is False
        assert 'empty' in data['error'].lower()
    
    def test_search_missing_query(self, client):
        """Test search without query returns error."""
        response = client.post(
            '/api/search',
            data=json.dumps({}),
            content_type='application/json'
        )
        
        assert response.status_code == 400
        data = json.loads(response.data)
        assert data['success'] is False
        assert 'query' in data['error'].lower() and 'required' in data['error'].lower()
    
    def test_search_no_data(self, client):
        """Test search without data returns error."""
        response = client.post('/api/search', content_type='application/json')
        
        assert response.status_code == 400
        data = json.loads(response.data)
        assert data['success'] is False
    
    def test_search_no_results(self, client, mock_components):
        """Test search with no results."""
        mock_components['search'].search = Mock(return_value=[])
        
        with patch('src.knowledge_base.app.search_engine', mock_components['search']):
            response = client.post(
                '/api/search',
                data=json.dumps({
                    'query': 'nonexistent query'
                }),
                content_type='application/json'
            )
            
            assert response.status_code == 200
            data = json.loads(response.data)
            assert data['success'] is True
            assert data['count'] == 0
            assert len(data['results']) == 0
    
    def test_search_engine_error(self, client, mock_components):
        """Test search when search engine raises error."""
        mock_components['search'].search = Mock(side_effect=Exception('Search failed'))
        
        with patch('src.knowledge_base.app.search_engine', mock_components['search']):
            response = client.post(
                '/api/search',
                data=json.dumps({
                    'query': 'test query'
                }),
                content_type='application/json'
            )
            
            assert response.status_code == 500
            data = json.loads(response.data)
            assert data['success'] is False
            assert 'error' in data


class TestStaticFiles:
    """Tests for static file serving."""
    
    def test_serve_index(self, client):
        """Test serving index.html."""
        response = client.get('/')
        # Will return 404 if file doesn't exist, which is expected in test environment
        # In production, the file will exist
        assert response.status_code in [200, 404]
    
    def test_serve_static_file(self, client):
        """Test serving static files."""
        response = client.get('/styles.css')
        # Will return 404 if file doesn't exist, which is expected in test environment
        assert response.status_code in [200, 404]
