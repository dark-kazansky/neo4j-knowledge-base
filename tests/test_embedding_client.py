"""Unit tests for EmbeddingClient."""

import pytest
import requests
from unittest.mock import Mock, patch, MagicMock
from src.knowledge_base.embedding_client import EmbeddingClient
from src.knowledge_base.config import EmbeddingConfig


@pytest.fixture
def embedding_config():
    """Create a test embedding configuration."""
    return EmbeddingConfig(
        base_url="http://localhost:11434",
        model="qwen3-embedding"
    )


@pytest.fixture
def embedding_client(embedding_config):
    """Create an EmbeddingClient instance for testing."""
    return EmbeddingClient(embedding_config, timeout=5)


class TestEmbeddingClientInit:
    """Tests for EmbeddingClient initialization."""

    def test_init_with_config(self, embedding_config):
        """Test that EmbeddingClient initializes correctly with config."""
        client = EmbeddingClient(embedding_config)
        assert client.config == embedding_config
        assert client.timeout == 30  # default timeout
        assert client.endpoint == "http://localhost:11434/api/embeddings"

    def test_init_with_custom_timeout(self, embedding_config):
        """Test that EmbeddingClient accepts custom timeout."""
        client = EmbeddingClient(embedding_config, timeout=60)
        assert client.timeout == 60

    def test_endpoint_construction(self, embedding_config):
        """Test that endpoint URL is constructed correctly."""
        client = EmbeddingClient(embedding_config)
        assert client.endpoint == f"{embedding_config.base_url}/api/embeddings"


class TestGenerateEmbedding:
    """Tests for generate_embedding method."""

    def test_generate_embedding_success(self, embedding_client):
        """Test successful embedding generation."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "embedding": [0.1, 0.2, 0.3, 0.4, 0.5]
        }

        with patch('requests.post', return_value=mock_response) as mock_post:
            result = embedding_client.generate_embedding("test text")

            # Verify the result
            assert result == [0.1, 0.2, 0.3, 0.4, 0.5]
            assert len(result) == 5
            assert all(isinstance(x, float) for x in result)

            # Verify the request was made correctly
            mock_post.assert_called_once()
            call_args = mock_post.call_args
            assert call_args[0][0] == embedding_client.endpoint
            assert call_args[1]['json'] == {
                "model": "qwen3-embedding",
                "prompt": "test text"
            }
            assert call_args[1]['timeout'] == 5

    def test_generate_embedding_with_long_text(self, embedding_client):
        """Test embedding generation with long text."""
        long_text = "This is a test. " * 100
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "embedding": [0.1] * 1024  # Typical embedding dimension
        }

        with patch('requests.post', return_value=mock_response):
            result = embedding_client.generate_embedding(long_text)
            assert len(result) == 1024

    def test_generate_embedding_empty_text_raises_error(self, embedding_client):
        """Test that empty text raises ValueError."""
        with pytest.raises(ValueError, match="Text cannot be empty or None"):
            embedding_client.generate_embedding("")

    def test_generate_embedding_whitespace_only_raises_error(self, embedding_client):
        """Test that whitespace-only text raises ValueError."""
        with pytest.raises(ValueError, match="Text cannot be empty or None"):
            embedding_client.generate_embedding("   \n\t  ")

    def test_generate_embedding_none_raises_error(self, embedding_client):
        """Test that None text raises ValueError."""
        with pytest.raises(ValueError, match="Text cannot be empty or None"):
            embedding_client.generate_embedding(None)

    def test_generate_embedding_connection_error(self, embedding_client):
        """Test handling of connection errors."""
        with patch('requests.post', side_effect=requests.exceptions.ConnectionError()):
            with pytest.raises(ConnectionError, match="Failed to connect to Ollama API"):
                embedding_client.generate_embedding("test text")

    def test_generate_embedding_timeout_error(self, embedding_client):
        """Test handling of timeout errors."""
        with patch('requests.post', side_effect=requests.exceptions.Timeout()):
            with pytest.raises(TimeoutError, match="Request to Ollama API timed out"):
                embedding_client.generate_embedding("test text")

    def test_generate_embedding_http_error(self, embedding_client):
        """Test handling of HTTP errors."""
        mock_response = Mock()
        mock_response.status_code = 500
        mock_response.text = "Internal Server Error"

        with patch('requests.post', return_value=mock_response):
            with pytest.raises(RuntimeError, match="Ollama API returned status 500"):
                embedding_client.generate_embedding("test text")

    def test_generate_embedding_404_error(self, embedding_client):
        """Test handling of 404 errors (model not found)."""
        mock_response = Mock()
        mock_response.status_code = 404
        mock_response.text = "Model not found"

        with patch('requests.post', return_value=mock_response):
            with pytest.raises(RuntimeError, match="Ollama API returned status 404"):
                embedding_client.generate_embedding("test text")

    def test_generate_embedding_missing_embedding_field(self, embedding_client):
        """Test handling of response missing embedding field."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"error": "something went wrong"}

        with patch('requests.post', return_value=mock_response):
            with pytest.raises(RuntimeError, match="missing 'embedding' field"):
                embedding_client.generate_embedding("test text")

    def test_generate_embedding_invalid_json_response(self, embedding_client):
        """Test handling of invalid JSON response."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.side_effect = ValueError("Invalid JSON")

        with patch('requests.post', return_value=mock_response):
            with pytest.raises(RuntimeError, match="Failed to parse response"):
                embedding_client.generate_embedding("test text")

    def test_generate_embedding_empty_list(self, embedding_client):
        """Test handling of empty embedding list."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"embedding": []}

        with patch('requests.post', return_value=mock_response):
            with pytest.raises(RuntimeError, match="expected non-empty list"):
                embedding_client.generate_embedding("test text")

    def test_generate_embedding_non_list_response(self, embedding_client):
        """Test handling of non-list embedding response."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"embedding": "not a list"}

        with patch('requests.post', return_value=mock_response):
            with pytest.raises(RuntimeError, match="expected non-empty list"):
                embedding_client.generate_embedding("test text")

    def test_generate_embedding_non_numeric_elements(self, embedding_client):
        """Test handling of non-numeric elements in embedding."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"embedding": [0.1, "invalid", 0.3]}

        with patch('requests.post', return_value=mock_response):
            with pytest.raises(RuntimeError, match="all elements must be numbers"):
                embedding_client.generate_embedding("test text")

    def test_generate_embedding_with_integers(self, embedding_client):
        """Test that integer values in embedding are accepted."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"embedding": [1, 2, 3, 4, 5]}

        with patch('requests.post', return_value=mock_response):
            result = embedding_client.generate_embedding("test text")
            assert result == [1, 2, 3, 4, 5]

    def test_generate_embedding_with_mixed_int_float(self, embedding_client):
        """Test that mixed integer and float values are accepted."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"embedding": [1, 2.5, 3, 4.7, 5]}

        with patch('requests.post', return_value=mock_response):
            result = embedding_client.generate_embedding("test text")
            assert result == [1, 2.5, 3, 4.7, 5]

    def test_generate_embedding_request_exception(self, embedding_client):
        """Test handling of generic request exceptions."""
        with patch('requests.post', side_effect=requests.exceptions.RequestException("Network error")):
            with pytest.raises(RuntimeError, match="Request to Ollama API failed"):
                embedding_client.generate_embedding("test text")


class TestEmbeddingClientEdgeCases:
    """Tests for edge cases and boundary conditions."""

    def test_special_characters_in_text(self, embedding_client):
        """Test embedding generation with special characters."""
        special_text = "Hello! @#$%^&*() 你好 🎉"
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"embedding": [0.1, 0.2, 0.3]}

        with patch('requests.post', return_value=mock_response) as mock_post:
            result = embedding_client.generate_embedding(special_text)
            assert len(result) == 3
            # Verify the special text was sent correctly
            assert mock_post.call_args[1]['json']['prompt'] == special_text

    def test_newlines_in_text(self, embedding_client):
        """Test embedding generation with newlines."""
        text_with_newlines = "Line 1\nLine 2\nLine 3"
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"embedding": [0.1, 0.2]}

        with patch('requests.post', return_value=mock_response):
            result = embedding_client.generate_embedding(text_with_newlines)
            assert len(result) == 2

    def test_very_small_embedding_dimension(self, embedding_client):
        """Test handling of very small embedding dimensions."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"embedding": [0.5]}

        with patch('requests.post', return_value=mock_response):
            result = embedding_client.generate_embedding("test")
            assert result == [0.5]

    def test_large_embedding_dimension(self, embedding_client):
        """Test handling of large embedding dimensions."""
        large_embedding = [0.1] * 4096
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"embedding": large_embedding}

        with patch('requests.post', return_value=mock_response):
            result = embedding_client.generate_embedding("test")
            assert len(result) == 4096

    def test_negative_values_in_embedding(self, embedding_client):
        """Test that negative values in embeddings are accepted."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"embedding": [-0.5, 0.3, -0.1, 0.8]}

        with patch('requests.post', return_value=mock_response):
            result = embedding_client.generate_embedding("test")
            assert result == [-0.5, 0.3, -0.1, 0.8]

    def test_zero_values_in_embedding(self, embedding_client):
        """Test that zero values in embeddings are accepted."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"embedding": [0.0, 0.0, 0.0]}

        with patch('requests.post', return_value=mock_response):
            result = embedding_client.generate_embedding("test")
            assert result == [0.0, 0.0, 0.0]
