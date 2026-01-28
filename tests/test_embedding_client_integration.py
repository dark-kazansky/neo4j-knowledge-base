"""Integration tests for EmbeddingClient with real Ollama service."""

import pytest
import requests
from src.knowledge_base.embedding_client import EmbeddingClient
from src.knowledge_base.config import EmbeddingConfig


def is_ollama_available():
    """Check if Ollama service is available."""
    try:
        response = requests.get("http://localhost:11434/api/tags", timeout=2)
        return response.status_code == 200
    except (requests.exceptions.ConnectionError, requests.exceptions.Timeout):
        return False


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
    return EmbeddingClient(embedding_config, timeout=30)


@pytest.mark.skipif(not is_ollama_available(), reason="Ollama service not available")
class TestEmbeddingClientIntegration:
    """Integration tests with real Ollama service."""

    def test_generate_embedding_real_service(self, embedding_client):
        """Test embedding generation with real Ollama service."""
        text = "This is a test sentence for embedding generation."
        
        try:
            embedding = embedding_client.generate_embedding(text)
            
            # Verify the embedding is valid
            assert isinstance(embedding, list)
            assert len(embedding) > 0
            assert all(isinstance(x, (int, float)) for x in embedding)
            
            # qwen3-embedding typically produces 1024-dimensional vectors
            # but we don't enforce this strictly in case the model changes
            assert len(embedding) >= 100  # At least some reasonable dimension
            
            print(f"Generated embedding with dimension: {len(embedding)}")
            
        except Exception as e:
            pytest.fail(f"Failed to generate embedding with real service: {str(e)}")

    def test_generate_embedding_consistency(self, embedding_client):
        """Test that the same text produces consistent embeddings."""
        text = "Consistency test"
        
        try:
            embedding1 = embedding_client.generate_embedding(text)
            embedding2 = embedding_client.generate_embedding(text)
            
            # Embeddings should be identical for the same input
            assert len(embedding1) == len(embedding2)
            
            # Check if embeddings are very similar (allowing for minor floating point differences)
            for i in range(len(embedding1)):
                assert abs(embedding1[i] - embedding2[i]) < 1e-6
                
        except Exception as e:
            pytest.fail(f"Failed consistency test: {str(e)}")

    def test_generate_embedding_different_texts(self, embedding_client):
        """Test that different texts produce different embeddings."""
        text1 = "The quick brown fox jumps over the lazy dog."
        text2 = "Python is a great programming language."
        
        try:
            embedding1 = embedding_client.generate_embedding(text1)
            embedding2 = embedding_client.generate_embedding(text2)
            
            # Embeddings should have the same dimension
            assert len(embedding1) == len(embedding2)
            
            # Embeddings should be different
            assert embedding1 != embedding2
            
            # Calculate a simple difference metric
            differences = sum(1 for i in range(len(embedding1)) if abs(embedding1[i] - embedding2[i]) > 1e-6)
            
            # Most values should be different
            assert differences > len(embedding1) * 0.5
            
        except Exception as e:
            pytest.fail(f"Failed different texts test: {str(e)}")

    def test_generate_embedding_with_unicode(self, embedding_client):
        """Test embedding generation with Unicode characters."""
        text = "Hello 世界! 🌍 Привет мир"
        
        try:
            embedding = embedding_client.generate_embedding(text)
            
            assert isinstance(embedding, list)
            assert len(embedding) > 0
            assert all(isinstance(x, (int, float)) for x in embedding)
            
        except Exception as e:
            pytest.fail(f"Failed Unicode test: {str(e)}")

    def test_generate_embedding_long_text(self, embedding_client):
        """Test embedding generation with long text."""
        # Create a longer text (around 500 words)
        text = " ".join(["This is a test sentence."] * 100)
        
        try:
            embedding = embedding_client.generate_embedding(text)
            
            assert isinstance(embedding, list)
            assert len(embedding) > 0
            assert all(isinstance(x, (int, float)) for x in embedding)
            
        except Exception as e:
            pytest.fail(f"Failed long text test: {str(e)}")

    def test_generate_embedding_short_text(self, embedding_client):
        """Test embedding generation with very short text."""
        text = "Hi"
        
        try:
            embedding = embedding_client.generate_embedding(text)
            
            assert isinstance(embedding, list)
            assert len(embedding) > 0
            assert all(isinstance(x, (int, float)) for x in embedding)
            
        except Exception as e:
            pytest.fail(f"Failed short text test: {str(e)}")

    def test_generate_embedding_with_numbers(self, embedding_client):
        """Test embedding generation with numbers and special characters."""
        text = "The price is $99.99 and the code is ABC-123-XYZ."
        
        try:
            embedding = embedding_client.generate_embedding(text)
            
            assert isinstance(embedding, list)
            assert len(embedding) > 0
            assert all(isinstance(x, (int, float)) for x in embedding)
            
        except Exception as e:
            pytest.fail(f"Failed numbers test: {str(e)}")


@pytest.mark.skipif(is_ollama_available(), reason="Testing error handling when Ollama is not available")
class TestEmbeddingClientNoService:
    """Tests for error handling when Ollama service is not available."""

    def test_connection_error_when_service_unavailable(self, embedding_client):
        """Test that ConnectionError is raised when Ollama is not available."""
        with pytest.raises(ConnectionError, match="Failed to connect to Ollama API"):
            embedding_client.generate_embedding("test text")
