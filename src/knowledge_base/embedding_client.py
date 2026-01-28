"""Ollama embedding client."""

import requests
from typing import List
from dataclasses import dataclass
import logging

from .config import EmbeddingConfig

logger = logging.getLogger(__name__)


@dataclass
class OllamaEmbeddingRequest:
    """Request format for Ollama embedding API."""

    model: str
    prompt: str


@dataclass
class OllamaEmbeddingResponse:
    """Response format from Ollama embedding API."""

    embedding: List[float]


class EmbeddingClient:
    """Client for generating embeddings using Ollama API."""

    def __init__(self, config: EmbeddingConfig, timeout: int = None):
        """
        Initialize the EmbeddingClient.

        Args:
            config: Configuration for the embedding service
            timeout: Request timeout in seconds (default: None for no timeout)
        """
        self.config = config
        self.timeout = timeout
        self.endpoint = f"{config.base_url}/api/embeddings"
        logger.info(f"Initialized EmbeddingClient with endpoint: {self.endpoint}, timeout: {timeout or 'None (no timeout)'}")

    def generate_embedding(self, text: str) -> List[float]:
        """
        Generate an embedding vector for the given text.

        Args:
            text: The text to generate an embedding for

        Returns:
            A list of floats representing the embedding vector

        Raises:
            ValueError: If the text is empty or None
            ConnectionError: If the Ollama service is unavailable
            TimeoutError: If the request times out
            RuntimeError: If the API returns an invalid response
        """
        if not text or not text.strip():
            raise ValueError("Text cannot be empty or None")

        request_data = {
            "model": self.config.model,
            "prompt": text
        }

        try:
            logger.debug(f"Generating embedding for text of length {len(text)}")
            response = requests.post(
                self.endpoint,
                json=request_data,
                timeout=self.timeout
            )

            # Check for HTTP errors
            if response.status_code != 200:
                error_msg = f"Ollama API returned status {response.status_code}: {response.text}"
                logger.error(error_msg)
                raise RuntimeError(error_msg)

            # Parse response
            response_json = response.json()

            # Validate response structure
            if "embedding" not in response_json:
                error_msg = f"Invalid response from Ollama API: missing 'embedding' field. Response: {response_json}"
                logger.error(error_msg)
                raise RuntimeError(error_msg)

            embedding = response_json["embedding"]

            # Validate embedding is a list of numbers
            if not isinstance(embedding, list) or len(embedding) == 0:
                error_msg = f"Invalid embedding format: expected non-empty list, got {type(embedding)}"
                logger.error(error_msg)
                raise RuntimeError(error_msg)

            # Validate all elements are numbers
            if not all(isinstance(x, (int, float)) for x in embedding):
                error_msg = "Invalid embedding format: all elements must be numbers"
                logger.error(error_msg)
                raise RuntimeError(error_msg)

            logger.debug(f"Successfully generated embedding with dimension {len(embedding)}")
            return embedding

        except requests.exceptions.Timeout as e:
            timeout_msg = f" after {self.timeout} seconds" if self.timeout else ""
            error_msg = f"Request to Ollama API timed out{timeout_msg}"
            logger.error(error_msg)
            raise TimeoutError(error_msg) from e

        except requests.exceptions.ConnectionError as e:
            error_msg = f"Failed to connect to Ollama API at {self.endpoint}. Is Ollama running?"
            logger.error(error_msg)
            raise ConnectionError(error_msg) from e

        except requests.exceptions.RequestException as e:
            error_msg = f"Request to Ollama API failed: {str(e)}"
            logger.error(error_msg)
            raise RuntimeError(error_msg) from e

        except ValueError as e:
            # JSON parsing error
            error_msg = f"Failed to parse response from Ollama API: {str(e)}"
            logger.error(error_msg)
            raise RuntimeError(error_msg) from e
