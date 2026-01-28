"""Configuration module for Neo4j and Ollama connection settings."""

import os
from dataclasses import dataclass
from typing import Optional
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()


@dataclass
class Neo4jConfig:
    """Configuration for Neo4j database connection."""

    uri: str
    database: str
    username: str
    password: str

    @classmethod
    def from_env(cls) -> "Neo4jConfig":
        """Create Neo4jConfig from environment variables."""
        return cls(
            uri=os.getenv("NEO4J_URI", "bolt://localhost:7687"),
            database=os.getenv("NEO4J_DATABASE", "neo4j"),
            username=os.getenv("NEO4J_USERNAME", "neo4j"),
            password=os.getenv("NEO4J_PASSWORD", "neo4j1505"),
        )


@dataclass
class EmbeddingConfig:
    """Configuration for Ollama embedding service."""

    base_url: str
    model: str

    @classmethod
    def from_env(cls) -> "EmbeddingConfig":
        """Create EmbeddingConfig from environment variables."""
        return cls(
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
            model=os.getenv("OLLAMA_MODEL", "qwen3-embedding"),
        )


@dataclass
class ChunkerConfig:
    """Configuration for text chunking."""

    chunk_size: int

    @classmethod
    def from_env(cls) -> "ChunkerConfig":
        """Create ChunkerConfig from environment variables."""
        return cls(
            chunk_size=int(os.getenv("CHUNK_SIZE", "1000")),
        )


@dataclass
class SearchConfig:
    """Configuration for search functionality."""

    bm25_weight: float
    vector_weight: float
    limit: int

    @classmethod
    def from_env(cls) -> "SearchConfig":
        """Create SearchConfig from environment variables."""
        return cls(
            bm25_weight=float(os.getenv("BM25_WEIGHT", "0.5")),
            vector_weight=float(os.getenv("VECTOR_WEIGHT", "0.5")),
            limit=int(os.getenv("SEARCH_LIMIT", "10")),
        )


@dataclass
class AppConfig:
    """Main application configuration."""

    neo4j: Neo4jConfig
    embedding: EmbeddingConfig
    chunker: ChunkerConfig
    search: SearchConfig
    max_file_size: int
    flask_host: str
    flask_port: int
    flask_debug: bool

    @classmethod
    def from_env(cls) -> "AppConfig":
        """Create AppConfig from environment variables."""
        return cls(
            neo4j=Neo4jConfig.from_env(),
            embedding=EmbeddingConfig.from_env(),
            chunker=ChunkerConfig.from_env(),
            search=SearchConfig.from_env(),
            max_file_size=int(os.getenv("MAX_FILE_SIZE", "10485760")),
            flask_host=os.getenv("FLASK_HOST", "0.0.0.0"),
            flask_port=int(os.getenv("FLASK_PORT", "5000")),
            flask_debug=os.getenv("FLASK_DEBUG", "True").lower() == "true",
        )
