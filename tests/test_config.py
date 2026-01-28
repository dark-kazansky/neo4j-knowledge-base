"""Unit tests for configuration module."""

import os
import pytest
from src.knowledge_base.config import (
    Neo4jConfig,
    EmbeddingConfig,
    ChunkerConfig,
    SearchConfig,
    AppConfig,
)


def test_neo4j_config_from_env(monkeypatch):
    """Test Neo4jConfig creation from environment variables."""
    monkeypatch.setenv("NEO4J_URI", "bolt://test:7687")
    monkeypatch.setenv("NEO4J_DATABASE", "testdb")
    monkeypatch.setenv("NEO4J_USERNAME", "testuser")
    monkeypatch.setenv("NEO4J_PASSWORD", "testpass")

    config = Neo4jConfig.from_env()

    assert config.uri == "bolt://test:7687"
    assert config.database == "testdb"
    assert config.username == "testuser"
    assert config.password == "testpass"


def test_neo4j_config_defaults(monkeypatch):
    """Test Neo4jConfig uses default values when env vars not set."""
    # Clear relevant env vars
    for key in ["NEO4J_URI", "NEO4J_DATABASE", "NEO4J_USERNAME", "NEO4J_PASSWORD"]:
        monkeypatch.delenv(key, raising=False)

    config = Neo4jConfig.from_env()

    assert config.uri == "bolt://localhost:7687"
    assert config.database == "neo4j"
    assert config.username == "neo4j"
    assert config.password == "neo4j1505"


def test_embedding_config_from_env(monkeypatch):
    """Test EmbeddingConfig creation from environment variables."""
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://test:11434")
    monkeypatch.setenv("OLLAMA_MODEL", "test-model")

    config = EmbeddingConfig.from_env()

    assert config.base_url == "http://test:11434"
    assert config.model == "test-model"


def test_embedding_config_defaults(monkeypatch):
    """Test EmbeddingConfig uses default values when env vars not set."""
    for key in ["OLLAMA_BASE_URL", "OLLAMA_MODEL"]:
        monkeypatch.delenv(key, raising=False)

    config = EmbeddingConfig.from_env()

    assert config.base_url == "http://localhost:11434"
    assert config.model == "qwen3-embedding"


def test_chunker_config_from_env(monkeypatch):
    """Test ChunkerConfig creation from environment variables."""
    monkeypatch.setenv("CHUNK_SIZE", "500")

    config = ChunkerConfig.from_env()

    assert config.chunk_size == 500


def test_chunker_config_defaults(monkeypatch):
    """Test ChunkerConfig uses default values when env vars not set."""
    monkeypatch.delenv("CHUNK_SIZE", raising=False)

    config = ChunkerConfig.from_env()

    assert config.chunk_size == 1000


def test_search_config_from_env(monkeypatch):
    """Test SearchConfig creation from environment variables."""
    monkeypatch.setenv("BM25_WEIGHT", "0.7")
    monkeypatch.setenv("VECTOR_WEIGHT", "0.3")
    monkeypatch.setenv("SEARCH_LIMIT", "20")

    config = SearchConfig.from_env()

    assert config.bm25_weight == 0.7
    assert config.vector_weight == 0.3
    assert config.limit == 20


def test_search_config_defaults(monkeypatch):
    """Test SearchConfig uses default values when env vars not set."""
    for key in ["BM25_WEIGHT", "VECTOR_WEIGHT", "SEARCH_LIMIT"]:
        monkeypatch.delenv(key, raising=False)

    config = SearchConfig.from_env()

    assert config.bm25_weight == 0.5
    assert config.vector_weight == 0.5
    assert config.limit == 10


def test_app_config_from_env():
    """Test AppConfig aggregates all sub-configs correctly."""
    config = AppConfig.from_env()

    assert isinstance(config.neo4j, Neo4jConfig)
    assert isinstance(config.embedding, EmbeddingConfig)
    assert isinstance(config.chunker, ChunkerConfig)
    assert isinstance(config.search, SearchConfig)
    assert config.max_file_size > 0
    assert config.flask_host is not None
    assert config.flask_port > 0
    assert isinstance(config.flask_debug, bool)
