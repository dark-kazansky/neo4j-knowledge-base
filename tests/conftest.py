"""Pytest configuration and shared fixtures."""

import pytest
from src.knowledge_base.config import AppConfig, Neo4jConfig, EmbeddingConfig, ChunkerConfig, SearchConfig


@pytest.fixture
def neo4j_config():
    """Provide Neo4j configuration for tests."""
    return Neo4jConfig(
        uri="bolt://localhost:7687",
        database="neo4j",
        username="neo4j",
        password="neo4j1505",
    )


@pytest.fixture
def embedding_config():
    """Provide Embedding configuration for tests."""
    return EmbeddingConfig(
        base_url="http://localhost:11434",
        model="qwen3-embedding",
    )


@pytest.fixture
def chunker_config():
    """Provide Chunker configuration for tests."""
    return ChunkerConfig(chunk_size=1000)


@pytest.fixture
def search_config():
    """Provide Search configuration for tests."""
    return SearchConfig(
        bm25_weight=0.5,
        vector_weight=0.5,
        limit=10,
    )


@pytest.fixture
def app_config(neo4j_config, embedding_config, chunker_config, search_config):
    """Provide full application configuration for tests."""
    return AppConfig(
        neo4j=neo4j_config,
        embedding=embedding_config,
        chunker=chunker_config,
        search=search_config,
        max_file_size=10485760,
        flask_host="0.0.0.0",
        flask_port=5000,
        flask_debug=True,
    )
