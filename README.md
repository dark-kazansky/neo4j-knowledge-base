# Knowledge Base System with Neo4j and Ollama

A web-based knowledge base system that enables document upload, processing, and hybrid search combining BM25 text search with vector similarity search using Neo4j and Ollama embeddings.

## Features

### Core Features
- **Document Upload**: Upload text files through a web interface with automatic duplicate detection
- **Batch Upload**: Upload multiple files at once with per-file progress tracking
- **Duplicate Handling**: Smart detection of duplicate files with flexible handling options (skip, replace, keep both)
- **Structure-Preserving Chunking**: Automatically split documents while preserving paragraphs and sentences
- **Vector Embeddings**: Generate semantic embeddings using Ollama's qwen3-embedding model
- **Hybrid Search**: Combine BM25 text search with vector similarity search for optimal results
- **Enhanced Search Results**: Grouped by document with expandable chunks and relevance filtering
- **Graph Storage**: Store documents and relationships in Neo4j graph database

### Enhanced Features
- **Content Hash Deduplication**: SHA-256 based duplicate detection by content
- **Filename Conflict Resolution**: Detect and handle filename duplicates
- **Score Threshold Filtering**: Only show results above 50% relevance
- **Document-Level Grouping**: See which documents are most relevant before diving into chunks
- **Expandable Results**: Click to expand documents and view individual chunks
- **Paragraph-Based Chunking**: Maintains document structure for better readability
- **Sentence-Aware Splitting**: Preserves sentence boundaries when chunking large paragraphs

## Technology Stack

- **Language**: Python 3.8+
- **Database**: Neo4j (graph database)
- **Embeddings**: Ollama (qwen3-embedding model)
- **Web Framework**: Flask
- **Testing**: pytest, Hypothesis (property-based testing)

## Prerequisites

Before running the application, ensure you have the following installed and running:

1. **Python 3.8+**
2. **Neo4j Database**
   - Running on `bolt://localhost:7687`
   - Database name: `neo4j`
   - Username: `neo4j`
   - Password: `neo4j1505`

3. **Ollama**
   - Running on `http://localhost:11434`
   - Model: `qwen3-embedding` (install with: `ollama pull qwen3-embedding`)

## Installation

### Using Poetry (Recommended)

```bash
# Install Poetry if you haven't already
curl -sSL https://install.python-poetry.org | python3 -

# Install dependencies
poetry install

# Activate virtual environment
poetry shell
```

### Using pip

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Configuration

The application uses environment variables for configuration. Copy `.env.example` to `.env` and adjust as needed:

```bash
cp .env.example .env
```

Key configuration options:
- `NEO4J_URI`: Neo4j connection URI
- `NEO4J_DATABASE`: Database name
- `NEO4J_USERNAME`: Database username
- `NEO4J_PASSWORD`: Database password
- `OLLAMA_BASE_URL`: Ollama API endpoint
- `OLLAMA_MODEL`: Embedding model name
- `CHUNK_SIZE`: Text chunk size in characters
- `BM25_WEIGHT`: Weight for BM25 search (0.0-1.0)
- `VECTOR_WEIGHT`: Weight for vector search (0.0-1.0)
- `SEARCH_LIMIT`: Maximum number of search results

## Running the Application

```bash
# Using Poetry
poetry run python -m src.knowledge_base.app

# Using pip
python -m src.knowledge_base.app
```

The application will be available at `http://localhost:5000`

## Running Tests

```bash
# Run all tests
poetry run pytest

# Run with coverage
poetry run pytest --cov=src/knowledge_base --cov-report=html

# Run specific test file
poetry run pytest tests/test_config.py

# Run property-based tests
poetry run pytest -k property
```

## Project Structure

```
.
├── src/
│   └── knowledge_base/
│       ├── __init__.py
│       ├── config.py              # Configuration management
│       ├── models.py              # Data models
│       ├── neo4j_client.py        # Neo4j database client
│       ├── embedding_client.py    # Ollama embedding client
│       ├── text_chunker.py        # Text chunking logic
│       ├── document_processor.py  # Document processing pipeline
│       ├── search_engine.py       # Search functionality
│       ├── hybrid_ranker.py       # Result ranking
│       ├── app.py                 # Flask web application
│       └── static/                # Static web files
├── tests/
│   ├── __init__.py
│   ├── conftest.py               # Pytest fixtures
│   └── test_*.py                 # Test files
├── .env                          # Environment configuration
├── .env.example                  # Example configuration
├── pyproject.toml                # Poetry configuration
├── requirements.txt              # Pip requirements
└── README.md                     # This file
```

## Development

### Code Style

The project uses Black for code formatting and Flake8 for linting:

```bash
# Format code
poetry run black src/ tests/

# Check linting
poetry run flake8 src/ tests/
```

### Adding Dependencies

```bash
# Using Poetry
poetry add package-name

# For development dependencies
poetry add --group dev package-name
```

## API Endpoints

### Document Management
- `POST /api/upload` - Upload a single text file with duplicate detection
- `POST /api/upload/batch` - Upload multiple files at once
- `POST /api/search` - Search the knowledge base with enhanced grouped results
- `GET /api/health` - Health check endpoint

For detailed API documentation, see [docs/API.md](docs/API.md).

## License

MIT License

## Contributing

Contributions are welcome! Please ensure all tests pass before submitting a pull request.
