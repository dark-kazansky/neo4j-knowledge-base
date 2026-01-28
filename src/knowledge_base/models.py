"""Data models for the Knowledge Base system."""

from dataclasses import dataclass
from datetime import datetime
from typing import List, Optional


@dataclass
class Document:
    """Represents a document stored in Neo4j."""

    id: str
    name: str
    fulltext: str
    created_at: datetime
    content_hash: Optional[str] = None


@dataclass
class Chunk:
    """Represents a chunk of text with its embedding."""

    id: str
    chunk_number: int
    fulltext: str
    vector: List[float]
    created_at: datetime


@dataclass
class ChunkWithDocument(Chunk):
    """Chunk with associated document information."""

    document_id: str
    document_name: str


@dataclass
class SearchResult:
    """Search result containing chunk and relevance information."""

    chunk_id: str
    document_name: str
    chunk_number: int
    text: str
    score: float
    bm25_score: Optional[float] = None
    vector_score: Optional[float] = None
    document_id: Optional[str] = None


@dataclass
class ProcessingResult:
    """Result of document processing operation."""

    document_id: str
    document_name: str
    chunk_count: int
    success: bool
    error: Optional[str] = None


@dataclass
class ErrorResponse:
    """Error response format."""

    success: bool = False
    error: dict = None  # Contains: code, message, details (optional)
