"""Semantic chunking using embedding-based similarity."""

import re
import tiktoken
import numpy as np
from typing import List, Tuple
from .embedding_client import EmbeddingClient


class SemanticChunker:
    """Semantic chunker that splits text based on semantic similarity.
    
    This chunker uses embeddings to measure semantic similarity between
    sentences and creates chunk boundaries when similarity drops below
    a threshold, indicating a topic change.
    """

    def __init__(
        self,
        embedding_client: EmbeddingClient,
        min_chunk_size: int = 512,
        max_chunk_size: int = 2048,
        similarity_threshold: float = 0.75
    ):
        """Initialize the semantic chunker.
        
        Args:
            embedding_client: Client for generating embeddings
            min_chunk_size: Minimum number of tokens per chunk (default: 512)
            max_chunk_size: Maximum number of tokens per chunk (default: 2048)
            similarity_threshold: Minimum cosine similarity to keep sentences together (default: 0.75)
        """
        self.embedding_client = embedding_client
        self.min_chunk_size = min_chunk_size
        self.max_chunk_size = max_chunk_size
        self.similarity_threshold = similarity_threshold
        
        # Initialize tiktoken encoder
        try:
            self.tokenizer = tiktoken.get_encoding("cl100k_base")
        except Exception:
            self.tokenizer = tiktoken.get_encoding("gpt2")
    
    def count_tokens(self, text: str) -> int:
        """Count the number of tokens in text."""
        if not text:
            return 0
        return len(self.tokenizer.encode(text))
    
    def split_into_sentences(self, text: str) -> List[str]:
        """Split text into sentences.
        
        Args:
            text: Text to split
            
        Returns:
            List of sentences
        """
        if not text:
            return []
        
        # Split on sentence boundaries: [.!?]+ followed by whitespace
        sentences = re.split(r'(?<=[.!?])\s+', text)
        
        # Filter out empty sentences
        return [s.strip() for s in sentences if s.strip()]
    
    def cosine_similarity(self, vec1: List[float], vec2: List[float]) -> float:
        """Calculate cosine similarity between two vectors.
        
        Args:
            vec1: First vector
            vec2: Second vector
            
        Returns:
            Cosine similarity score (0-1)
        """
        v1 = np.array(vec1)
        v2 = np.array(vec2)
        
        # Calculate cosine similarity
        dot_product = np.dot(v1, v2)
        norm_v1 = np.linalg.norm(v1)
        norm_v2 = np.linalg.norm(v2)
        
        if norm_v1 == 0 or norm_v2 == 0:
            return 0.0
        
        return dot_product / (norm_v1 * norm_v2)
    
    def find_semantic_boundaries(self, sentences: List[str]) -> List[int]:
        """Find semantic boundaries between sentences using embeddings.
        
        Args:
            sentences: List of sentences
            
        Returns:
            List of indices where semantic boundaries occur
        """
        if len(sentences) <= 1:
            return []
        
        # Generate embeddings for all sentences
        embeddings = []
        for sentence in sentences:
            try:
                embedding = self.embedding_client.generate_embedding(sentence)
                embeddings.append(embedding)
            except Exception:
                # If embedding fails, use None as placeholder
                embeddings.append(None)
        
        # Find boundaries where similarity drops
        boundaries = []
        for i in range(len(embeddings) - 1):
            if embeddings[i] is None or embeddings[i + 1] is None:
                # If embedding failed, treat as boundary
                boundaries.append(i + 1)
                continue
            
            similarity = self.cosine_similarity(embeddings[i], embeddings[i + 1])
            
            # If similarity drops below threshold, mark as boundary
            if similarity < self.similarity_threshold:
                boundaries.append(i + 1)
        
        return boundaries
    
    def create_chunks_from_boundaries(
        self,
        sentences: List[str],
        boundaries: List[int]
    ) -> List[str]:
        """Create chunks from sentences using semantic boundaries.
        
        Args:
            sentences: List of sentences
            boundaries: List of boundary indices
            
        Returns:
            List of chunks
        """
        if not sentences:
            return []
        
        chunks = []
        current_chunk = []
        current_tokens = 0
        
        for i, sentence in enumerate(sentences):
            sentence_tokens = self.count_tokens(sentence)
            
            # Check if this is a semantic boundary
            is_boundary = i in boundaries
            
            # Check if adding this sentence would exceed max size
            would_exceed = (current_tokens + sentence_tokens) > self.max_chunk_size
            
            # Decide whether to start a new chunk
            if current_chunk and (is_boundary or would_exceed):
                # Save current chunk if it meets minimum size
                chunk_text = " ".join(current_chunk)
                if self.count_tokens(chunk_text) >= self.min_chunk_size or not chunks:
                    chunks.append(chunk_text)
                else:
                    # Chunk too small, merge with previous if possible
                    if chunks:
                        prev_chunk = chunks[-1]
                        merged = prev_chunk + " " + chunk_text
                        if self.count_tokens(merged) <= self.max_chunk_size:
                            chunks[-1] = merged
                        else:
                            chunks.append(chunk_text)
                    else:
                        chunks.append(chunk_text)
                
                # Start new chunk
                current_chunk = [sentence]
                current_tokens = sentence_tokens
            else:
                # Add to current chunk
                current_chunk.append(sentence)
                current_tokens += sentence_tokens
        
        # Don't forget the last chunk
        if current_chunk:
            chunk_text = " ".join(current_chunk)
            if self.count_tokens(chunk_text) >= self.min_chunk_size or not chunks:
                chunks.append(chunk_text)
            else:
                # Merge with previous chunk if possible
                if chunks:
                    prev_chunk = chunks[-1]
                    merged = prev_chunk + " " + chunk_text
                    if self.count_tokens(merged) <= self.max_chunk_size:
                        chunks[-1] = merged
                    else:
                        chunks.append(chunk_text)
                else:
                    chunks.append(chunk_text)
        
        return chunks
    
    def chunk_text(self, text: str) -> List[str]:
        """Split text into semantically coherent chunks.
        
        This method:
        1. Splits text into sentences
        2. Generates embeddings for each sentence
        3. Calculates semantic similarity between consecutive sentences
        4. Creates chunk boundaries where similarity drops
        5. Ensures chunks meet size constraints
        
        Args:
            text: Document text to chunk
            
        Returns:
            List of semantically coherent text chunks
        """
        if not text or not text.strip():
            return []
        
        # Split into sentences
        sentences = self.split_into_sentences(text)
        
        if not sentences:
            return []
        
        # If only one sentence, return as single chunk
        if len(sentences) == 1:
            return [sentences[0]]
        
        # Find semantic boundaries
        boundaries = self.find_semantic_boundaries(sentences)
        
        # Create chunks from boundaries
        chunks = self.create_chunks_from_boundaries(sentences, boundaries)
        
        return chunks
