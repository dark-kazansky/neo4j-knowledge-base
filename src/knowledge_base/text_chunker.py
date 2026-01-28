"""Text chunking functionality."""

import re
import tiktoken
from dataclasses import dataclass
from typing import List
from .config import ChunkerConfig


@dataclass
class Chunk:
    """Represents a chunk of text with its position."""
    chunk_number: int
    text: str


class EnhancedTextChunker:
    """Enhanced text chunker that preserves document structure.
    
    This chunker splits text while preserving paragraph and sentence boundaries,
    using token-based counting for better semantic chunking. Ensures minimum
    chunk size of 512 tokens while respecting maximum limits.
    """

    def __init__(self, min_chunk_size: int = 512, max_chunk_size: int = 2048, overlap: int = 50):
        """Initialize the enhanced text chunker.
        
        Args:
            min_chunk_size: Minimum number of tokens per chunk (default: 512)
            max_chunk_size: Maximum number of tokens per chunk (default: 2048)
            overlap: Number of overlapping tokens between chunks (default: 50)
            
        Raises:
            ValueError: If max_chunk_size is less than or equal to 0 or min_chunk_size
        """
        if max_chunk_size <= 0:
            raise ValueError("max_chunk_size must be greater than 0")
        if min_chunk_size <= 0:
            raise ValueError("min_chunk_size must be greater than 0")
        if min_chunk_size > max_chunk_size:
            raise ValueError("min_chunk_size must be less than or equal to max_chunk_size")
        
        self.min_chunk_size = min_chunk_size
        self.max_chunk_size = max_chunk_size
        self.overlap = overlap
        
        # Initialize tiktoken encoder (using cl100k_base which is used by GPT-4 and similar models)
        try:
            self.tokenizer = tiktoken.get_encoding("cl100k_base")
        except Exception:
            # Fallback to a simpler encoding if cl100k_base is not available
            self.tokenizer = tiktoken.get_encoding("gpt2")
    
    def count_tokens(self, text: str) -> int:
        """Count the number of tokens in text.
        
        Args:
            text: Text to count tokens for
            
        Returns:
            Number of tokens
        """
        if not text:
            return 0
        return len(self.tokenizer.encode(text))
    
    def decode_tokens(self, tokens: List[int]) -> str:
        """Decode tokens back to text.
        
        Args:
            tokens: List of token IDs
            
        Returns:
            Decoded text string
        """
        return self.tokenizer.decode(tokens)

    def split_by_paragraphs(self, text: str) -> List[str]:
        """Split text into paragraphs using double newlines.
        
        Args:
            text: Text to split
            
        Returns:
            List of paragraphs
        """
        if not text:
            return []
        
        # Split on double newline pattern
        paragraphs = re.split(r'\n\n+', text)
        
        # Filter out empty paragraphs
        return [p for p in paragraphs if p.strip()]

    def split_by_sentences(self, paragraph: str) -> List[str]:
        """Split paragraph into sentences.
        
        Uses regex pattern to identify sentence boundaries: punctuation marks
        (. ! ?) followed by whitespace.
        
        Args:
            paragraph: Text to split
            
        Returns:
            List of sentences
        """
        if not paragraph:
            return []
        
        # Split on sentence boundaries: [.!?]+ followed by whitespace
        # Use lookahead to keep the punctuation with the sentence
        sentences = re.split(r'(?<=[.!?])\s+', paragraph)
        
        # Filter out empty sentences
        return [s for s in sentences if s.strip()]

    def combine_sentences_into_chunks(self, sentences: List[str]) -> List[str]:
        """Combine sentences into chunks respecting token size limits.
        
        Greedily combines sentences until adding the next sentence would
        exceed max_chunk_size (in tokens). Ensures chunks meet min_chunk_size
        when possible.
        
        Args:
            sentences: List of sentences
            
        Returns:
            List of chunks
        """
        if not sentences:
            return []
        
        chunks = []
        current_chunk = ""
        current_token_count = 0
        
        for sentence in sentences:
            sentence_tokens = self.count_tokens(sentence)
            
            # If this is the first sentence in the chunk
            if not current_chunk:
                current_chunk = sentence
                current_token_count = sentence_tokens
            else:
                # Calculate tokens if we add this sentence (with a space)
                combined_text = current_chunk + " " + sentence
                combined_tokens = self.count_tokens(combined_text)
                
                # If adding this sentence would exceed the limit
                if combined_tokens > self.max_chunk_size:
                    # Save the current chunk and start a new one
                    chunks.append(current_chunk)
                    current_chunk = sentence
                    current_token_count = sentence_tokens
                else:
                    # Add the sentence to the current chunk with a space
                    current_chunk = combined_text
                    current_token_count = combined_tokens
        
        # Don't forget the last chunk
        if current_chunk:
            chunks.append(current_chunk)
        
        return chunks

    def split_at_word_boundaries(self, text: str) -> List[str]:
        """Split oversized text at word boundaries using token-based counting.
        
        Creates chunks as close to max_chunk_size (in tokens) as possible without
        exceeding it.
        
        Args:
            text: Text exceeding max_chunk_size
            
        Returns:
            List of chunks
        """
        if not text:
            return []
        
        # If text fits within limit, return as-is
        text_tokens = self.count_tokens(text)
        if text_tokens <= self.max_chunk_size:
            return [text]
        
        chunks = []
        words = text.split()
        current_chunk = ""
        current_token_count = 0
        
        for word in words:
            word_tokens = self.count_tokens(word)
            
            # If this is the first word in the chunk
            if not current_chunk:
                # If a single word exceeds max_chunk_size, we need to split it by tokens
                if word_tokens > self.max_chunk_size:
                    # Encode the word and split into token chunks
                    word_token_ids = self.tokenizer.encode(word)
                    for i in range(0, len(word_token_ids), self.max_chunk_size):
                        chunk_tokens = word_token_ids[i:i + self.max_chunk_size]
                        chunks.append(self.decode_tokens(chunk_tokens))
                else:
                    current_chunk = word
                    current_token_count = word_tokens
            else:
                # Calculate tokens if we add this word (with a space)
                combined_text = current_chunk + " " + word
                combined_tokens = self.count_tokens(combined_text)
                
                # If adding this word would exceed the limit
                if combined_tokens > self.max_chunk_size:
                    # Save the current chunk and start a new one
                    chunks.append(current_chunk)
                    
                    # Check if the word itself exceeds max_chunk_size
                    if word_tokens > self.max_chunk_size:
                        # Split the word into token chunks
                        word_token_ids = self.tokenizer.encode(word)
                        for i in range(0, len(word_token_ids), self.max_chunk_size):
                            chunk_tokens = word_token_ids[i:i + self.max_chunk_size]
                            chunks.append(self.decode_tokens(chunk_tokens))
                        current_chunk = ""
                        current_token_count = 0
                    else:
                        current_chunk = word
                        current_token_count = word_tokens
                else:
                    # Add the word to the current chunk with a space
                    current_chunk = combined_text
                    current_token_count = combined_tokens
        
        # Don't forget the last chunk
        if current_chunk:
            chunks.append(current_chunk)
        
        return chunks

    def chunk_text(self, text: str) -> List[str]:
        """Split text into chunks preserving structure using token-based counting.
        
        This method implements a hierarchical chunking strategy:
        1. Split by paragraphs first (double newlines)
        2. For small paragraphs (≤ max tokens), create single chunk
        3. For large paragraphs, apply sentence-based splitting
        4. For oversized sentences, apply word-boundary splitting
        5. Ensures chunks meet minimum token size (512) when possible
        
        Args:
            text: Document text to chunk
            
        Returns:
            List of text chunks (each meeting min_chunk_size when possible)
        """
        if not text or not text.strip():
            return []
        
        # Split into paragraphs
        paragraphs = self.split_by_paragraphs(text)
        
        if not paragraphs:
            return []
        
        chunks = []
        
        for paragraph in paragraphs:
            paragraph_tokens = self.count_tokens(paragraph)
            
            # If paragraph fits within max_chunk_size, use it as-is
            if paragraph_tokens <= self.max_chunk_size:
                chunks.append(paragraph)
            else:
                # Paragraph is too large, split by sentences
                sentences = self.split_by_sentences(paragraph)
                
                if not sentences:
                    # No sentence boundaries found, split at word boundaries
                    chunks.extend(self.split_at_word_boundaries(paragraph))
                else:
                    # Check if any sentence is oversized
                    processed_sentences = []
                    for sentence in sentences:
                        sentence_tokens = self.count_tokens(sentence)
                        if sentence_tokens > self.max_chunk_size:
                            # Sentence is too large, split at word boundaries
                            processed_sentences.extend(self.split_at_word_boundaries(sentence))
                        else:
                            processed_sentences.append(sentence)
                    
                    # Combine sentences into chunks
                    chunks.extend(self.combine_sentences_into_chunks(processed_sentences))
        
        # Filter out any empty chunks and ensure minimum size when possible
        final_chunks = []
        accumulator = ""
        accumulator_tokens = 0
        
        for chunk in chunks:
            if not chunk.strip():
                continue
            
            chunk_tokens = self.count_tokens(chunk)
            
            # If chunk already meets minimum, add it
            if chunk_tokens >= self.min_chunk_size:
                # First, flush any accumulated content
                if accumulator:
                    final_chunks.append(accumulator)
                    accumulator = ""
                    accumulator_tokens = 0
                final_chunks.append(chunk)
            else:
                # Try to accumulate to meet minimum
                if not accumulator:
                    accumulator = chunk
                    accumulator_tokens = chunk_tokens
                else:
                    combined = accumulator + "\n\n" + chunk
                    combined_tokens = self.count_tokens(combined)
                    
                    if combined_tokens <= self.max_chunk_size:
                        accumulator = combined
                        accumulator_tokens = combined_tokens
                    else:
                        # Can't combine, flush accumulator and start new
                        final_chunks.append(accumulator)
                        accumulator = chunk
                        accumulator_tokens = chunk_tokens
        
        # Don't forget any remaining accumulated content
        if accumulator:
            final_chunks.append(accumulator)
        
        return final_chunks


class TextChunker:
    """Splits document text into non-overlapping chunks."""

    def __init__(self, config: ChunkerConfig):
        """Initialize TextChunker with configuration.
        
        Args:
            config: ChunkerConfig with chunk_size setting
        """
        self.config = config

    def chunk(self, text: str) -> List[Chunk]:
        """Split text into non-overlapping chunks of configurable size.
        
        Args:
            text: The text to split into chunks
            
        Returns:
            List of Chunk objects with sequential chunk numbers starting from 1
            
        Edge cases:
            - Empty text: returns empty list
            - Text smaller than chunk size: returns single chunk with chunk_number=1
        """
        # Handle empty text
        if not text:
            return []
        
        # Handle text smaller than chunk size
        if len(text) <= self.config.chunk_size:
            return [Chunk(chunk_number=1, text=text)]
        
        # Split text into chunks
        chunks = []
        chunk_number = 1
        start = 0
        
        while start < len(text):
            end = start + self.config.chunk_size
            chunk_text = text[start:end]
            chunks.append(Chunk(chunk_number=chunk_number, text=chunk_text))
            chunk_number += 1
            start = end
        
        return chunks
