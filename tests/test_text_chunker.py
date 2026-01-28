"""Unit tests for TextChunker class."""

import pytest
from src.knowledge_base.text_chunker import TextChunker, Chunk
from src.knowledge_base.config import ChunkerConfig


class TestTextChunker:
    """Test suite for TextChunker class."""

    def test_empty_text_returns_empty_list(self):
        """Test that empty text returns an empty list."""
        chunker = TextChunker(ChunkerConfig(chunk_size=100))
        result = chunker.chunk("")
        assert result == []

    def test_text_smaller_than_chunk_size_returns_single_chunk(self):
        """Test that text smaller than chunk size returns a single chunk."""
        chunker = TextChunker(ChunkerConfig(chunk_size=100))
        text = "This is a short text."
        result = chunker.chunk(text)
        
        assert len(result) == 1
        assert result[0].chunk_number == 1
        assert result[0].text == text

    def test_text_equal_to_chunk_size_returns_single_chunk(self):
        """Test that text exactly equal to chunk size returns a single chunk."""
        chunker = TextChunker(ChunkerConfig(chunk_size=10))
        text = "1234567890"  # Exactly 10 characters
        result = chunker.chunk(text)
        
        assert len(result) == 1
        assert result[0].chunk_number == 1
        assert result[0].text == text

    def test_text_larger_than_chunk_size_returns_multiple_chunks(self):
        """Test that text larger than chunk size is split into multiple chunks."""
        chunker = TextChunker(ChunkerConfig(chunk_size=10))
        text = "12345678901234567890"  # 20 characters
        result = chunker.chunk(text)
        
        assert len(result) == 2
        assert result[0].chunk_number == 1
        assert result[0].text == "1234567890"
        assert result[1].chunk_number == 2
        assert result[1].text == "1234567890"

    def test_chunks_are_non_overlapping(self):
        """Test that chunks do not overlap."""
        chunker = TextChunker(ChunkerConfig(chunk_size=5))
        text = "ABCDEFGHIJKLMNO"  # 15 characters
        result = chunker.chunk(text)
        
        assert len(result) == 3
        assert result[0].text == "ABCDE"
        assert result[1].text == "FGHIJ"
        assert result[2].text == "KLMNO"

    def test_sequential_chunk_numbers_starting_from_1(self):
        """Test that chunk numbers are sequential starting from 1."""
        chunker = TextChunker(ChunkerConfig(chunk_size=5))
        text = "ABCDEFGHIJKLMNOPQRST"  # 20 characters
        result = chunker.chunk(text)
        
        assert len(result) == 4
        for i, chunk in enumerate(result, start=1):
            assert chunk.chunk_number == i

    def test_last_chunk_can_be_smaller(self):
        """Test that the last chunk can be smaller than chunk_size."""
        chunker = TextChunker(ChunkerConfig(chunk_size=10))
        text = "12345678901234567"  # 17 characters
        result = chunker.chunk(text)
        
        assert len(result) == 2
        assert result[0].chunk_number == 1
        assert result[0].text == "1234567890"
        assert result[1].chunk_number == 2
        assert result[1].text == "1234567"
        assert len(result[1].text) == 7

    def test_concatenating_chunks_recreates_original_text(self):
        """Test that concatenating all chunks recreates the original text."""
        chunker = TextChunker(ChunkerConfig(chunk_size=100))
        text = "This is a longer text that will be split into multiple chunks. " * 10
        result = chunker.chunk(text)
        
        concatenated = "".join(chunk.text for chunk in result)
        assert concatenated == text

    def test_configurable_chunk_size(self):
        """Test that chunk size is configurable."""
        text = "A" * 250
        
        # Test with chunk size 50
        chunker_50 = TextChunker(ChunkerConfig(chunk_size=50))
        result_50 = chunker_50.chunk(text)
        assert len(result_50) == 5
        
        # Test with chunk size 100
        chunker_100 = TextChunker(ChunkerConfig(chunk_size=100))
        result_100 = chunker_100.chunk(text)
        assert len(result_100) == 3  # 250 / 100 = 2.5, so 3 chunks

    def test_whitespace_preserved(self):
        """Test that whitespace is preserved in chunks."""
        chunker = TextChunker(ChunkerConfig(chunk_size=10))
        text = "Hello     World"  # 15 characters with multiple spaces
        result = chunker.chunk(text)
        
        assert len(result) == 2
        assert result[0].text == "Hello     "
        assert result[1].text == "World"

    def test_newlines_preserved(self):
        """Test that newlines are preserved in chunks."""
        chunker = TextChunker(ChunkerConfig(chunk_size=10))
        text = "Line1\nLine2\nLine3"
        result = chunker.chunk(text)
        
        concatenated = "".join(chunk.text for chunk in result)
        assert concatenated == text
        assert "\n" in concatenated

    def test_unicode_characters(self):
        """Test that unicode characters are handled correctly."""
        chunker = TextChunker(ChunkerConfig(chunk_size=10))
        text = "Hello 世界! 🌍"
        result = chunker.chunk(text)
        
        concatenated = "".join(chunk.text for chunk in result)
        assert concatenated == text


# Property-based tests
from hypothesis import given, strategies as st, settings


class TestTextChunkerProperties:
    """Property-based tests for TextChunker class."""

    @given(
        text=st.text(min_size=0, max_size=10000),
        chunk_size=st.integers(min_value=1, max_value=2000)
    )
    @settings(max_examples=100, deadline=None)
    def test_chunking_round_trip(self, text, chunk_size):
        """Property 2: Chunking Round-Trip
        
        **Validates: Requirements 3.1, 3.4**
        
        For any document text, after chunking without overlap and storing chunks 
        in Neo4j, concatenating all chunk fulltext properties in chunk number 
        order should produce the original document text.
        
        This property test verifies that:
        1. Chunking is lossless - no text is lost or added
        2. Chunks are non-overlapping - concatenation produces exact original
        3. Chunk ordering is preserved - chunk numbers maintain text order
        """
        # Create chunker with the generated chunk size
        chunker = TextChunker(ChunkerConfig(chunk_size=chunk_size))
        
        # Chunk the text
        chunks = chunker.chunk(text)
        
        # Concatenate all chunk texts in chunk number order
        # Sort by chunk_number to ensure correct ordering
        sorted_chunks = sorted(chunks, key=lambda c: c.chunk_number)
        concatenated = "".join(chunk.text for chunk in sorted_chunks)
        
        # Property: Concatenated text should exactly match the original
        assert concatenated == text, \
            f"Round-trip failed: original length {len(text)}, concatenated length {len(concatenated)}"
        
        # Additional invariants to verify chunking correctness:
        
        # If text is empty, should have no chunks
        if not text:
            assert len(chunks) == 0, "Empty text should produce no chunks"
        else:
            # If text is non-empty, should have at least one chunk
            assert len(chunks) > 0, "Non-empty text should produce at least one chunk"
            
            # Verify no chunk exceeds the chunk size
            for chunk in chunks:
                assert len(chunk.text) <= chunk_size, \
                    f"Chunk {chunk.chunk_number} has length {len(chunk.text)}, exceeds chunk_size {chunk_size}"
            
            # Verify all chunks except possibly the last are exactly chunk_size
            for i, chunk in enumerate(sorted_chunks[:-1]):
                assert len(chunk.text) == chunk_size, \
                    f"Chunk {chunk.chunk_number} (not last) should be exactly {chunk_size} chars, got {len(chunk.text)}"
            
            # Verify the last chunk is at most chunk_size
            last_chunk = sorted_chunks[-1]
            assert len(last_chunk.text) <= chunk_size, \
                f"Last chunk should be at most {chunk_size} chars, got {len(last_chunk.text)}"

    @given(
        text=st.text(min_size=0, max_size=10000),
        chunk_size=st.integers(min_value=1, max_value=2000)
    )
    @settings(max_examples=100, deadline=None)
    def test_chunk_numbering_invariant(self, text, chunk_size):
        """Property 3: Chunk Numbering Invariant
        
        **Validates: Requirements 3.2, 3.5**
        
        For any document with N chunks, the chunk numbers should be exactly 
        the sequence [1, 2, 3, ..., N] with no gaps or duplicates.
        
        This property test verifies that:
        1. Chunk numbers start at 1
        2. Chunk numbers are sequential with no gaps
        3. Chunk numbers have no duplicates
        4. The number of unique chunk numbers equals the number of chunks
        """
        # Create chunker with the generated chunk size
        chunker = TextChunker(ChunkerConfig(chunk_size=chunk_size))
        
        # Chunk the text
        chunks = chunker.chunk(text)
        
        # Get the number of chunks
        N = len(chunks)
        
        # Extract all chunk numbers
        chunk_numbers = [chunk.chunk_number for chunk in chunks]
        
        # Property 1: If there are N chunks, chunk numbers should be [1, 2, 3, ..., N]
        expected_sequence = list(range(1, N + 1))
        actual_sorted = sorted(chunk_numbers)
        
        assert actual_sorted == expected_sequence, \
            f"Chunk numbers should be [1..{N}], got {actual_sorted}"
        
        # Property 2: No duplicates - all chunk numbers should be unique
        assert len(chunk_numbers) == len(set(chunk_numbers)), \
            f"Chunk numbers contain duplicates: {chunk_numbers}"
        
        # Property 3: Chunk numbers should start at 1
        if N > 0:
            assert min(chunk_numbers) == 1, \
                f"Chunk numbers should start at 1, got min={min(chunk_numbers)}"
            
            # Property 4: Chunk numbers should end at N
            assert max(chunk_numbers) == N, \
                f"Chunk numbers should end at {N}, got max={max(chunk_numbers)}"
        
        # Property 5: No gaps in the sequence
        # If we have N chunks, the set of chunk numbers should equal set(1..N)
        assert set(chunk_numbers) == set(expected_sequence), \
            f"Chunk numbers have gaps or unexpected values: {set(chunk_numbers)} != {set(expected_sequence)}"
