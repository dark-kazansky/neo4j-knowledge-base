"""Unit tests for EnhancedTextChunker class."""

import pytest
from src.knowledge_base.text_chunker import EnhancedTextChunker


class TestEnhancedTextChunkerInitialization:
    """Test suite for EnhancedTextChunker initialization."""

    def test_initialization_with_default_parameters(self):
        """Test that EnhancedTextChunker can be initialized with default parameters."""
        chunker = EnhancedTextChunker()
        
        assert chunker.max_chunk_size == 1000
        assert chunker.overlap == 100

    def test_initialization_with_custom_max_chunk_size(self):
        """Test that EnhancedTextChunker accepts custom max_chunk_size."""
        chunker = EnhancedTextChunker(max_chunk_size=500)
        
        assert chunker.max_chunk_size == 500
        assert chunker.overlap == 100

    def test_initialization_with_custom_overlap(self):
        """Test that EnhancedTextChunker accepts custom overlap."""
        chunker = EnhancedTextChunker(overlap=50)
        
        assert chunker.max_chunk_size == 1000
        assert chunker.overlap == 50

    def test_initialization_with_both_custom_parameters(self):
        """Test that EnhancedTextChunker accepts both custom parameters."""
        chunker = EnhancedTextChunker(max_chunk_size=800, overlap=75)
        
        assert chunker.max_chunk_size == 800
        assert chunker.overlap == 75

    def test_initialization_with_zero_max_chunk_size_raises_error(self):
        """Test that max_chunk_size of 0 raises ValueError."""
        with pytest.raises(ValueError, match="max_chunk_size must be greater than 0"):
            EnhancedTextChunker(max_chunk_size=0)

    def test_initialization_with_negative_max_chunk_size_raises_error(self):
        """Test that negative max_chunk_size raises ValueError."""
        with pytest.raises(ValueError, match="max_chunk_size must be greater than 0"):
            EnhancedTextChunker(max_chunk_size=-100)

    def test_initialization_with_very_small_max_chunk_size(self):
        """Test that very small positive max_chunk_size is accepted."""
        chunker = EnhancedTextChunker(max_chunk_size=1)
        
        assert chunker.max_chunk_size == 1
        assert chunker.overlap == 100

    def test_initialization_with_very_large_max_chunk_size(self):
        """Test that very large max_chunk_size is accepted."""
        chunker = EnhancedTextChunker(max_chunk_size=1000000)
        
        assert chunker.max_chunk_size == 1000000
        assert chunker.overlap == 100

    def test_initialization_with_zero_overlap(self):
        """Test that overlap of 0 is accepted."""
        chunker = EnhancedTextChunker(overlap=0)
        
        assert chunker.max_chunk_size == 1000
        assert chunker.overlap == 0

    def test_initialization_with_negative_overlap(self):
        """Test that negative overlap is accepted (may be used for gaps)."""
        chunker = EnhancedTextChunker(overlap=-50)
        
        assert chunker.max_chunk_size == 1000
        assert chunker.overlap == -50
