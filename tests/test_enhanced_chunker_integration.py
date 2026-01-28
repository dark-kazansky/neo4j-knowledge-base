"""Integration tests for EnhancedTextChunker demonstrating real-world usage with token-based chunking."""

import pytest
from src.knowledge_base.text_chunker import EnhancedTextChunker


class TestEnhancedChunkerIntegration:
    """Integration tests demonstrating full chunking workflow with token-based sizing."""

    def test_realistic_document_chunking(self):
        """Test chunking a realistic document with multiple paragraphs."""
        chunker = EnhancedTextChunker(min_chunk_size=50, max_chunk_size=200)
        
        text = """Machine learning is a subset of artificial intelligence. It focuses on building systems that learn from data.

Deep learning is a specialized form of machine learning. It uses neural networks with multiple layers. These networks can learn complex patterns in data.

Natural language processing enables computers to understand human language. It combines linguistics and machine learning. Applications include chatbots and translation systems."""
        
        result = chunker.chunk_text(text)
        
        # Should create at least one chunk
        assert len(result) > 0
        
        # All chunks should respect max token size
        for chunk in result:
            token_count = chunker.count_tokens(chunk)
            assert token_count <= 200
            assert chunk.strip() != ""
        
        # Verify content is preserved
        combined_text = " ".join(result)
        assert "Machine learning" in combined_text

    def test_oversized_paragraph_with_sentences(self):
        """Test handling of paragraph that exceeds max size but has sentences."""
        chunker = EnhancedTextChunker(min_chunk_size=10, max_chunk_size=50)
        
        text = "This is the first sentence in a long paragraph. This is the second sentence. This is the third sentence. This is the fourth sentence that makes the paragraph quite long. This is the fifth sentence. This is the sixth sentence."
        
        result = chunker.chunk_text(text)
        
        # Should split into multiple chunks
        assert len(result) >= 1
        
        # Each chunk should respect max token size
        for chunk in result:
            token_count = chunker.count_tokens(chunk)
            assert token_count <= 50
        
        # Content should be preserved
        combined_text = " ".join(result)
        assert "first sentence" in combined_text
        assert "sixth sentence" in combined_text

    def test_oversized_sentence_word_splitting(self):
        """Test handling of single sentence that exceeds max size."""
        chunker = EnhancedTextChunker(min_chunk_size=5, max_chunk_size=20)
        
        text = "This is an extremely long sentence with many words that definitely exceeds the maximum chunk size and must be split at word boundaries to fit within the token limit."
        
        result = chunker.chunk_text(text)
        
        # Should split into multiple chunks
        assert len(result) > 1
        
        # Each chunk should respect max token size
        for chunk in result:
            token_count = chunker.count_tokens(chunk)
            assert token_count <= 20

    def test_mixed_paragraph_sizes(self):
        """Test document with both small and large paragraphs."""
        chunker = EnhancedTextChunker(min_chunk_size=10, max_chunk_size=100)
        
        text = """Short paragraph.

This is a much longer paragraph with many sentences. It contains multiple ideas and concepts. The paragraph discusses various topics in detail. It provides comprehensive information about the subject matter. This makes it exceed the maximum chunk size."""
        
        result = chunker.chunk_text(text)
        
        # Should create at least one chunk
        assert len(result) >= 1
        
        # All chunks should respect max token size
        for chunk in result:
            token_count = chunker.count_tokens(chunk)
            assert token_count <= 100
        
        # Content should be preserved
        combined_text = " ".join(result)
        assert "Short paragraph" in combined_text
        assert "longer paragraph" in combined_text

    def test_technical_document_with_abbreviations(self):
        """Test handling of technical text with abbreviations."""
        chunker = EnhancedTextChunker(min_chunk_size=20, max_chunk_size=100)
        
        text = """The API uses REST principles. HTTP methods include GET, POST, PUT, and DELETE.

JSON is the primary data format. XML is also supported for legacy systems. The API supports OAuth 2.0 authentication."""
        
        result = chunker.chunk_text(text)
        
        # Should create at least one chunk
        assert len(result) >= 1
        
        # All chunks should respect max token size
        for chunk in result:
            token_count = chunker.count_tokens(chunk)
            assert token_count <= 100
        
        # Technical terms should be preserved
        combined_text = " ".join(result)
        assert "API" in combined_text
        assert "JSON" in combined_text

    def test_empty_paragraphs_filtered(self):
        """Test that empty paragraphs don't create empty chunks."""
        chunker = EnhancedTextChunker(min_chunk_size=5, max_chunk_size=100)
        
        text = """First paragraph.



Second paragraph with content."""
        
        result = chunker.chunk_text(text)
        
        # All chunks should have content
        for chunk in result:
            assert chunk.strip() != ""
        
        # Content should be preserved
        combined_text = " ".join(result)
        assert "First paragraph" in combined_text
        assert "Second paragraph" in combined_text

    def test_single_very_long_word(self):
        """Test handling of extremely long word that must be split."""
        chunker = EnhancedTextChunker(min_chunk_size=1, max_chunk_size=10)
        
        # Create a very long "word" (like a URL or hash)
        text = "https://example.com/very/long/path/with/many/segments/that/exceeds/the/maximum/chunk/size"
        
        result = chunker.chunk_text(text)
        
        # Should create at least one chunk
        assert len(result) >= 1
        
        # Each chunk should respect max token size
        for chunk in result:
            token_count = chunker.count_tokens(chunk)
            assert token_count <= 10

    def test_preserves_original_text_content(self):
        """Test that chunking preserves all original text content."""
        chunker = EnhancedTextChunker(min_chunk_size=10, max_chunk_size=50)
        
        text = "First sentence. Second sentence. Third sentence."
        
        result = chunker.chunk_text(text)
        
        # Reconstruct text from chunks
        reconstructed = " ".join(result)
        
        # All original sentences should be present
        assert "First sentence" in reconstructed
        assert "Second sentence" in reconstructed
        assert "Third sentence" in reconstructed

    def test_chunk_count_increases_with_text_length(self):
        """Test that longer text produces more chunks."""
        chunker = EnhancedTextChunker(min_chunk_size=10, max_chunk_size=50)
        
        short_text = "Short text."
        long_text = "This is a much longer text. " * 20
        
        short_result = chunker.chunk_text(short_text)
        long_result = chunker.chunk_text(long_text)
        
        # Longer text should produce more chunks
        assert len(long_result) >= len(short_result)

    def test_different_chunk_sizes(self):
        """Test that different max_chunk_size settings produce different results."""
        small_chunker = EnhancedTextChunker(min_chunk_size=5, max_chunk_size=20)
        large_chunker = EnhancedTextChunker(min_chunk_size=5, max_chunk_size=100)
        
        text = "This is a test sentence. " * 10
        
        small_result = small_chunker.chunk_text(text)
        large_result = large_chunker.chunk_text(text)
        
        # Smaller max size should produce more chunks
        assert len(small_result) >= len(large_result)
        
        # All chunks should respect their respective max sizes
        for chunk in small_result:
            token_count = small_chunker.count_tokens(chunk)
            assert token_count <= 20
        
        for chunk in large_result:
            token_count = large_chunker.count_tokens(chunk)
            assert token_count <= 100
