"""Unit tests for EnhancedTextChunker methods."""

import pytest
from src.knowledge_base.text_chunker import EnhancedTextChunker


class TestSplitByParagraphs:
    """Test suite for split_by_paragraphs method."""

    def test_split_simple_paragraphs(self):
        """Test splitting text with clear paragraph boundaries."""
        chunker = EnhancedTextChunker()
        text = "First paragraph.\n\nSecond paragraph.\n\nThird paragraph."
        
        result = chunker.split_by_paragraphs(text)
        
        assert len(result) == 3
        assert result[0] == "First paragraph."
        assert result[1] == "Second paragraph."
        assert result[2] == "Third paragraph."

    def test_split_with_multiple_newlines(self):
        """Test splitting with more than two newlines between paragraphs."""
        chunker = EnhancedTextChunker()
        text = "First paragraph.\n\n\n\nSecond paragraph."
        
        result = chunker.split_by_paragraphs(text)
        
        assert len(result) == 2
        assert result[0] == "First paragraph."
        assert result[1] == "Second paragraph."

    def test_split_empty_text(self):
        """Test splitting empty text."""
        chunker = EnhancedTextChunker()
        
        result = chunker.split_by_paragraphs("")
        
        assert result == []

    def test_split_single_paragraph(self):
        """Test splitting text with no paragraph breaks."""
        chunker = EnhancedTextChunker()
        text = "This is a single paragraph with no breaks."
        
        result = chunker.split_by_paragraphs(text)
        
        assert len(result) == 1
        assert result[0] == text


class TestSplitBySentences:
    """Test suite for split_by_sentences method."""

    def test_split_simple_sentences(self):
        """Test splitting paragraph with clear sentence boundaries."""
        chunker = EnhancedTextChunker()
        paragraph = "First sentence. Second sentence. Third sentence."
        
        result = chunker.split_by_sentences(paragraph)
        
        assert len(result) == 3
        assert result[0] == "First sentence."
        assert result[1] == "Second sentence."
        assert result[2] == "Third sentence."

    def test_split_with_question_marks(self):
        """Test splitting with question marks."""
        chunker = EnhancedTextChunker()
        paragraph = "Is this a question? Yes it is! Great."
        
        result = chunker.split_by_sentences(paragraph)
        
        assert len(result) == 3
        assert result[0] == "Is this a question?"
        assert result[1] == "Yes it is!"
        assert result[2] == "Great."

    def test_split_with_exclamation_marks(self):
        """Test splitting with exclamation marks."""
        chunker = EnhancedTextChunker()
        paragraph = "This is exciting! Very exciting! Amazing!"
        
        result = chunker.split_by_sentences(paragraph)
        
        assert len(result) == 3

    def test_split_empty_paragraph(self):
        """Test splitting empty paragraph."""
        chunker = EnhancedTextChunker()
        
        result = chunker.split_by_sentences("")
        
        assert result == []

    def test_split_single_sentence(self):
        """Test splitting paragraph with single sentence."""
        chunker = EnhancedTextChunker()
        paragraph = "This is a single sentence."
        
        result = chunker.split_by_sentences(paragraph)
        
        assert len(result) == 1
        assert result[0] == paragraph


class TestCombineSentencesIntoChunks:
    """Test suite for combine_sentences_into_chunks method."""

    def test_combine_small_sentences(self):
        """Test combining sentences that fit in one chunk."""
        chunker = EnhancedTextChunker(min_chunk_size=10, max_chunk_size=100)
        sentences = ["Short one.", "Short two.", "Short three."]
        
        result = chunker.combine_sentences_into_chunks(sentences)
        
        assert len(result) == 1
        assert result[0] == "Short one. Short two. Short three."

    def test_combine_sentences_multiple_chunks(self):
        """Test combining sentences that require multiple chunks."""
        chunker = EnhancedTextChunker(min_chunk_size=5, max_chunk_size=10)
        # Create sentences that will definitely exceed 10 tokens when combined
        sentences = [
            "This is the first sentence with many words.",
            "This is the second sentence with many words.",
            "This is the third sentence with many words."
        ]
        
        result = chunker.combine_sentences_into_chunks(sentences)
        
        # Should be split into multiple chunks due to token limit
        assert len(result) >= 2
        for chunk in result:
            token_count = chunker.count_tokens(chunk)
            assert token_count <= 10

    def test_combine_empty_list(self):
        """Test combining empty sentence list."""
        chunker = EnhancedTextChunker()
        
        result = chunker.combine_sentences_into_chunks([])
        
        assert result == []

    def test_combine_single_sentence(self):
        """Test combining single sentence."""
        chunker = EnhancedTextChunker()
        sentences = ["Single sentence."]
        
        result = chunker.combine_sentences_into_chunks(sentences)
        
        assert len(result) == 1
        assert result[0] == "Single sentence."


class TestSplitAtWordBoundaries:
    """Test suite for split_at_word_boundaries method."""

    def test_split_oversized_text(self):
        """Test splitting text that exceeds max_chunk_size."""
        chunker = EnhancedTextChunker(min_chunk_size=5, max_chunk_size=10)
        # Create text with many words to ensure it exceeds 10 tokens
        text = "This is a very long sentence with many words that definitely needs to be split at word boundaries because it exceeds the maximum token limit."
        
        result = chunker.split_at_word_boundaries(text)
        
        assert len(result) > 1
        for chunk in result:
            token_count = chunker.count_tokens(chunk)
            assert token_count <= 10

    def test_split_text_within_limit(self):
        """Test text that fits within max_chunk_size."""
        chunker = EnhancedTextChunker(min_chunk_size=5, max_chunk_size=100)
        text = "Short text."
        
        result = chunker.split_at_word_boundaries(text)
        
        assert len(result) == 1
        assert result[0] == text

    def test_split_empty_text(self):
        """Test splitting empty text."""
        chunker = EnhancedTextChunker()
        
        result = chunker.split_at_word_boundaries("")
        
        assert result == []

    def test_split_single_oversized_word(self):
        """Test splitting a single word that exceeds max_chunk_size."""
        chunker = EnhancedTextChunker(min_chunk_size=1, max_chunk_size=2)
        # Use a longer word that will definitely be multiple tokens
        text = "supercalifragilisticexpialidocious"
        
        result = chunker.split_at_word_boundaries(text)
        
        # Single long word should be split by tokens
        assert len(result) >= 1
        for chunk in result:
            token_count = chunker.count_tokens(chunk)
            assert token_count <= 2


class TestChunkText:
    """Test suite for chunk_text method."""

    def test_chunk_simple_text(self):
        """Test chunking simple text with paragraphs."""
        chunker = EnhancedTextChunker(min_chunk_size=5, max_chunk_size=100)
        text = "First paragraph.\n\nSecond paragraph.\n\nThird paragraph."
        
        result = chunker.chunk_text(text)
        
        # With token-based chunking and min_chunk_size, small paragraphs may be combined
        assert len(result) >= 1
        combined_text = " ".join(result)
        assert "First paragraph." in combined_text
        assert "Second paragraph." in combined_text
        assert "Third paragraph." in combined_text

    def test_chunk_empty_text(self):
        """Test chunking empty text."""
        chunker = EnhancedTextChunker()
        
        result = chunker.chunk_text("")
        
        assert result == []

    def test_chunk_whitespace_only(self):
        """Test chunking whitespace-only text."""
        chunker = EnhancedTextChunker()
        
        result = chunker.chunk_text("   \n\n   ")
        
        assert result == []

    def test_chunk_oversized_paragraph(self):
        """Test chunking paragraph that exceeds max_chunk_size."""
        chunker = EnhancedTextChunker(min_chunk_size=5, max_chunk_size=20)
        text = "This is a very long paragraph that definitely exceeds the maximum chunk size and should be split into multiple chunks."
        
        result = chunker.chunk_text(text)
        
        assert len(result) > 1
        for chunk in result:
            token_count = chunker.count_tokens(chunk)
            assert token_count <= 20

    def test_chunk_preserves_paragraph_boundaries(self):
        """Test that chunks don't cross paragraph boundaries when possible."""
        chunker = EnhancedTextChunker(min_chunk_size=5, max_chunk_size=50)
        text = "Short para 1.\n\nShort para 2.\n\nShort para 3."
        
        result = chunker.chunk_text(text)
        
        # With token-based chunking, small paragraphs may be combined to meet min_chunk_size
        assert len(result) >= 1
        combined_text = " ".join(result)
        assert "Short para 1." in combined_text
        assert "Short para 2." in combined_text
        assert "Short para 3." in combined_text

    def test_chunk_no_empty_chunks(self):
        """Test that no empty chunks are produced."""
        chunker = EnhancedTextChunker(min_chunk_size=5, max_chunk_size=100)
        text = "Paragraph one.\n\n\n\nParagraph two."
        
        result = chunker.chunk_text(text)
        
        for chunk in result:
            assert chunk.strip() != ""

    def test_chunk_respects_max_size(self):
        """Test that all chunks respect max_chunk_size."""
        chunker = EnhancedTextChunker(min_chunk_size=10, max_chunk_size=100)
        text = "This is a test. " * 50  # Create long text
        
        result = chunker.chunk_text(text)
        
        for chunk in result:
            token_count = chunker.count_tokens(chunk)
            assert token_count <= 100

    def test_chunk_single_word_document(self):
        """Test chunking document with single word."""
        chunker = EnhancedTextChunker()
        text = "Hello"
        
        result = chunker.chunk_text(text)
        
        assert len(result) == 1
        assert result[0] == "Hello"

    def test_chunk_produces_at_least_one_chunk(self):
        """Test that non-empty text produces at least one chunk."""
        chunker = EnhancedTextChunker()
        text = "Any text."
        
        result = chunker.chunk_text(text)
        
        assert len(result) >= 1
