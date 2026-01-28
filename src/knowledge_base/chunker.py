"""Comprehensive text chunking with multiple strategies."""

import re
import tiktoken
import numpy as np
from typing import List, Dict, Optional, Tuple, Callable
from enum import Enum
from dataclasses import dataclass


class ChunkingStrategy(Enum):
    """Available chunking strategies."""
    FIXED_SIZE = "fixed_size"
    SLIDING_WINDOW = "sliding_window"
    PARAGRAPH = "paragraph"
    DOCUMENT_STRUCTURE = "document_structure"
    SEMANTIC = "semantic"
    TOPIC_BASED = "topic_based"
    HIERARCHICAL = "hierarchical"
    RECURSIVE = "recursive"


@dataclass
class ChunkMetadata:
    """Metadata for a chunk."""
    chunk_number: int
    start_char: int
    end_char: int
    token_count: int
    strategy: ChunkingStrategy
    level: Optional[int] = None  # For hierarchical chunking
    parent_id: Optional[int] = None  # For hierarchical chunking
    topic: Optional[str] = None  # For topic-based chunking


class Chunker:
    """Comprehensive text chunker supporting multiple strategies.
    
    Supports:
    - Fixed-size Chunking: Split text into equal-sized chunks
    - Overlapping/Sliding Window: Chunks with overlap for context preservation
    - Paragraph: Split on paragraph boundaries
    - Document-structure: Respect document structure (headers, sections)
    - Semantic: Use embeddings to detect topic changes
    - Topic-based: Group by detected topics
    - Hierarchical: Create parent-child chunk relationships
    - Recursive: Apply chunking recursively with different strategies
    """

    def __init__(
        self,
        chunk_size: int = 512,
        overlap: int = 50,
        min_chunk_size: int = 100,
        max_chunk_size: int = 2048,
        similarity_threshold: float = 0.75,
        embedding_client: Optional[object] = None
    ):
        """Initialize the Chunker.
        
        Args:
            chunk_size: Target chunk size in tokens (default: 512)
            overlap: Number of overlapping tokens for sliding window (default: 50)
            min_chunk_size: Minimum chunk size in tokens (default: 100)
            max_chunk_size: Maximum chunk size in tokens (default: 2048)
            similarity_threshold: Threshold for semantic similarity (default: 0.75)
            embedding_client: Optional client for generating embeddings (required for semantic/topic-based)
        """
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.min_chunk_size = min_chunk_size
        self.max_chunk_size = max_chunk_size
        self.similarity_threshold = similarity_threshold
        self.embedding_client = embedding_client
        
        # Initialize tokenizer
        try:
            self.tokenizer = tiktoken.get_encoding("cl100k_base")
        except Exception:
            self.tokenizer = tiktoken.get_encoding("gpt2")
    
    def count_tokens(self, text: str) -> int:
        """Count tokens in text."""
        if not text:
            return 0
        return len(self.tokenizer.encode(text))
    
    def chunk(
        self,
        text: str,
        strategy: ChunkingStrategy = ChunkingStrategy.FIXED_SIZE,
        **kwargs
    ) -> Tuple[List[str], List[ChunkMetadata]]:
        """Chunk text using the specified strategy.
        
        Args:
            text: Text to chunk
            strategy: Chunking strategy to use
            **kwargs: Additional strategy-specific parameters
            
        Returns:
            Tuple of (chunks, metadata)
        """
        if not text or not text.strip():
            return [], []
        
        # Route to appropriate chunking method
        if strategy == ChunkingStrategy.FIXED_SIZE:
            return self._fixed_size_chunking(text, **kwargs)
        elif strategy == ChunkingStrategy.SLIDING_WINDOW:
            return self._sliding_window_chunking(text, **kwargs)
        elif strategy == ChunkingStrategy.PARAGRAPH:
            return self._paragraph_chunking(text, **kwargs)
        elif strategy == ChunkingStrategy.DOCUMENT_STRUCTURE:
            return self._document_structure_chunking(text, **kwargs)
        elif strategy == ChunkingStrategy.SEMANTIC:
            return self._semantic_chunking(text, **kwargs)
        elif strategy == ChunkingStrategy.TOPIC_BASED:
            return self._topic_based_chunking(text, **kwargs)
        elif strategy == ChunkingStrategy.HIERARCHICAL:
            return self._hierarchical_chunking(text, **kwargs)
        elif strategy == ChunkingStrategy.RECURSIVE:
            return self._recursive_chunking(text, **kwargs)
        else:
            raise ValueError(f"Unknown chunking strategy: {strategy}")
    
    # ==================== Fixed-size Chunking ====================
    
    def _fixed_size_chunking(
        self,
        text: str,
        chunk_size: Optional[int] = None
    ) -> Tuple[List[str], List[ChunkMetadata]]:
        """Split text into fixed-size chunks.
        
        Args:
            text: Text to chunk
            chunk_size: Override default chunk size
            
        Returns:
            Tuple of (chunks, metadata)
        """
        target_size = chunk_size or self.chunk_size
        chunks = []
        metadata = []
        
        tokens = self.tokenizer.encode(text)
        start_char = 0
        
        for i in range(0, len(tokens), target_size):
            chunk_tokens = tokens[i:i + target_size]
            chunk_text = self.tokenizer.decode(chunk_tokens)
            
            end_char = start_char + len(chunk_text)
            
            chunks.append(chunk_text)
            metadata.append(ChunkMetadata(
                chunk_number=len(chunks),
                start_char=start_char,
                end_char=end_char,
                token_count=len(chunk_tokens),
                strategy=ChunkingStrategy.FIXED_SIZE
            ))
            
            start_char = end_char
        
        return chunks, metadata
    
    # ==================== Sliding Window Chunking ====================
    
    def _sliding_window_chunking(
        self,
        text: str,
        chunk_size: Optional[int] = None,
        overlap: Optional[int] = None
    ) -> Tuple[List[str], List[ChunkMetadata]]:
        """Split text with overlapping windows.
        
        Args:
            text: Text to chunk
            chunk_size: Override default chunk size
            overlap: Override default overlap
            
        Returns:
            Tuple of (chunks, metadata)
        """
        target_size = chunk_size or self.chunk_size
        target_overlap = overlap or self.overlap
        
        chunks = []
        metadata = []
        
        tokens = self.tokenizer.encode(text)
        stride = target_size - target_overlap
        
        if stride <= 0:
            stride = target_size  # Fallback if overlap >= chunk_size
        
        start_char = 0
        
        for i in range(0, len(tokens), stride):
            chunk_tokens = tokens[i:i + target_size]
            chunk_text = self.tokenizer.decode(chunk_tokens)
            
            end_char = start_char + len(chunk_text)
            
            chunks.append(chunk_text)
            metadata.append(ChunkMetadata(
                chunk_number=len(chunks),
                start_char=start_char,
                end_char=end_char,
                token_count=len(chunk_tokens),
                strategy=ChunkingStrategy.SLIDING_WINDOW
            ))
            
            # Approximate character position for next chunk
            if i + stride < len(tokens):
                overlap_tokens = tokens[i + stride - target_overlap:i + stride]
                overlap_text = self.tokenizer.decode(overlap_tokens)
                start_char = end_char - len(overlap_text)
            else:
                start_char = end_char
            
            # Stop if we've reached the end
            if i + target_size >= len(tokens):
                break
        
        return chunks, metadata
    
    # ==================== Paragraph Chunking ====================
    
    def _paragraph_chunking(
        self,
        text: str,
        merge_small: bool = True
    ) -> Tuple[List[str], List[ChunkMetadata]]:
        """Split text by paragraphs.
        
        Args:
            text: Text to chunk
            merge_small: Whether to merge small paragraphs
            
        Returns:
            Tuple of (chunks, metadata)
        """
        # Split on double newlines
        paragraphs = re.split(r'\n\n+', text)
        paragraphs = [p.strip() for p in paragraphs if p.strip()]
        
        chunks = []
        metadata = []
        start_char = 0
        
        current_chunk = ""
        current_start = 0
        
        for para in paragraphs:
            para_tokens = self.count_tokens(para)
            
            # Find actual position in original text
            para_start = text.find(para, start_char)
            if para_start == -1:
                para_start = start_char
            
            if not current_chunk:
                current_chunk = para
                current_start = para_start
            elif merge_small and self.count_tokens(current_chunk) < self.min_chunk_size:
                # Merge with previous if too small
                combined = current_chunk + "\n\n" + para
                if self.count_tokens(combined) <= self.max_chunk_size:
                    current_chunk = combined
                else:
                    # Can't merge, save current and start new
                    chunks.append(current_chunk)
                    metadata.append(ChunkMetadata(
                        chunk_number=len(chunks),
                        start_char=current_start,
                        end_char=current_start + len(current_chunk),
                        token_count=self.count_tokens(current_chunk),
                        strategy=ChunkingStrategy.PARAGRAPH
                    ))
                    current_chunk = para
                    current_start = para_start
            else:
                # Save current chunk and start new
                chunks.append(current_chunk)
                metadata.append(ChunkMetadata(
                    chunk_number=len(chunks),
                    start_char=current_start,
                    end_char=current_start + len(current_chunk),
                    token_count=self.count_tokens(current_chunk),
                    strategy=ChunkingStrategy.PARAGRAPH
                ))
                current_chunk = para
                current_start = para_start
            
            start_char = para_start + len(para)
        
        # Don't forget last chunk
        if current_chunk:
            chunks.append(current_chunk)
            metadata.append(ChunkMetadata(
                chunk_number=len(chunks),
                start_char=current_start,
                end_char=current_start + len(current_chunk),
                token_count=self.count_tokens(current_chunk),
                strategy=ChunkingStrategy.PARAGRAPH
            ))
        
        return chunks, metadata
    
    # ==================== Document Structure Chunking ====================
    
    def _document_structure_chunking(
        self,
        text: str,
        header_patterns: Optional[List[str]] = None
    ) -> Tuple[List[str], List[ChunkMetadata]]:
        """Split text respecting document structure (headers, sections).
        
        Args:
            text: Text to chunk
            header_patterns: Regex patterns for headers (default: markdown headers)
            
        Returns:
            Tuple of (chunks, metadata)
        """
        if header_patterns is None:
            # Default: Markdown headers (# Header, ## Header, etc.)
            header_patterns = [
                r'^#{1,6}\s+.+$',  # Markdown headers
                r'^[A-Z][A-Za-z\s]+:$',  # Title case headers with colon
                r'^\d+\.\s+[A-Z].+$',  # Numbered sections
            ]
        
        lines = text.split('\n')
        sections = []
        current_section = []
        current_start = 0
        char_pos = 0
        
        for line in lines:
            is_header = any(re.match(pattern, line.strip(), re.MULTILINE) for pattern in header_patterns)
            
            if is_header and current_section:
                # Save current section
                section_text = '\n'.join(current_section)
                sections.append((section_text, current_start, char_pos))
                current_section = [line]
                current_start = char_pos
            else:
                current_section.append(line)
            
            char_pos += len(line) + 1  # +1 for newline
        
        # Don't forget last section
        if current_section:
            section_text = '\n'.join(current_section)
            sections.append((section_text, current_start, char_pos))
        
        # Convert sections to chunks with metadata
        chunks = []
        metadata = []
        
        for section_text, start, end in sections:
            # Split large sections
            if self.count_tokens(section_text) > self.max_chunk_size:
                # Recursively chunk large sections
                sub_chunks, _ = self._paragraph_chunking(section_text)
                for sub_chunk in sub_chunks:
                    chunks.append(sub_chunk)
                    metadata.append(ChunkMetadata(
                        chunk_number=len(chunks),
                        start_char=start,
                        end_char=start + len(sub_chunk),
                        token_count=self.count_tokens(sub_chunk),
                        strategy=ChunkingStrategy.DOCUMENT_STRUCTURE
                    ))
            else:
                chunks.append(section_text)
                metadata.append(ChunkMetadata(
                    chunk_number=len(chunks),
                    start_char=start,
                    end_char=end,
                    token_count=self.count_tokens(section_text),
                    strategy=ChunkingStrategy.DOCUMENT_STRUCTURE
                ))
        
        return chunks, metadata
    
    # ==================== Semantic Chunking ====================
    
    def _semantic_chunking(
        self,
        text: str,
        similarity_threshold: Optional[float] = None
    ) -> Tuple[List[str], List[ChunkMetadata]]:
        """Split text based on semantic similarity using embeddings.
        
        Args:
            text: Text to chunk
            similarity_threshold: Override default similarity threshold
            
        Returns:
            Tuple of (chunks, metadata)
        """
        if self.embedding_client is None:
            raise ValueError("Embedding client required for semantic chunking")
        
        threshold = similarity_threshold or self.similarity_threshold
        
        # Split into sentences
        sentences = self._split_into_sentences(text)
        
        if len(sentences) <= 1:
            return [text], [ChunkMetadata(
                chunk_number=1,
                start_char=0,
                end_char=len(text),
                token_count=self.count_tokens(text),
                strategy=ChunkingStrategy.SEMANTIC
            )]
        
        # Generate embeddings
        embeddings = []
        for sentence in sentences:
            try:
                embedding = self.embedding_client.generate_embedding(sentence)
                embeddings.append(embedding)
            except Exception:
                embeddings.append(None)
        
        # Find semantic boundaries
        boundaries = [0]  # Start with first sentence
        for i in range(len(embeddings) - 1):
            if embeddings[i] is None or embeddings[i + 1] is None:
                boundaries.append(i + 1)
                continue
            
            similarity = self._cosine_similarity(embeddings[i], embeddings[i + 1])
            if similarity < threshold:
                boundaries.append(i + 1)
        
        # Create chunks from boundaries
        chunks = []
        metadata = []
        start_char = 0
        
        for i in range(len(boundaries)):
            start_idx = boundaries[i]
            end_idx = boundaries[i + 1] if i + 1 < len(boundaries) else len(sentences)
            
            chunk_sentences = sentences[start_idx:end_idx]
            chunk_text = " ".join(chunk_sentences)
            
            # Respect max chunk size
            if self.count_tokens(chunk_text) > self.max_chunk_size:
                # Split further using fixed-size
                sub_chunks, _ = self._fixed_size_chunking(chunk_text)
                for sub_chunk in sub_chunks:
                    chunks.append(sub_chunk)
                    metadata.append(ChunkMetadata(
                        chunk_number=len(chunks),
                        start_char=start_char,
                        end_char=start_char + len(sub_chunk),
                        token_count=self.count_tokens(sub_chunk),
                        strategy=ChunkingStrategy.SEMANTIC
                    ))
                    start_char += len(sub_chunk)
            else:
                chunks.append(chunk_text)
                metadata.append(ChunkMetadata(
                    chunk_number=len(chunks),
                    start_char=start_char,
                    end_char=start_char + len(chunk_text),
                    token_count=self.count_tokens(chunk_text),
                    strategy=ChunkingStrategy.SEMANTIC
                ))
                start_char += len(chunk_text)
        
        return chunks, metadata
    
    # ==================== Topic-based Chunking ====================
    
    def _topic_based_chunking(
        self,
        text: str,
        num_topics: int = 5
    ) -> Tuple[List[str], List[ChunkMetadata]]:
        """Group text by detected topics using clustering.
        
        Args:
            text: Text to chunk
            num_topics: Number of topics to detect
            
        Returns:
            Tuple of (chunks, metadata)
        """
        if self.embedding_client is None:
            raise ValueError("Embedding client required for topic-based chunking")
        
        # Split into sentences
        sentences = self._split_into_sentences(text)
        
        if len(sentences) <= num_topics:
            # Not enough sentences for clustering, fall back to semantic
            return self._semantic_chunking(text)
        
        # Generate embeddings
        embeddings = []
        valid_sentences = []
        for sentence in sentences:
            try:
                embedding = self.embedding_client.generate_embedding(sentence)
                embeddings.append(embedding)
                valid_sentences.append(sentence)
            except Exception:
                continue
        
        if len(embeddings) < num_topics:
            return self._semantic_chunking(text)
        
        # Simple clustering: group consecutive sentences with similar embeddings
        # This is a simplified version - for production, use proper clustering (KMeans, etc.)
        topics = self._simple_clustering(embeddings, num_topics)
        
        # Group sentences by topic
        chunks = []
        metadata = []
        start_char = 0
        
        current_topic = topics[0]
        current_sentences = [valid_sentences[0]]
        
        for i in range(1, len(topics)):
            if topics[i] == current_topic and self.count_tokens(" ".join(current_sentences + [valid_sentences[i]])) <= self.max_chunk_size:
                current_sentences.append(valid_sentences[i])
            else:
                # Save current chunk
                chunk_text = " ".join(current_sentences)
                chunks.append(chunk_text)
                metadata.append(ChunkMetadata(
                    chunk_number=len(chunks),
                    start_char=start_char,
                    end_char=start_char + len(chunk_text),
                    token_count=self.count_tokens(chunk_text),
                    strategy=ChunkingStrategy.TOPIC_BASED,
                    topic=f"topic_{current_topic}"
                ))
                start_char += len(chunk_text)
                
                current_topic = topics[i]
                current_sentences = [valid_sentences[i]]
        
        # Don't forget last chunk
        if current_sentences:
            chunk_text = " ".join(current_sentences)
            chunks.append(chunk_text)
            metadata.append(ChunkMetadata(
                chunk_number=len(chunks),
                start_char=start_char,
                end_char=start_char + len(chunk_text),
                token_count=self.count_tokens(chunk_text),
                strategy=ChunkingStrategy.TOPIC_BASED,
                topic=f"topic_{current_topic}"
            ))
        
        return chunks, metadata
    
    # ==================== Hierarchical Chunking ====================
    
    def _hierarchical_chunking(
        self,
        text: str,
        levels: int = 3
    ) -> Tuple[List[str], List[ChunkMetadata]]:
        """Create hierarchical chunks with parent-child relationships.
        
        Args:
            text: Text to chunk
            levels: Number of hierarchy levels
            
        Returns:
            Tuple of (chunks, metadata) - includes all levels
        """
        all_chunks = []
        all_metadata = []
        
        # Level 0: Document level (entire text)
        all_chunks.append(text)
        all_metadata.append(ChunkMetadata(
            chunk_number=1,
            start_char=0,
            end_char=len(text),
            token_count=self.count_tokens(text),
            strategy=ChunkingStrategy.HIERARCHICAL,
            level=0,
            parent_id=None
        ))
        
        # Level 1: Large sections (paragraphs)
        level1_chunks, level1_meta = self._paragraph_chunking(text)
        for i, (chunk, meta) in enumerate(zip(level1_chunks, level1_meta)):
            all_chunks.append(chunk)
            all_metadata.append(ChunkMetadata(
                chunk_number=len(all_chunks),
                start_char=meta.start_char,
                end_char=meta.end_char,
                token_count=meta.token_count,
                strategy=ChunkingStrategy.HIERARCHICAL,
                level=1,
                parent_id=1  # Parent is the document
            ))
        
        # Level 2+: Progressively smaller chunks
        for level in range(2, levels):
            parent_chunks = level1_chunks if level == 2 else all_chunks[-len(level1_chunks):]
            
            for parent_idx, parent_chunk in enumerate(parent_chunks):
                # Split parent into smaller chunks
                if self.count_tokens(parent_chunk) > self.chunk_size:
                    sub_chunks, _ = self._fixed_size_chunking(
                        parent_chunk,
                        chunk_size=self.chunk_size // (2 ** (level - 1))
                    )
                    
                    for sub_chunk in sub_chunks:
                        all_chunks.append(sub_chunk)
                        all_metadata.append(ChunkMetadata(
                            chunk_number=len(all_chunks),
                            start_char=0,  # Relative to parent
                            end_char=len(sub_chunk),
                            token_count=self.count_tokens(sub_chunk),
                            strategy=ChunkingStrategy.HIERARCHICAL,
                            level=level,
                            parent_id=len(all_chunks) - len(sub_chunks) - len(parent_chunks) + parent_idx + 1
                        ))
        
        return all_chunks, all_metadata
    
    # ==================== Recursive Chunking ====================
    
    def _recursive_chunking(
        self,
        text: str,
        strategies: Optional[List[ChunkingStrategy]] = None,
        max_depth: int = 3
    ) -> Tuple[List[str], List[ChunkMetadata]]:
        """Apply chunking strategies recursively.
        
        Args:
            text: Text to chunk
            strategies: List of strategies to apply in order
            max_depth: Maximum recursion depth
            
        Returns:
            Tuple of (chunks, metadata)
        """
        if strategies is None:
            strategies = [
                ChunkingStrategy.DOCUMENT_STRUCTURE,
                ChunkingStrategy.PARAGRAPH,
                ChunkingStrategy.FIXED_SIZE
            ]
        
        def recursive_split(
            chunk_text: str,
            depth: int,
            strategy_idx: int
        ) -> List[Tuple[str, ChunkMetadata]]:
            """Recursively split chunks."""
            if depth >= max_depth or strategy_idx >= len(strategies):
                return [(chunk_text, ChunkMetadata(
                    chunk_number=0,  # Will be renumbered
                    start_char=0,
                    end_char=len(chunk_text),
                    token_count=self.count_tokens(chunk_text),
                    strategy=ChunkingStrategy.RECURSIVE,
                    level=depth
                ))]
            
            # Apply current strategy
            strategy = strategies[strategy_idx]
            sub_chunks, _ = self.chunk(chunk_text, strategy)
            
            # Check if chunks need further splitting
            results = []
            for sub_chunk in sub_chunks:
                if self.count_tokens(sub_chunk) > self.max_chunk_size:
                    # Recursively split
                    results.extend(recursive_split(sub_chunk, depth + 1, strategy_idx + 1))
                else:
                    results.append((sub_chunk, ChunkMetadata(
                        chunk_number=0,
                        start_char=0,
                        end_char=len(sub_chunk),
                        token_count=self.count_tokens(sub_chunk),
                        strategy=ChunkingStrategy.RECURSIVE,
                        level=depth
                    )))
            
            return results
        
        # Start recursive splitting
        results = recursive_split(text, 0, 0)
        
        # Renumber chunks
        chunks = []
        metadata = []
        for i, (chunk_text, meta) in enumerate(results):
            chunks.append(chunk_text)
            meta.chunk_number = i + 1
            metadata.append(meta)
        
        return chunks, metadata
    
    # ==================== Helper Methods ====================
    
    def _split_into_sentences(self, text: str) -> List[str]:
        """Split text into sentences."""
        if not text:
            return []
        sentences = re.split(r'(?<=[.!?])\s+', text)
        return [s.strip() for s in sentences if s.strip()]
    
    def _cosine_similarity(self, vec1: List[float], vec2: List[float]) -> float:
        """Calculate cosine similarity between vectors."""
        v1 = np.array(vec1)
        v2 = np.array(vec2)
        
        dot_product = np.dot(v1, v2)
        norm_v1 = np.linalg.norm(v1)
        norm_v2 = np.linalg.norm(v2)
        
        if norm_v1 == 0 or norm_v2 == 0:
            return 0.0
        
        return float(dot_product / (norm_v1 * norm_v2))
    
    def _simple_clustering(self, embeddings: List[List[float]], num_clusters: int) -> List[int]:
        """Simple clustering of embeddings into topics.
        
        This is a simplified version using similarity thresholds.
        For production, consider using sklearn's KMeans or similar.
        """
        if len(embeddings) <= num_clusters:
            return list(range(len(embeddings)))
        
        # Assign first embedding to cluster 0
        clusters = [0]
        cluster_centers = [embeddings[0]]
        
        for embedding in embeddings[1:]:
            # Find most similar cluster
            max_similarity = -1
            best_cluster = 0
            
            for cluster_id, center in enumerate(cluster_centers):
                similarity = self._cosine_similarity(embedding, center)
                if similarity > max_similarity:
                    max_similarity = similarity
                    best_cluster = cluster_id
            
            # Assign to cluster or create new one
            if max_similarity > self.similarity_threshold and len(cluster_centers) < num_clusters:
                clusters.append(best_cluster)
            elif len(cluster_centers) < num_clusters:
                # Create new cluster
                clusters.append(len(cluster_centers))
                cluster_centers.append(embedding)
            else:
                # Assign to best cluster
                clusters.append(best_cluster)
        
        return clusters
