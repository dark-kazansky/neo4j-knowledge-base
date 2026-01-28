# Chunker Class - Comprehensive Guide

## Overview

The `Chunker` class provides a unified interface for text chunking with support for 8 different strategies. It's designed to handle various document types and use cases, from simple fixed-size splitting to advanced semantic and hierarchical chunking.

## Installation

```python
from src.knowledge_base.chunker import Chunker, ChunkingStrategy
```

## Basic Usage

```python
# Initialize chunker
chunker = Chunker(
    chunk_size=512,           # Target chunk size in tokens
    overlap=50,               # Overlap for sliding window
    min_chunk_size=100,       # Minimum chunk size
    max_chunk_size=2048,      # Maximum chunk size
    similarity_threshold=0.75 # For semantic chunking
)

# Chunk text
chunks, metadata = chunker.chunk(text, ChunkingStrategy.FIXED_SIZE)
```

## Chunking Strategies

### 1. Fixed-Size Chunking
### 2. Sliding Window / Overlapping Chunking
### 3. Paragraph Chunking
### 4. Document Structure Chunking
### 5. Semantic Chunking
### 6. Topic-Based Chunking
### 7. Hierarchical Chunking
### 8. Recursive Chunking

See full documentation in the source code and examples.

## Examples

See `examples/chunker_usage.py` for complete working examples of all strategies.
