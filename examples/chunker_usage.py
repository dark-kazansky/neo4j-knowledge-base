"""Example usage of the Chunker class with all strategies."""

import sys
sys.path.append('..')

from src.knowledge_base.chunker import Chunker, ChunkingStrategy
from src.knowledge_base.embedding_client import EmbeddingClient
from src.knowledge_base.config import EmbeddingConfig


# Sample text for demonstration
SAMPLE_TEXT = """
# Introduction to Machine Learning

Machine learning is a subset of artificial intelligence that focuses on building systems that can learn from data. These systems improve their performance over time without being explicitly programmed.

## Supervised Learning

Supervised learning is a type of machine learning where the model is trained on labeled data. The algorithm learns to map inputs to outputs based on example input-output pairs.

Common supervised learning algorithms include linear regression, logistic regression, decision trees, and neural networks. These algorithms are used for tasks like classification and regression.

## Unsupervised Learning

Unsupervised learning deals with unlabeled data. The algorithm tries to find patterns and structures in the data without any predefined labels.

Clustering and dimensionality reduction are common unsupervised learning techniques. K-means clustering and principal component analysis (PCA) are popular examples.

## Deep Learning

Deep learning is a subset of machine learning that uses neural networks with multiple layers. These deep neural networks can learn complex patterns in large amounts of data.

Convolutional neural networks (CNNs) are used for image processing. Recurrent neural networks (RNNs) are used for sequential data like text and time series.

# Conclusion

Machine learning continues to evolve and find applications in various domains. From healthcare to finance, ML is transforming how we solve complex problems.
"""


def print_chunks(chunks, metadata, strategy_name):
    """Print chunks with metadata."""
    print(f"\n{'='*80}")
    print(f"Strategy: {strategy_name}")
    print(f"{'='*80}")
    print(f"Total chunks: {len(chunks)}\n")
    
    for i, (chunk, meta) in enumerate(zip(chunks, metadata)):
        print(f"--- Chunk {meta.chunk_number} ---")
        print(f"Tokens: {meta.token_count}")
        print(f"Chars: {meta.start_char}-{meta.end_char}")
        if meta.level is not None:
            print(f"Level: {meta.level}, Parent: {meta.parent_id}")
        if meta.topic:
            print(f"Topic: {meta.topic}")
        print(f"Text preview: {chunk[:100]}...")
        print()


def main():
    """Demonstrate all chunking strategies."""
    
    # Initialize chunker (without embedding client for basic strategies)
    chunker = Chunker(
        chunk_size=256,
        overlap=50,
        min_chunk_size=100,
        max_chunk_size=512
    )
    
    # 1. Fixed-size Chunking
    print("\n" + "="*80)
    print("1. FIXED-SIZE CHUNKING")
    print("="*80)
    chunks, metadata = chunker.chunk(SAMPLE_TEXT, ChunkingStrategy.FIXED_SIZE)
    print_chunks(chunks, metadata, "Fixed-size")
    
    # 2. Sliding Window Chunking
    print("\n" + "="*80)
    print("2. SLIDING WINDOW CHUNKING")
    print("="*80)
    chunks, metadata = chunker.chunk(SAMPLE_TEXT, ChunkingStrategy.SLIDING_WINDOW)
    print_chunks(chunks, metadata, "Sliding Window")
    
    # 3. Paragraph Chunking
    print("\n" + "="*80)
    print("3. PARAGRAPH CHUNKING")
    print("="*80)
    chunks, metadata = chunker.chunk(SAMPLE_TEXT, ChunkingStrategy.PARAGRAPH)
    print_chunks(chunks, metadata, "Paragraph")
    
    # 4. Document Structure Chunking
    print("\n" + "="*80)
    print("4. DOCUMENT STRUCTURE CHUNKING")
    print("="*80)
    chunks, metadata = chunker.chunk(SAMPLE_TEXT, ChunkingStrategy.DOCUMENT_STRUCTURE)
    print_chunks(chunks, metadata, "Document Structure")
    
    # 5. Hierarchical Chunking
    print("\n" + "="*80)
    print("5. HIERARCHICAL CHUNKING")
    print("="*80)
    chunks, metadata = chunker.chunk(SAMPLE_TEXT, ChunkingStrategy.HIERARCHICAL, levels=3)
    print_chunks(chunks, metadata, "Hierarchical")
    
    # 6. Recursive Chunking
    print("\n" + "="*80)
    print("6. RECURSIVE CHUNKING")
    print("="*80)
    chunks, metadata = chunker.chunk(
        SAMPLE_TEXT,
        ChunkingStrategy.RECURSIVE,
        strategies=[
            ChunkingStrategy.DOCUMENT_STRUCTURE,
            ChunkingStrategy.PARAGRAPH,
            ChunkingStrategy.FIXED_SIZE
        ]
    )
    print_chunks(chunks, metadata, "Recursive")
    
    # 7. Semantic Chunking (requires embedding client)
    print("\n" + "="*80)
    print("7. SEMANTIC CHUNKING (requires embedding client)")
    print("="*80)
    print("To use semantic chunking, initialize with an embedding client:")
    print("""
    embedding_config = EmbeddingConfig(
        base_url="http://localhost:11434",
        model="nomic-embed-text"
    )
    embedding_client = EmbeddingClient(embedding_config)
    
    chunker_with_embeddings = Chunker(
        chunk_size=256,
        embedding_client=embedding_client
    )
    
    chunks, metadata = chunker_with_embeddings.chunk(
        text,
        ChunkingStrategy.SEMANTIC
    )
    """)
    
    # 8. Topic-based Chunking (requires embedding client)
    print("\n" + "="*80)
    print("8. TOPIC-BASED CHUNKING (requires embedding client)")
    print("="*80)
    print("To use topic-based chunking, initialize with an embedding client:")
    print("""
    chunks, metadata = chunker_with_embeddings.chunk(
        text,
        ChunkingStrategy.TOPIC_BASED,
        num_topics=5
    )
    """)
    
    # Summary
    print("\n" + "="*80)
    print("SUMMARY OF CHUNKING STRATEGIES")
    print("="*80)
    print("""
    1. Fixed-size: Equal-sized chunks based on token count
       - Use when: Uniform chunk sizes needed, simple splitting
       
    2. Sliding Window: Overlapping chunks for context preservation
       - Use when: Context between chunks is important
       
    3. Paragraph: Split on paragraph boundaries
       - Use when: Document has clear paragraph structure
       
    4. Document Structure: Respect headers and sections
       - Use when: Document has hierarchical structure (markdown, etc.)
       
    5. Semantic: Split based on semantic similarity
       - Use when: Want topically coherent chunks
       - Requires: Embedding client
       
    6. Topic-based: Group by detected topics
       - Use when: Want to cluster related content
       - Requires: Embedding client
       
    7. Hierarchical: Create parent-child relationships
       - Use when: Need multi-level granularity
       
    8. Recursive: Apply multiple strategies in sequence
       - Use when: Complex documents need multi-stage processing
    """)


if __name__ == "__main__":
    main()
