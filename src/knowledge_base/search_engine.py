"""Search engine with hybrid BM25 and vector search."""

from typing import List
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed

from .config import SearchConfig
from .neo4j_client import Neo4jClient
from .embedding_client import EmbeddingClient
from .hybrid_ranker import HybridRanker
from .enhanced_search_ranker import EnhancedSearchRanker
from .models import SearchResult

logger = logging.getLogger(__name__)


class SearchEngine:
    """Executes hybrid search combining BM25 and vector similarity."""

    def __init__(
        self,
        neo4j_client: Neo4jClient,
        embedding_client: EmbeddingClient,
        hybrid_ranker: HybridRanker,
        config: SearchConfig,
        enhanced_ranker: EnhancedSearchRanker = None
    ):
        """Initialize SearchEngine with required dependencies.
        
        Args:
            neo4j_client: Client for Neo4j database operations
            embedding_client: Client for generating embeddings
            hybrid_ranker: Ranker for combining search results
            config: Search configuration (weights and limits)
            enhanced_ranker: Optional enhanced ranker for filtering and grouping
        """
        self.neo4j_client = neo4j_client
        self.embedding_client = embedding_client
        self.hybrid_ranker = hybrid_ranker
        self.config = config
        self.enhanced_ranker = enhanced_ranker
        logger.info("Initialized SearchEngine")

    def search(self, query: str):
        """Execute hybrid search combining BM25 and vector similarity.
        
        This method:
        1. Generates query embedding using EmbeddingClient
        2. Executes BM25 and vector searches in parallel
        3. Combines results using HybridRanker
        4. Optionally applies EnhancedSearchRanker for filtering and grouping
        5. Returns top results with document context
        
        Args:
            query: Search query text
            
        Returns:
            If enhanced_ranker is configured:
                Dictionary with 'documents' and 'chunks_by_doc' keys
            Otherwise:
                List of SearchResult objects sorted by combined relevance score
            
        Raises:
            ValueError: If query is empty or None
            ConnectionError: If embedding service is unavailable
            RuntimeError: If search execution fails
        """
        if not query or not query.strip():
            raise ValueError("Search query cannot be empty")
        
        logger.info(f"Executing hybrid search for query: '{query[:50]}...'")
        
        # Generate query embedding
        try:
            query_vector = self.embedding_client.generate_embedding(query)
            logger.debug(f"Generated query embedding with dimension {len(query_vector)}")
        except Exception as e:
            logger.error(f"Failed to generate query embedding: {e}")
            raise
        
        # Execute BM25 and vector searches in parallel
        bm25_results = []
        vector_results = []
        
        try:
            with ThreadPoolExecutor(max_workers=2) as executor:
                # Submit both search tasks
                bm25_future = executor.submit(
                    self.neo4j_client.bm25_search,
                    query,
                    self.config.limit
                )
                vector_future = executor.submit(
                    self.neo4j_client.vector_search,
                    query_vector,
                    self.config.limit
                )
                
                # Collect results as they complete
                for future in as_completed([bm25_future, vector_future]):
                    try:
                        result = future.result()
                        if future == bm25_future:
                            bm25_results = result
                            logger.debug(f"BM25 search returned {len(bm25_results)} results")
                        else:
                            vector_results = result
                            logger.debug(f"Vector search returned {len(vector_results)} results")
                    except Exception as e:
                        logger.error(f"Search task failed: {e}")
                        raise RuntimeError(f"Search execution failed: {e}") from e
        
        except Exception as e:
            logger.error(f"Parallel search execution failed: {e}")
            raise RuntimeError(f"Failed to execute parallel searches: {e}") from e
        
        # Combine results using HybridRanker
        try:
            combined_results = self.hybrid_ranker.combine_results(
                bm25_results=bm25_results,
                vector_results=vector_results,
                bm25_weight=self.config.bm25_weight,
                vector_weight=self.config.vector_weight
            )
            logger.debug(f"Combined results: {len(combined_results)} unique chunks")
        except Exception as e:
            logger.error(f"Failed to combine search results: {e}")
            raise RuntimeError(f"Failed to combine search results: {e}") from e
        
        # Apply enhanced ranking if configured
        if self.enhanced_ranker:
            logger.debug("Applying enhanced ranking with filtering and grouping")
            ranked_results = self.enhanced_ranker.rank_results(combined_results)
            logger.info(f"Enhanced ranking complete: {len(ranked_results['documents'])} documents")
            return ranked_results
        
        # Otherwise, limit to configured maximum results and return
        final_results = combined_results[:self.config.limit]
        logger.info(f"Returning {len(final_results)} search results")
        
        return final_results
