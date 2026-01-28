"""Hybrid ranking using Reciprocal Rank Fusion (RRF)."""

from typing import List, Dict
from .models import SearchResult


class HybridRanker:
    """Combines and ranks results from BM25 and vector search using RRF."""

    def __init__(self, k: int = 60):
        """Initialize HybridRanker with RRF constant.
        
        Args:
            k: RRF constant (default 60, commonly used value)
               Higher k gives less weight to top-ranked items
        """
        self.k = k

    def combine_results(
        self,
        bm25_results: List[SearchResult],
        vector_results: List[SearchResult],
        bm25_weight: float = 1.0,
        vector_weight: float = 1.0
    ) -> List[SearchResult]:
        """Combine BM25 and vector search results using Reciprocal Rank Fusion (RRF).
        
        RRF Formula: RRF_score(d) = Σ 1 / (k + rank(d))
        
        This method:
        1. Assigns ranks to results from each search method (1-based)
        2. Computes RRF score for each chunk: 1/(k+rank_bm25) + 1/(k+rank_vector)
        3. Sorts by RRF score in descending order
        
        Args:
            bm25_results: Results from BM25 search (already sorted by relevance)
            vector_results: Results from vector search (already sorted by relevance)
            bm25_weight: Weight multiplier for BM25 ranks (default 1.0)
            vector_weight: Weight multiplier for vector ranks (default 1.0)
            
        Returns:
            List of SearchResult objects sorted by RRF score descending
            
        Note:
            - RRF is rank-based, not score-based (avoids normalization issues)
            - Works well even when one result set is empty
            - Chunks appearing in both sets get higher RRF scores
            - Original scores (bm25_score, vector_score) are preserved
        """
        # Create rank maps for each search method
        bm25_ranks = self._create_rank_map(bm25_results)
        vector_ranks = self._create_rank_map(vector_results)
        
        # Get all unique chunk IDs
        all_chunk_ids = set(bm25_ranks.keys()) | set(vector_ranks.keys())
        
        # Create a map to store results by chunk_id
        chunk_map: Dict[str, SearchResult] = {}
        
        # Build chunk map from BM25 results
        for result in bm25_results:
            chunk_map[result.chunk_id] = SearchResult(
                chunk_id=result.chunk_id,
                document_name=result.document_name,
                chunk_number=result.chunk_number,
                text=result.text,
                score=0.0,  # Will be computed below
                bm25_score=result.bm25_score,
                vector_score=None,
                document_id=result.document_id
            )
        
        # Add/update with vector results
        for result in vector_results:
            if result.chunk_id in chunk_map:
                # Update existing entry with vector score
                chunk_map[result.chunk_id].vector_score = result.vector_score
            else:
                # Create new entry for vector-only result
                chunk_map[result.chunk_id] = SearchResult(
                    chunk_id=result.chunk_id,
                    document_name=result.document_name,
                    chunk_number=result.chunk_number,
                    text=result.text,
                    score=0.0,  # Will be computed below
                    bm25_score=None,
                    vector_score=result.vector_score,
                    document_id=result.document_id
                )
        
        # Compute RRF scores for all chunks
        for chunk_id in all_chunk_ids:
            rrf_score = 0.0
            
            # Add BM25 contribution
            if chunk_id in bm25_ranks:
                rank = bm25_ranks[chunk_id]
                rrf_score += bm25_weight * (1.0 / (self.k + rank))
            
            # Add vector contribution
            if chunk_id in vector_ranks:
                rank = vector_ranks[chunk_id]
                rrf_score += vector_weight * (1.0 / (self.k + rank))
            
            # Compute RRF scores for all chunks and scale by 100 for better display
            # This makes scores range from ~0.1 to ~3.0 instead of 0.001 to 0.03
            rrf_score = rrf_score * 100
            
            # Update the score
            chunk_map[chunk_id].score = rrf_score
        
        # Convert to list and sort by RRF score descending
        combined_results = list(chunk_map.values())
        combined_results.sort(key=lambda x: x.score, reverse=True)
        
        return combined_results

    def _create_rank_map(self, results: List[SearchResult]) -> Dict[str, int]:
        """Create a mapping from chunk_id to rank (1-based).
        
        Args:
            results: List of search results (assumed to be sorted by relevance)
            
        Returns:
            Dictionary mapping chunk_id to rank (1 = best, 2 = second best, etc.)
        """
        rank_map = {}
        for rank, result in enumerate(results, start=1):
            rank_map[result.chunk_id] = rank
        return rank_map
