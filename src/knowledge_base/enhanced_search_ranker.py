"""Enhanced search ranking with score filtering, document grouping, and ranking."""

from typing import List, Dict, Tuple
import logging

from .models import SearchResult

logger = logging.getLogger(__name__)


class EnhancedSearchRanker:
    """Filter, group, and rank search results by document with score thresholds."""

    def __init__(self, score_threshold: float = 0.5):
        """Initialize ranker with score threshold.
        
        Args:
            score_threshold: Minimum score for inclusion (0.0 to 1.0)
        """
        self.score_threshold = score_threshold
        logger.info(f"Initialized EnhancedSearchRanker with threshold={score_threshold}")

    def filter_by_threshold(self, results: List[SearchResult]) -> List[SearchResult]:
        """Remove results below score threshold.
        
        Args:
            results: List of search results with 'score' field
            
        Returns:
            Filtered list of results with scores >= threshold
            
        Note:
            - Results with invalid/null scores are excluded
            - Logs warning for invalid scores
        """
        filtered_results = []
        
        for result in results:
            # Handle invalid/null scores
            if result.score is None:
                logger.warning(f"Chunk {result.chunk_id} has null score, excluding from results")
                continue
            
            # Filter by threshold
            if result.score >= self.score_threshold:
                filtered_results.append(result)
        
        logger.debug(f"Filtered {len(results)} results to {len(filtered_results)} above threshold {self.score_threshold}")
        return filtered_results

    def group_by_document(self, results: List[SearchResult]) -> Dict[str, List[SearchResult]]:
        """Group chunks by parent document.
        
        Args:
            results: List of chunk results with 'document_id' field
            
        Returns:
            Dictionary mapping document_id to list of chunks
            
        Note:
            - Chunks without document_id are excluded and logged as warnings
        """
        grouped: Dict[str, List[SearchResult]] = {}
        
        for result in results:
            # Handle missing document_id
            if result.document_id is None:
                logger.warning(f"Chunk {result.chunk_id} has no document_id, excluding from grouping")
                continue
            
            # Group by document_id
            if result.document_id not in grouped:
                grouped[result.document_id] = []
            grouped[result.document_id].append(result)
        
        logger.debug(f"Grouped {len(results)} chunks into {len(grouped)} documents")
        return grouped

    def compute_document_scores(self, grouped_results: Dict[str, List[SearchResult]]) -> Dict[str, float]:
        """Compute aggregated score for each document.
        
        Args:
            grouped_results: Dictionary from group_by_document()
            
        Returns:
            Dictionary mapping document_id to aggregated score (max of chunk scores)
            
        Note:
            - Uses max() of all chunk scores within each document
            - Documents with no valid chunks are excluded
        """
        doc_scores: Dict[str, float] = {}
        
        for doc_id, chunks in grouped_results.items():
            if not chunks:
                continue
            
            # Compute max score for this document
            max_score = max(chunk.score for chunk in chunks if chunk.score is not None)
            doc_scores[doc_id] = max_score
        
        logger.debug(f"Computed scores for {len(doc_scores)} documents")
        return doc_scores

    def sort_documents(self, doc_scores: Dict[str, float]) -> List[Tuple[str, float]]:
        """Sort documents by aggregated score descending.
        
        Args:
            doc_scores: Dictionary from compute_document_scores()
            
        Returns:
            List of (document_id, score) tuples sorted by score descending
        """
        sorted_docs = sorted(doc_scores.items(), key=lambda x: x[1], reverse=True)
        logger.debug(f"Sorted {len(sorted_docs)} documents by score")
        return sorted_docs

    def sort_chunks_within_document(self, chunks: List[SearchResult]) -> List[SearchResult]:
        """Sort chunks by individual score descending.
        
        Args:
            chunks: List of chunk results
            
        Returns:
            Sorted list of chunks by score descending
        """
        sorted_chunks = sorted(chunks, key=lambda x: x.score if x.score is not None else 0.0, reverse=True)
        return sorted_chunks

    def rank_results(self, results: List[SearchResult]) -> Dict:
        """Apply full ranking pipeline.
        
        This method:
        1. Filters results by score threshold
        2. Groups chunks by document
        3. Computes aggregated document scores
        4. Sorts documents by score
        5. Sorts chunks within each document
        6. Excludes documents where all chunks are below threshold
        
        Args:
            results: Raw search results
            
        Returns:
            Dictionary with:
            - 'documents': List of document summaries with aggregated scores
              Each document summary contains:
              - 'doc_id': Document ID
              - 'filename': Document name
              - 'aggregated_score': Max score from chunks
              - 'chunk_count': Number of chunks in this document
            - 'chunks_by_doc': Dictionary mapping doc_id to sorted chunks
        """
        logger.info(f"Ranking {len(results)} search results")
        
        # Step 1: Filter by threshold
        filtered_results = self.filter_by_threshold(results)
        
        if not filtered_results:
            logger.info("No results above threshold, returning empty result")
            return {
                'documents': [],
                'chunks_by_doc': {}
            }
        
        # Step 2: Group by document
        grouped_results = self.group_by_document(filtered_results)
        
        # Step 3: Compute document scores
        doc_scores = self.compute_document_scores(grouped_results)
        
        # Step 4: Sort documents by score
        sorted_docs = self.sort_documents(doc_scores)
        
        # Step 5: Sort chunks within each document and build result structure
        documents = []
        chunks_by_doc = {}
        
        for doc_id, aggregated_score in sorted_docs:
            chunks = grouped_results[doc_id]
            sorted_chunks = self.sort_chunks_within_document(chunks)
            
            # Build document summary
            document_summary = {
                'doc_id': doc_id,
                'filename': sorted_chunks[0].document_name if sorted_chunks else '',
                'aggregated_score': aggregated_score,
                'chunk_count': len(sorted_chunks)
            }
            documents.append(document_summary)
            
            # Store sorted chunks
            chunks_by_doc[doc_id] = sorted_chunks
        
        logger.info(f"Ranked results: {len(documents)} documents with {len(filtered_results)} total chunks")
        
        return {
            'documents': documents,
            'chunks_by_doc': chunks_by_doc
        }
