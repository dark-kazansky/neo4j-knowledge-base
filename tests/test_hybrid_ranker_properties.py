"""Property-based tests for HybridRanker.

These tests use Hypothesis to verify properties hold across many random inputs.

Run with: pytest tests/test_hybrid_ranker_properties.py -v
"""

import pytest
from hypothesis import given, strategies as st, settings, assume
from src.knowledge_base.hybrid_ranker import HybridRanker
from src.knowledge_base.models import SearchResult


# Strategy for generating valid chunk IDs
chunk_id_strategy = st.text(
    alphabet=st.characters(whitelist_categories=('Lu', 'Ll', 'Nd'), min_codepoint=ord('a'), max_codepoint=ord('z')),
    min_size=5,
    max_size=20
)

# Strategy for generating document names
document_name_strategy = st.text(
    alphabet=st.characters(whitelist_categories=('Lu', 'Ll', 'Nd'), min_codepoint=ord('a'), max_codepoint=ord('z')),
    min_size=3,
    max_size=30
).map(lambda s: f"{s}.txt")

# Strategy for generating chunk text
chunk_text_strategy = st.text(
    alphabet=st.characters(
        whitelist_categories=('Lu', 'Ll', 'Nd', 'Zs'),
        whitelist_characters='.,!?-\n'
    ),
    min_size=10,
    max_size=500
)

# Strategy for generating BM25 scores (typically positive floats)
bm25_score_strategy = st.floats(min_value=0.0, max_value=100.0, allow_nan=False, allow_infinity=False)

# Strategy for generating vector scores (typically in [0, 1] range for cosine similarity)
vector_score_strategy = st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False)

# Strategy for generating weights (must be non-negative)
weight_strategy = st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False)


def generate_search_result(chunk_id: str, doc_name: str, chunk_num: int, text: str, 
                          bm25_score=None, vector_score=None) -> SearchResult:
    """Helper to generate a SearchResult with given parameters."""
    return SearchResult(
        chunk_id=chunk_id,
        document_name=doc_name,
        chunk_number=chunk_num,
        text=text,
        score=0.0,  # Will be calculated by ranker
        bm25_score=bm25_score,
        vector_score=vector_score
    )


@st.composite
def search_result_list_strategy(draw, score_field='bm25_score'):
    """Generate a list of SearchResult objects with unique chunk IDs.
    
    Args:
        score_field: Either 'bm25_score' or 'vector_score' to populate
    """
    # Generate 0-20 results
    num_results = draw(st.integers(min_value=0, max_value=20))
    
    if num_results == 0:
        return []
    
    # Generate unique chunk IDs
    chunk_ids = draw(st.lists(
        chunk_id_strategy,
        min_size=num_results,
        max_size=num_results,
        unique=True
    ))
    
    results = []
    for i, chunk_id in enumerate(chunk_ids):
        doc_name = draw(document_name_strategy)
        chunk_num = draw(st.integers(min_value=1, max_value=100))
        text = draw(chunk_text_strategy)
        
        if score_field == 'bm25_score':
            score = draw(bm25_score_strategy)
            result = generate_search_result(chunk_id, doc_name, chunk_num, text, bm25_score=score)
        else:  # vector_score
            score = draw(vector_score_strategy)
            result = generate_search_result(chunk_id, doc_name, chunk_num, text, vector_score=score)
        
        results.append(result)
    
    return results


class TestHybridRankerProperties:
    """Property-based tests for HybridRanker."""

    @given(
        bm25_results=search_result_list_strategy(score_field='bm25_score'),
        vector_results=search_result_list_strategy(score_field='vector_score'),
        bm25_weight=weight_strategy,
        vector_weight=weight_strategy
    )
    @settings(max_examples=100, deadline=None)
    def test_result_ordering_invariant(
        self,
        bm25_results,
        vector_results,
        bm25_weight,
        vector_weight
    ):
        """Property 7: Result Ordering Invariant
        
        **Validates: Requirements 7.5**
        
        For any search query returning multiple results, the results should be 
        ordered by descending combined relevance score (no result should have a 
        higher score than a result appearing before it).
        
        This property test verifies that the HybridRanker always returns results
        in descending order by combined score, regardless of:
        - The number of results from each source
        - The distribution of scores
        - The weights applied to each source
        - Whether chunks appear in one or both result sets
        """
        ranker = HybridRanker()
        
        # Combine results using the ranker
        combined = ranker.combine_results(
            bm25_results,
            vector_results,
            bm25_weight,
            vector_weight
        )
        
        # Property: Results must be in descending order by score
        # For all i in [0, len-1), combined[i].score >= combined[i+1].score
        for i in range(len(combined) - 1):
            current_score = combined[i].score
            next_score = combined[i + 1].score
            
            assert current_score >= next_score, \
                f"Result ordering violated at position {i}: " \
                f"score[{i}]={current_score:.6f} < score[{i+1}]={next_score:.6f}. " \
                f"Results should be in descending order."
        
        # Additional verification: All scores should be non-negative
        # (since we normalize to [0,1] and use non-negative weights)
        for i, result in enumerate(combined):
            assert result.score >= 0.0, \
                f"Result {i} has negative score {result.score}, expected non-negative"
        
        # Verify that all results have valid scores (not NaN or infinity)
        for i, result in enumerate(combined):
            assert not (result.score != result.score), \
                f"Result {i} has NaN score"
            assert result.score != float('inf') and result.score != float('-inf'), \
                f"Result {i} has infinite score {result.score}"

    @given(
        bm25_results=search_result_list_strategy(score_field='bm25_score'),
        vector_results=search_result_list_strategy(score_field='vector_score'),
        bm25_weight=weight_strategy,
        vector_weight=weight_strategy
    )
    @settings(max_examples=100, deadline=None)
    def test_result_uniqueness(
        self,
        bm25_results,
        vector_results,
        bm25_weight,
        vector_weight
    ):
        """Verify that combined results contain unique chunk IDs.
        
        This is an additional property that ensures the ranker doesn't
        duplicate chunks in the output.
        """
        ranker = HybridRanker()
        
        combined = ranker.combine_results(
            bm25_results,
            vector_results,
            bm25_weight,
            vector_weight
        )
        
        # Extract all chunk IDs
        chunk_ids = [result.chunk_id for result in combined]
        
        # Verify uniqueness
        assert len(chunk_ids) == len(set(chunk_ids)), \
            f"Combined results contain duplicate chunk IDs: {chunk_ids}"

    @given(
        bm25_results=search_result_list_strategy(score_field='bm25_score'),
        vector_results=search_result_list_strategy(score_field='vector_score'),
        bm25_weight=weight_strategy,
        vector_weight=weight_strategy
    )
    @settings(max_examples=100, deadline=None)
    def test_result_completeness(
        self,
        bm25_results,
        vector_results,
        bm25_weight,
        vector_weight
    ):
        """Verify that all input chunks appear in the output.
        
        This ensures the ranker doesn't lose any results during combination.
        """
        ranker = HybridRanker()
        
        combined = ranker.combine_results(
            bm25_results,
            vector_results,
            bm25_weight,
            vector_weight
        )
        
        # Collect all unique chunk IDs from inputs
        input_chunk_ids = set()
        for result in bm25_results:
            input_chunk_ids.add(result.chunk_id)
        for result in vector_results:
            input_chunk_ids.add(result.chunk_id)
        
        # Collect all chunk IDs from output
        output_chunk_ids = set(result.chunk_id for result in combined)
        
        # Verify all input chunks are in output
        assert input_chunk_ids == output_chunk_ids, \
            f"Missing chunks in output. Input: {input_chunk_ids}, Output: {output_chunk_ids}"

    @given(
        results=search_result_list_strategy(score_field='bm25_score')
    )
    @settings(max_examples=100, deadline=None)
    def test_single_source_ordering(self, results):
        """Verify ordering when only one source has results.
        
        This tests the edge case where only BM25 or only vector results exist.
        """
        ranker = HybridRanker()
        
        # Test with only BM25 results
        combined = ranker.combine_results(results, [], 1.0, 0.0)
        
        # Verify ordering
        for i in range(len(combined) - 1):
            assert combined[i].score >= combined[i + 1].score, \
                f"Single-source ordering violated at position {i}"
        
        # Test with only vector results
        # Convert BM25 scores to vector scores
        vector_results = [
            SearchResult(
                chunk_id=r.chunk_id,
                document_name=r.document_name,
                chunk_number=r.chunk_number,
                text=r.text,
                score=0.0,
                vector_score=r.bm25_score / 100.0 if r.bm25_score else 0.5  # Normalize to [0,1]
            )
            for r in results
        ]
        
        combined = ranker.combine_results([], vector_results, 0.0, 1.0)
        
        # Verify ordering
        for i in range(len(combined) - 1):
            assert combined[i].score >= combined[i + 1].score, \
                f"Single-source ordering violated at position {i}"
