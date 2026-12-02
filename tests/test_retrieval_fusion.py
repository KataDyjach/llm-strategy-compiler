"""
Reciprocal Rank Fusion arithmetic.

The fusion decides which passages reach the model, so it decides what can be
extracted at all: a chunk that does not survive fusion cannot be cited, cannot
be verified, and cannot supply a value.  The arithmetic is a separate function
so that it can be tested without either retriever.

fuse_rrf takes rank dictionaries and returns scores.  No index, no embeddings,
no network.

Run with: pytest tests/test_retrieval_fusion.py -v
"""

from __future__ import annotations

import pytest

from llm_pipeline.stage1_extraction.chunking import Chunk
from llm_pipeline.stage1_extraction.retrieval import (
    RRF_K,
    apply_footnote_weight,
    fuse_rrf,
)


def _ranking(sparse: list[int], dense: list[int]):
    """Build one (sparse, dense) ranking pair from ordered chunk-index lists."""
    return ({idx: r for r, idx in enumerate(sparse)},
            {idx: r for r, idx in enumerate(dense)})


class TestFusionArithmetic:

    def test_single_query_single_agreement(self):
        # Chunk 0 ranked first by both retrievers.
        scores = fuse_rrf([_ranking([0, 1], [0, 1])], n_chunks=2, rrf_k=60)
        assert scores[0] == pytest.approx(2 / 60)
        assert scores[1] == pytest.approx(2 / 61)

    def test_absent_chunk_receives_worst_rank(self):
        """
        A chunk missing from a ranking is scored at rank = n, the worst that
        retriever could have assigned.  Treating absence as a missing term
        instead would let a chunk seen by one retriever outrank one seen by
        both.
        """
        n = 5
        scores = fuse_rrf([_ranking([0], [])], n_chunks=n, rrf_k=60)
        # chunk 0: sparse rank 0, dense absent -> rank n
        assert scores[0] == pytest.approx(1 / 60 + 1 / (60 + n))
        # chunk 4: absent from both
        assert scores[4] == pytest.approx(2 / (60 + n))

    def test_scores_accumulate_across_queries(self):
        one = fuse_rrf([_ranking([0, 1], [0, 1])], n_chunks=2, rrf_k=60)
        three = fuse_rrf([_ranking([0, 1], [0, 1])] * 3, n_chunks=2, rrf_k=60)
        assert three[0] == pytest.approx(3 * one[0])

    def test_agreement_across_retrievers_beats_one_strong_rank(self):
        """
        The property RRF is chosen for: a chunk ranked moderately by BOTH
        retrievers outranks one ranked first by a single retriever and last by
        the other.  This is what makes hybrid retrieval more than a union.
        """
        n = 20
        # chunk 0: first by sparse, absent from dense
        # chunk 1: second by both
        scores = fuse_rrf([_ranking([0, 1], [1])], n_chunks=n, rrf_k=60)
        assert scores[1] > scores[0]

    def test_smoothing_constant_flattens_top_ranks(self):
        rankings = [_ranking(list(range(10)), list(range(10)))]
        small_k = fuse_rrf(rankings, n_chunks=10, rrf_k=1)
        large_k = fuse_rrf(rankings, n_chunks=10, rrf_k=60)
        # Ratio between rank 0 and rank 1 is closer to 1 for larger k.
        assert (large_k[0] / large_k[1]) < (small_k[0] / small_k[1])

    def test_default_k_is_the_standard_sixty(self):
        assert RRF_K == 60

    def test_every_chunk_receives_a_score(self):
        scores = fuse_rrf([_ranking([2], [1])], n_chunks=6, rrf_k=60)
        assert set(scores) == set(range(6))

    def test_empty_ranking_list_scores_nothing(self):
        assert fuse_rrf([], n_chunks=4, rrf_k=60) == {}

    def test_ordering_is_deterministic(self):
        rankings = [_ranking([3, 1, 0, 2], [1, 3, 2, 0])]
        a = fuse_rrf(rankings, n_chunks=4, rrf_k=60)
        b = fuse_rrf(rankings, n_chunks=4, rrf_k=60)
        assert sorted(a, key=a.get, reverse=True) == sorted(b, key=b.get, reverse=True)


class TestFootnoteDemotion:

    def _chunks(self):
        return [
            Chunk(text="body", index=0, chunk_type="text", doc_item_type="text"),
            Chunk(text="note", index=1, chunk_type="footnote", doc_item_type="footnote"),
        ]

    def test_weight_of_one_is_a_no_op(self):
        scores = {0: 1.0, 1: 1.0}
        assert apply_footnote_weight(scores, self._chunks(), 1.0) == scores

    def test_footnote_is_demoted(self):
        out = apply_footnote_weight({0: 1.0, 1: 1.0}, self._chunks(), 0.5)
        assert out[0] == 1.0
        assert out[1] == 0.5

    def test_demotion_can_reorder(self):
        """The point of the mechanism: a footnote does not outrank body prose,
        for scalar metadata fields."""
        out = apply_footnote_weight({0: 0.9, 1: 1.0}, self._chunks(), 0.5)
        assert out[0] > out[1]

    def test_input_is_not_mutated(self):
        original = {0: 1.0, 1: 1.0}
        apply_footnote_weight(original, self._chunks(), 0.5)
        assert original == {0: 1.0, 1: 1.0}

    def test_demotion_is_scoped_to_footnotes(self):
        chunks = [
            Chunk(text="t", index=0, chunk_type="table", doc_item_type="table"),
            Chunk(text="c", index=1, chunk_type="caption", doc_item_type="caption"),
        ]
        out = apply_footnote_weight({0: 1.0, 1: 1.0}, chunks, 0.5)
        assert out == {0: 1.0, 1: 1.0}
