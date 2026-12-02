"""
Integration tests for the dense retrieval adapters.

DenseIndex.query and CrossEncoderReranker.rerank had 12 uncovered mutants each
after the mutation pass: no test exercised them, because both need real
embedding and cross-encoder models. These tests load the actual configured
models (bge-base-en-v1.5, bge-reranker-large), so they belong in the
integration tier with the Docling adapter tests, and run under
./check.sh --full before a run family.

What is asserted is the CONTRACT the rest of retrieval relies on, not model
quality: that query returns valid chunk indices best-first, that n_results and
top_k are clamped rather than passed through, and that rerank's max-over-query
aggregation and score overwriting behave as documented. The semantic
assertions use corpora where the right answer is unambiguous (one on-topic
chunk among off-topic ones), so a correctly wired adapter passes with any
competent model and a mis-wired one (wrong index mapping, wrong sort
direction) fails.
"""

from __future__ import annotations

import pytest

from llm_pipeline.stage1_extraction.chunking import Chunk

pytestmark = pytest.mark.integration


def _chunks(texts: list[str], first_index: int = 0) -> list[Chunk]:
    # Non-zero-based indices catch position/index conflation: a query result
    # that returns list positions instead of chunk indices only fails if the
    # two differ.
    return [Chunk(text=t, index=first_index + i) for i, t in enumerate(texts)]


CORPUS = [
    "The chef simmered the tomato sauce for three hours before serving.",
    "IPCA estimates latent factors from bond characteristics by alternating "
    "least squares, with K=5 factors in the benchmark specification.",
    "The football match ended in a two-two draw after extra time.",
    "Transaction costs are set to 19 basis points per unit of turnover.",
]
QUERY_FACTORS = "How many latent factors does the IPCA model use?"
QUERY_COSTS = "What transaction cost assumption is applied?"


@pytest.fixture(scope="module")
def dense_index():
    pytest.importorskip("chromadb")
    pytest.importorskip("sentence_transformers")
    from llm_pipeline.stage1_extraction.retrieval import DenseIndex
    return DenseIndex(_chunks(CORPUS, first_index=10))


class TestDenseIndexQuery:

    def test_returns_chunk_indices_not_list_positions(self, dense_index):
        result = dense_index.query(QUERY_FACTORS, n_results=4)
        assert set(result) == {10, 11, 12, 13}, (
            "query must return the indices carried on the Chunk objects; "
            "these chunks are indexed from 10, so a 0-based result means "
            "list positions leaked through"
        )

    def test_most_relevant_chunk_ranks_first(self, dense_index):
        assert dense_index.query(QUERY_FACTORS, n_results=4)[0] == 11
        assert dense_index.query(QUERY_COSTS, n_results=4)[0] == 13

    def test_n_results_is_respected(self, dense_index):
        assert len(dense_index.query(QUERY_FACTORS, n_results=2)) == 2

    def test_n_results_larger_than_corpus_is_clamped(self, dense_index):
        # Chroma raises if asked for more results than documents; the adapter
        # clamps instead, because callers size n_results from configuration,
        # not from the corpus.
        result = dense_index.query(QUERY_FACTORS, n_results=50)
        assert len(result) == len(CORPUS)

    def test_results_carry_no_duplicates(self, dense_index):
        result = dense_index.query(QUERY_FACTORS, n_results=4)
        assert len(result) == len(set(result))


@pytest.fixture(scope="module")
def reranker():
    pytest.importorskip("sentence_transformers")
    from llm_pipeline.stage1_extraction.retrieval import CrossEncoderReranker
    return CrossEncoderReranker()


class TestCrossEncoderRerank:

    def test_relevant_chunk_is_ranked_first(self, reranker):
        chunks = _chunks(CORPUS)
        top = reranker.rerank(chunks, [QUERY_FACTORS], top_k=2)
        assert top[0].index == 1

    def test_top_k_limits_the_result(self, reranker):
        assert len(reranker.rerank(_chunks(CORPUS), [QUERY_FACTORS], top_k=2)) == 2

    def test_top_k_larger_than_pool_is_clamped(self, reranker):
        assert len(reranker.rerank(_chunks(CORPUS), [QUERY_FACTORS], top_k=99)) == \
            len(CORPUS)

    def test_empty_candidate_pool_returns_empty(self, reranker):
        assert reranker.rerank([], [QUERY_FACTORS], top_k=5) == []

    def test_scores_are_written_back_and_descending(self, reranker):
        top = reranker.rerank(_chunks(CORPUS), [QUERY_FACTORS], top_k=4)
        scores = [c.rrf_score for c in top]
        assert scores == sorted(scores, reverse=True), (
            "rerank must return chunks in descending cross-encoder score; "
            "assemble_context orders the LLM context from this field"
        )
        assert scores[0] > scores[-1], (
            "an on-topic and an off-topic chunk scored identically; the "
            "cross-encoder score was probably not written back"
        )

    def test_max_aggregation_over_query_variants(self, reranker):
        """
        A chunk relevant to ONE of several query variants must beat a chunk
        relevant to none. Mean aggregation would dilute a single strong match
        across the variant count; max is what the docstring promises.
        """
        chunks = _chunks(CORPUS)
        variants = [
            "Completely unrelated question about gardening techniques.",
            QUERY_COSTS,
        ]
        top = reranker.rerank(chunks, variants, top_k=1)
        assert top[0].index == 3
