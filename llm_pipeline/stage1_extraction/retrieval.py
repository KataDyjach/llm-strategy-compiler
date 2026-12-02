"""
retrieval.py — Retrieval layer: BM25, dense (Chroma + sentence-transformers), reciprocal
rank fusion, cross-encoder reranking, caption-targeted table retrieval,
field-level fallback retrieval, and the unconditional evidence sweep.
"""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Optional

from llm_pipeline.stage1_extraction.queries import (
    FIELD_FALLBACK_QUERIES,
    _FOOTNOTE_WEIGHT_SCALAR,
    _SCALAR_METADATA_FIELDS,
)
from llm_pipeline.stage1_extraction.chunking import (
    Chunk,
    merge_adjacent_same_section,
)
from llm_pipeline.stage1_extraction.provenance import (
    ProvenanceTracker,
)


TOP_K_PER_QUERY = 10   # chunks selected per section after RRF fusion


RRF_K = 60              # RRF smoothing constant (standard default)


DENSE_MODEL = "BAAI/bge-base-en-v1.5"   # local embedding model, no API key needed


DENSE_CANDIDATES = TOP_K_PER_QUERY * 4  # candidates fetched from each retriever per query


RERANKER_MODEL = "BAAI/bge-reranker-large"  # cross-encoder; scores (query, passage) jointly


RERANKER_CANDIDATES = TOP_K_PER_QUERY * 3   # RRF fetches this many; reranker selects top_k


CAPTION_TARGETED_SECTIONS: set[str] = {
    "characteristic_specification",  # targets the appendix characteristic table (full list)
    "data_specification",            # targets data-sample / universe tables
}


CAPTION_BODY_WINDOW = 50   # max chunks to associate with a caption


TOP_CAPTIONS_PER_QUERY = 2  # top-scoring captions retrieved per query variant


def build_bm25_index(chunks: list[Chunk]):
    """
    Build a BM25Okapi index over the chunk corpus.
    Returns the BM25 object (used in retrieve_chunks and retrieve_chunks_hybrid).
    """
    try:
        from rank_bm25 import BM25Okapi
    except ImportError as exc:
        # The original exception is chained rather than discarded. An import
        # failure here has at least two causes and the handler cannot tell them
        # apart: the package may be absent, or a TRANSITIVE dependency of it
        # (numpy, for one) may have failed to load. Asserting the first cause
        # unconditionally produces a diagnostic that is confidently wrong in the
        # second case, which sends a reader to reinstall a package that is
        # already present.
        raise ImportError(
            f"BM25 index cannot be built: importing rank_bm25 failed ({exc}). "
            "If the package is genuinely absent, install it with "
            "'pip install rank-bm25'. If it is present, read the chained cause "
            "above: the failure is in one of its dependencies, not in it."
        ) from exc

    tokenised = [_tokenise(c.text) for c in chunks]
    return BM25Okapi(tokenised)


def retrieve_chunks(
    bm25,
    chunks: list[Chunk],
    queries: list[str],
    top_k: int = TOP_K_PER_QUERY,
) -> list[Chunk]:
    """
    Multi-query BM25-only retrieval (retained for ablation baseline).

    For each of the three query variants, retrieves top_k chunks.
    Results are pooled, deduplicated by chunk index, and sorted by
    document order.

    Parameters
    ----------
    bm25   : BM25Okapi index built from the full chunk corpus.
    chunks : Full chunk list (same order as used to build the index).
    queries: Three query variants for a single schema section.
    top_k  : Number of chunks retrieved per query variant.

    Returns
    -------
    Deduplicated list of retrieved Chunks, sorted by document position.
    """
    seen: set[int] = set()
    retrieved: list[Chunk] = []

    for query in queries:
        tokens = _tokenise(query)
        scores = bm25.get_scores(tokens)
        top_indices = scores.argsort()[-top_k:][::-1]
        for idx in top_indices:
            if idx not in seen:
                seen.add(idx)
                retrieved.append(chunks[idx])

    # Sort by document order so the LLM sees narrative flow
    retrieved.sort(key=lambda c: c.index)
    return retrieved


def _tokenise(text: str) -> list[str]:
    """Lowercase word tokenisation, removing punctuation noise."""
    return re.findall(r"[a-z0-9]+", text.lower())


class DenseIndex:
    """
    In-memory Chroma vector store backed by BAAI/bge-base-en-v1.5 embeddings.

    All chunks are encoded once at index-build time; queries are encoded
    on the fly. The model runs locally — no API key required.

    Cosine similarity is used (Chroma metric="cosine"); Chroma returns
    results sorted by distance ascending (0 = identical), so the first
    result is the most semantically similar.
    """

    def __init__(self, chunks: list[Chunk], model_name: str = DENSE_MODEL) -> None:
        try:
            import chromadb
            from sentence_transformers import SentenceTransformer
        except ImportError:
            raise ImportError(
                "chromadb and sentence-transformers are required for dense retrieval.\n"
                "Install with: pip install chromadb sentence-transformers"
            )

        print(f"      Loading embedding model: {model_name}")
        self._model = SentenceTransformer(model_name)
        self._chunks = chunks
        self._n = len(chunks)

        # In-memory Chroma client (ephemeral, no persistence needed)
        client = chromadb.Client()
        self._collection = client.create_collection(
            name="chunks",
            metadata={"hnsw:space": "cosine"},
        )

        # Encode all chunks in one batch (efficient)
        texts = [c.text for c in chunks]
        print(f"      Encoding {self._n} chunks with {model_name}...")
        embeddings = self._model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
            batch_size=64,
        )

        self._collection.add(
            documents=texts,
            embeddings=embeddings.tolist(),
            ids=[str(c.index) for c in chunks],
        )
        print(f"      Dense index built ({self._n} vectors).")

    def query(self, query_text: str, n_results: int) -> list[int]:
        """
        Return chunk indices ordered by semantic similarity (best first).

        Parameters
        ----------
        query_text : The query string.
        n_results  : Number of candidates to return.

        Returns
        -------
        List of chunk indices (into the original chunks list), best first.
        """
        n_results = min(n_results, self._n)
        q_emb = self._model.encode(
            [query_text],
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        results = self._collection.query(
            query_embeddings=q_emb.tolist(),
            n_results=n_results,
            include=[],
        )
        # results["ids"] is a list-of-lists (one list per query)
        return [int(id_) for id_ in results["ids"][0]]


def build_dense_index(chunks: list[Chunk], model_name: str = DENSE_MODEL) -> DenseIndex:
    """Build and return a DenseIndex over the chunk corpus."""
    return DenseIndex(chunks, model_name=model_name)


class CrossEncoderReranker:
    """
    Cross-encoder reranker using BAAI/bge-reranker-large.

    Bi-encoders (used in RRF dense retrieval) encode queries and passages
    independently; relevance is approximated by cosine similarity in embedding
    space. Cross-encoders attend to the full (query, passage) pair jointly,
    capturing fine-grained lexical and semantic interactions that bi-encoders
    miss. This makes cross-encoders more accurate rankers at the cost of higher
    latency — they cannot pre-encode passages, so inference scales with the
    number of (query, passage) pairs at query time.

    Placement: after RRF fusion, before LLM context injection. RRF supplies a
    candidate pool (RERANKER_CANDIDATES chunks); the reranker selects the
    final top_k by cross-encoder score rather than by RRF rank.

    Multi-query aggregation: each chunk is scored against every query variant;
    the maximum score across queries is used as the chunk's final relevance
    score. Max (rather than mean) is appropriate because a chunk need only be
    highly relevant to one query variant to warrant inclusion.
    """

    def __init__(self, model_name: str = RERANKER_MODEL) -> None:
        try:
            from sentence_transformers import CrossEncoder
        except ImportError:
            raise ImportError(
                "sentence-transformers is required for cross-encoder reranking.\n"
                "Install with: pip install sentence-transformers"
            )
        print(f"      Loading reranker: {model_name}")
        # max_length=512: bge-reranker-large's effective context window.
        # Merged table chunks may exceed this; the cross-encoder truncates
        # at 512 tokens for scoring only — the full text is still passed to
        # the LLM via assemble_context (which uses MAX_CHUNK_CHARS=2000).
        self._model = CrossEncoder(model_name, max_length=512)
        print("      Reranker loaded.")

    def rerank(
        self,
        chunks: list[Chunk],
        queries: list[str],
        top_k: int,
    ) -> list[Chunk]:
        """
        Re-rank candidate chunks by cross-encoder relevance to the queries.

        Parameters
        ----------
        chunks  : Candidate chunks from RRF (up to RERANKER_CANDIDATES).
        queries : Query variants for the target schema section.
        top_k   : Number of chunks to return after reranking.

        Returns
        -------
        Top-k Chunks sorted by descending cross-encoder score.
        The rrf_score field is overwritten with the cross-encoder score so
        downstream ordering (assemble_context) uses the reranker's ranking.
        """
        if not chunks:
            return chunks
        top_k = min(top_k, len(chunks))

        # Score all (query, chunk) pairs; aggregate by max over query variants
        chunk_scores: list[float] = [-float("inf")] * len(chunks)
        for query in queries:
            pairs = [[query, c.text] for c in chunks]
            scores = self._model.predict(pairs, show_progress_bar=False)
            for i, score in enumerate(scores):
                if float(score) > chunk_scores[i]:
                    chunk_scores[i] = float(score)

        # Select top_k by descending cross-encoder score
        ranked_indices = sorted(
            range(len(chunks)),
            key=lambda i: chunk_scores[i],
            reverse=True,
        )[:top_k]

        result: list[Chunk] = []
        for i in ranked_indices:
            c = chunks[i]
            c.rrf_score = chunk_scores[i]  # overwrite with reranker score
            result.append(c)
        return result


def build_reranker(model_name: str = RERANKER_MODEL) -> CrossEncoderReranker:
    """Build and return a CrossEncoderReranker."""
    return CrossEncoderReranker(model_name=model_name)


def fuse_rrf(
    rankings: list[tuple[dict[int, int], dict[int, int]]],
    n_chunks: int,
    rrf_k: int = RRF_K,
) -> dict[int, float]:
    """
    Reciprocal Rank Fusion over per-query (sparse, dense) rankings.

        score_i = sum over queries of  1/(k + rank_sparse_i) + 1/(k + rank_dense_i)

    A chunk absent from a ranking receives rank = n_chunks, the worst rank that
    retriever could have assigned, so absence is penalised consistently rather
    than treated as a missing term.

    The smoothing constant k flattens the contribution of top ranks: with k=60
    the difference between rank 0 and rank 1 is small, so a chunk must rank well
    under BOTH retrievers to accumulate a high score.  That is the property RRF
    is chosen for, and it is why k must not be tuned casually.

    Pure arithmetic over rank dictionaries: no BM25 index, no embeddings, no
    Chroma.  Extracted from retrieve_chunks_hybrid so the fusion can be tested
    without either retriever, which is where the ranking behaviour actually
    lives.
    """
    scores: dict[int, float] = defaultdict(float)
    for sparse_rank, dense_rank in rankings:
        for idx in range(n_chunks):
            sr = sparse_rank.get(idx, n_chunks)
            dr = dense_rank.get(idx, n_chunks)
            scores[idx] += 1.0 / (rrf_k + sr) + 1.0 / (rrf_k + dr)
    return dict(scores)


def apply_footnote_weight(
    scores: dict[int, float],
    chunks: list[Chunk],
    footnote_weight: float,
) -> dict[int, float]:
    """
    Demote footnote chunks after fusion.

    Footnotes often restate a value that body prose states with more context,
    and for a single-valued scalar field the body statement is the more
    authoritative source.  Applied AFTER fusion rather than inside it, so the
    demotion is a separable, inspectable step rather than a hidden term in the
    ranking arithmetic.

    Deliberately scoped: the caller passes footnote_weight < 1.0 only for scalar
    metadata fields.  It is 1.0 (no adjustment) elsewhere, because for
    characteristic definitions a footnote may be the only place a window is
    stated.
    """
    if footnote_weight == 1.0:
        return scores
    out = dict(scores)
    for idx, chunk in enumerate(chunks):
        et = (chunk.doc_item_type or chunk.chunk_type or "").lower()
        if "footnote" in et and idx in out:
            out[idx] *= footnote_weight
    return out


def retrieve_chunks_hybrid(
    bm25,
    dense_index: DenseIndex,
    chunks: list[Chunk],
    queries: list[str],
    top_k: int = TOP_K_PER_QUERY,
    rrf_k: int = RRF_K,
    n_candidates: int = DENSE_CANDIDATES,
    footnote_weight: float = 1.0,
) -> list[Chunk]:
    """
    Hybrid Reciprocal Rank Fusion (RRF) retrieval.

    For each query variant:
      1. BM25 sparse retrieval: score all n chunks, derive full ranking.
      2. Dense semantic retrieval: fetch top n_candidates from Chroma.
         Chunks not in the top n_candidates receive a default rank of n
         (worst possible rank for that retriever).
      3. RRF fusion: combined_score_i = 1/(rrf_k + rank_bm25_i)
                                       + 1/(rrf_k + rank_dense_i)

    RRF scores are accumulated across all query variants; the top_k chunks
    with the highest total RRF score are returned, sorted by document order
    to preserve narrative context for the LLM.

    Parameters
    ----------
    bm25           : BM25Okapi index built from the full chunk corpus.
    dense_index    : DenseIndex instance (Chroma + sentence-transformers).
    chunks         : Full chunk list (same order as used to build both indices).
    queries        : Three query variants for a single schema section.
    top_k          : Number of chunks to return after fusion.
    rrf_k          : RRF smoothing constant (default 60).
    n_candidates   : Number of candidates fetched from the dense retriever
                     per query; chunks outside this set receive rank = n.
    footnote_weight: Multiplicative weight applied to footnote chunks after
                     RRF fusion. Values < 1.0 demote footnotes relative to
                     body prose. For scalar metadata fields (dates, scalar
                     numeric parameters) body prose is the more authoritative
                     source; use footnote_weight=0.5 for those fields.
                     Default 1.0 (no adjustment — standard behaviour).

    Returns
    -------
    Deduplicated list of top_k Chunks, sorted by document position.
    """
    n = len(chunks)
    rankings: list[tuple[dict[int, int], dict[int, int]]] = []

    for query in queries:
        # --- BM25: rank all chunks (highest score = rank 0) ---
        tokens = _tokenise(query)
        bm25_raw = bm25.get_scores(tokens)
        # argsort ascending; reverse → best first
        bm25_order = bm25_raw.argsort()[::-1]
        bm25_rank = {int(idx): r for r, idx in enumerate(bm25_order)}

        # --- Dense: fetch top n_candidates; unranked chunks get rank = n ---
        dense_hits = dense_index.query(query, n_results=n_candidates)
        dense_rank: dict[int, int] = {chunk_idx: r for r, chunk_idx in enumerate(dense_hits)}

        rankings.append((bm25_rank, dense_rank))

    rrf_scores = fuse_rrf(rankings, n, rrf_k=rrf_k)
    rrf_scores = apply_footnote_weight(rrf_scores, chunks, footnote_weight)

    # Select top_k by accumulated RRF score.
    top_indices = sorted(rrf_scores, key=lambda i: rrf_scores[i], reverse=True)[:top_k]

    # Assign RRF scores to selected chunks so they survive merge_adjacent_same_section.
    # _collapse takes max(rrf_score) of merged constituents, so after merging
    # we can still sort the merged groups by relevance.
    for idx in top_indices:
        chunks[idx].rrf_score = rrf_scores[idx]

    # merge_adjacent_same_section sorts by document index internally (needed for
    # adjacency detection), then propagates max rrf_score to the merged chunk.
    merged = merge_adjacent_same_section([chunks[i] for i in top_indices])

    # Sort merged groups by descending RRF score for context injection.
    # This addresses lost-in-the-middle bias: LLMs attend more strongly to
    # passages at the start of the context window, so the most relevant
    # retrieved content should appear first.  Document-order injection (the
    # previous default) placed the highest-scoring chunks at random positions.
    merged.sort(key=lambda c: c.rrf_score, reverse=True)
    return merged


def retrieve_chunks_dense(
    dense_index: DenseIndex,
    chunks: list[Chunk],
    queries: list[str],
    top_k: int = TOP_K_PER_QUERY,
    n_candidates: int = DENSE_CANDIDATES,
) -> list[Chunk]:
    """
    Dense-only retrieval (ablation condition).

    Uses only BAAI/bge-base-en-v1.5 semantic embeddings; BM25 is not
    consulted. Results across all query variants are pooled, deduplicated,
    and returned sorted by document order.

    Parameters
    ----------
    dense_index   : DenseIndex instance (Chroma + sentence-transformers).
    chunks        : Full chunk list (same order as used to build the index).
    queries       : Query variants for the schema section.
    top_k         : Number of top chunks to return per query before dedup.
    n_candidates  : Candidates fetched from Chroma per query.

    Returns
    -------
    Deduplicated list of retrieved Chunks, sorted by document position.
    """
    seen: set[int] = set()
    retrieved: list[Chunk] = []

    for query in queries:
        hits = dense_index.query(query, n_results=min(n_candidates, top_k))
        for chunk_idx in hits:
            if chunk_idx not in seen:
                seen.add(chunk_idx)
                retrieved.append(chunks[chunk_idx])

    # Sort by document order so the LLM sees narrative flow
    retrieved.sort(key=lambda c: c.index)
    return retrieved


def build_caption_index(
    chunks: list[Chunk],
    body_window: int = CAPTION_BODY_WINDOW,
    include_notes: bool = True,
    max_notes: int = 3,
) -> dict[int, list[Chunk]]:
    """
    Build an index mapping each caption chunk to its associated table body.

    Scans the chunk list in document order. When a caption chunk is found,
    the following non-caption chunks are collected as its body until one of:
      - the next caption chunk is encountered, or
      - the section label changes (new heading = new table), or
      - body_window chunks have been collected.

    This is a document-order heuristic that generalises to any paper where
    captions precede their table contents (the overwhelming norm in academic
    PDFs). No paper-specific strings are hard-coded.

    When Docling structural labels are available (doc_item_type on each Chunk),
    table body extent is determined dynamically: if the chunk immediately after a
    caption has doc_item_type == "table", all consecutive table chunks are
    collected without applying body_window. This handles tables of any size and
    removes the dependency on a tuned CAPTION_BODY_WINDOW constant.

    Falls back to the body_window heuristic when doc_item_type is not available
    (e.g. when using the pypdf fallback parser).

    Returns
    -------
    Dict mapping caption chunk index → list of body Chunk objects.
    """
    ordered = sorted(chunks, key=lambda c: c.index)
    caption_index: dict[int, list[Chunk]] = {}

    for i, chunk in enumerate(ordered):
        # Anchor condition. Two chunk shapes act as a table's descriptor:
        #
        #  (a) a chunk Docling labelled "caption";
        #  (b) a TEXT chunk immediately followed by table chunks in the SAME
        #      section. Measured on the KPP cache, this is how the paper's
        #      table notes actually arrive: the note ("This table presents ...
        #      January 1999 through December 2020. The first out-of-sample
        #      test observation is 36 months after the start of our sample.")
        #      is an ordinary text block between the table's own heading and
        #      its body, not a caption and not a footnote. Anchoring on it
        #      makes the note retrievable WITH its table. The same-section
        #      requirement is the false-positive guard: running prose ahead
        #      of a table carries the enclosing section's heading, while a
        #      table note sits under the table's own heading.
        is_caption = chunk.chunk_type == "caption"
        is_pre_table_note = (
            include_notes
            and chunk.chunk_type == "text"
            and i + 1 < len(ordered)
            and ordered[i + 1].doc_item_type == "table"
            and bool(chunk.section)
            and ordered[i + 1].section == chunk.section
        )
        if not (is_caption or is_pre_table_note):
            continue
        body: list[Chunk] = []
        cap_section = chunk.section

        # Dynamic boundary detection: if Docling labels the next chunk as a
        # table item, switch to table_mode — collect all consecutive table
        # chunks without the window limit.  This makes the caption index
        # correct for tables of any row count, not just ≤ body_window chunks.
        table_mode = (
            i + 1 < len(ordered)
            and ordered[i + 1].doc_item_type == "table"
        )

        for j in range(i + 1, len(ordered)):
            nc = ordered[j]
            if nc.chunk_type == "caption":
                break
            # Section-label change signals a different part of the document;
            # only break if both labels are non-empty (empty = no heading metadata)
            if nc.section and cap_section and nc.section != cap_section:
                break
            if table_mode:
                # Collect all table chunks; stop when a non-table chunk appears
                # after we have collected at least one row (avoids premature exit
                # when the first body chunk has no doc_item_type).
                if nc.doc_item_type not in (None, "table", "list_item") and body:
                    break
            else:
                # Fallback: fixed window
                if j >= i + 1 + body_window:
                    break
            body.append(nc)

        if body:
            caption_index[chunk.index] = body

    # ---- table-note association ----
    #
    # Table NOTES — footnote chunks that immediately follow a table body —
    # carry defining detail the table itself does not: in KPP the date range
    # and the OOS-start rule live in a table note, and the DtS floor statement
    # is a note. Retrieval can surface a table without its note, so the
    # sentence that answers the query would never be injected.
    #
    # Association happens HERE, at retrieval time, rather than by merging note
    # text into the table chunk at parse time. The chunks already exist with
    # their own indices and doc_item_type labels, so nothing is re-parsed, the
    # chunk cache and CACHE_VERSION are untouched, every existing citation
    # remains valid, and a note cited as evidence is cited by its own index
    # rather than being absorbed into the table's. The attachment rule mirrors
    # the body rule: consecutive footnote chunks directly after the body, in
    # document order, stopping at the next caption or heading change, capped.
    if include_notes:
        by_pos = {c.index: p for p, c in enumerate(ordered)}
        for body in caption_index.values():
            last = body[-1]
            start = by_pos[last.index] + 1
            for notes_taken, j in enumerate(range(start, len(ordered))):
                if notes_taken >= max_notes:
                    break
                nc = ordered[j]
                if nc.chunk_type == "caption":
                    break
                if nc.section and last.section and nc.section != last.section:
                    break
                if nc.chunk_type != "footnote" and nc.doc_item_type != "footnote":
                    break
                body.append(nc)

    return caption_index


def retrieve_by_caption(
    chunks: list[Chunk],
    caption_index: dict[int, list[Chunk]],
    queries: list[str],
    top_captions: int = TOP_CAPTIONS_PER_QUERY,
) -> tuple[list[Chunk], dict[int, str]]:
    """
    Return table body chunks for the captions most relevant to the queries,
    and a mapping from chunk index → parent caption text.

    Caption chunks are scored by keyword overlap with each query (token
    intersection count). Keyword overlap is used rather than BM25 because
    captions are typically short (5–15 tokens) and BM25's IDF weighting is
    unreliable on a corpus of a handful of captions.

    The top-k captions per query are selected; their associated body chunks
    are pooled, deduplicated, and returned sorted by document order.

    Parameters
    ----------
    chunks        : Full chunk list (used to identify caption chunks).
    caption_index : Output of build_caption_index.
    queries       : Query strings for the target schema section.
    top_captions  : Maximum captions to retrieve per query variant.

    Returns
    -------
    body_chunks    : Deduplicated list of body Chunks from matching captions,
                     in document order.
    caption_labels : Dict mapping chunk index → parent caption text.
                     Both the caption chunk's own index AND each body chunk's
                     index are mapped, so the label is found regardless of
                     which chunk ends up as the first element after
                     merge_adjacent_same_section collapses the group.
    """
    # Any anchor in the index is retrievable: Docling captions AND the
    # pre-table note chunks admitted by build_caption_index (table-note
    # association). Filtering on chunk_type here would silently drop the
    # note anchors that carry the defining sentences.
    caption_chunks = [c for c in chunks if c.index in caption_index]
    if not caption_chunks:
        return [], {}

    seen_captions: set[int] = set()
    body_chunks: list[Chunk] = []
    caption_labels: dict[int, str] = {}

    for query in queries:
        q_tokens = set(_tokenise(query))
        scored = [
            (len(q_tokens & set(_tokenise(c.text))), c)
            for c in caption_chunks
        ]
        scored.sort(key=lambda x: x[0], reverse=True)
        for score, cap in scored[:top_captions]:
            if score > 0 and cap.index not in seen_captions:
                seen_captions.add(cap.index)
                # Map the caption itself and all its body chunks to the caption
                # text.  The caption index may also be the merge group's first
                # element (if the caption chunk is retrieved by RRF), so we need
                # both the caption and body indices in caption_labels.
                caption_labels[cap.index] = cap.text
                for body_chunk in caption_index[cap.index]:
                    caption_labels[body_chunk.index] = cap.text
                body_chunks.extend(caption_index[cap.index])

    # Deduplicate preserving document order
    seen_body: set[int] = set()
    result: list[Chunk] = []
    for c in sorted(body_chunks, key=lambda c: c.index):
        if c.index not in seen_body:
            seen_body.add(c.index)
            result.append(c)
    return result, caption_labels


def _retrieve_for_fields(
    missing_fields: list[str],
    chunks: list[Chunk],
    bm25,
    dense_index: Optional["DenseIndex"],
    top_k: int = TOP_K_PER_QUERY,
) -> list[Chunk]:
    """
    Run retrieval for all queries associated with the missing field tokens.

    Pools all fallback queries from FIELD_FALLBACK_QUERIES, runs hybrid RRF
    (or BM25/dense-only if one index is absent), and returns a deduplicated
    document-ordered chunk list.

    For scalar metadata fields (dates, scalar numeric parameters), applies a
    footnote demotion weight: body prose outranks footnotes because the body
    statement is typically the authoritative source for single-valued scalar
    fields.  This is an architectural rule, not a paper-specific heuristic.
    """
    all_queries: list[str] = []
    for field in missing_fields:
        all_queries.extend(FIELD_FALLBACK_QUERIES.get(field, []))

    if not all_queries:
        return []

    # Apply footnote demotion when any missing field is a scalar metadata field.
    has_scalar = any(f in _SCALAR_METADATA_FIELDS for f in missing_fields)
    fn_weight = _FOOTNOTE_WEIGHT_SCALAR if has_scalar else 1.0

    if bm25 is not None and dense_index is not None:
        return retrieve_chunks_hybrid(
            bm25, dense_index, chunks, all_queries, top_k=top_k,
            footnote_weight=fn_weight,
        )
    elif bm25 is not None:
        return retrieve_chunks(bm25, chunks, all_queries, top_k=top_k)
    elif dense_index is not None:
        return retrieve_chunks_dense(dense_index, chunks, all_queries, top_k=top_k)
    return []


def run_evidence_sweep(
    tracker: "ProvenanceTracker",
    chunks: list[Chunk],
    bm25,
    dense_index: Optional["DenseIndex"],
    top_k: int = TOP_K_PER_QUERY,
) -> int:
    """
    Unconditional evidence retrieval for scalar metadata fields.

    Runs field-level retrieval for every field in _SCALAR_METADATA_FIELDS
    regardless of whether the field was extracted successfully.  Motivation:
    fallback retrieval (_retrieve_for_fields) only fires for fields the
    coverage check flags as missing, so a field FOUND in the first pass never
    receives broad retrieval — and the EvidenceConflictDetector can only
    inspect evidence that retrieval has recovered.  A conflict between the
    committed value and an unretrieved passage is invisible.  Conflict
    detection therefore requires recall independent of extraction success.

    Retrieval is per-field (not pooled) so each field's evidence set reflects
    its own queries.  Chunks are recorded via record_evidence_chunks, which
    does NOT mark fields as agentic-targeted: the sweep is evidence widening,
    not an extraction attempt, and must not affect epistemic status
    (NOT_STATED vs NOT_FOUND).  No LLM call is made; committed values are
    never modified.

    Returns the total number of chunks recorded (for logging).
    """
    total = 0
    for field_token in sorted(f.split(".")[-1] for f in _SCALAR_METADATA_FIELDS):
        retrieved = _retrieve_for_fields(
            [field_token], chunks, bm25, dense_index, top_k=top_k
        )
        if retrieved:
            tracker.record_evidence_chunks([field_token], retrieved)
            total += len(retrieved)
    return total
