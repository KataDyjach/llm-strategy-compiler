"""
Chunk-cache serialisation and chunk post-processing. Unit tier.

Nothing here touches a third-party library — serialisation and merging are
plain Python — so the tests belong in the unit tier, where the fast loop and
the mutation run execute them (./check.sh excludes the integration tier by
default).

The Docling adapter tests remain in test_integration_adapters.py, because they
genuinely exercise Docling.
"""

from __future__ import annotations

import json

import pytest

from llm_pipeline.stage1_extraction.chunking import (
    CACHE_VERSION,
    Chunk,
    _chunks_to_dicts,
    _dicts_to_chunks,
    _infer_chunk_type,
    merge_adjacent_same_section,
    parse_pdf_cached,
)


# ---------------------------------------------------------------------------
# Chunk cache round trip (serialisation)
# ---------------------------------------------------------------------------

class TestChunkCacheRoundTrip:
    """
    Serialisation must be lossless.

    Chunk indices are what every provenance, citation and attribution record
    refers to, so a field silently dropped in the round trip would corrupt the
    evidence layer without raising.
    """

    def _chunks(self) -> list[Chunk]:
        return [
            Chunk(text="Body paragraph.", section="3. Data", chunk_type="text",
                  page=4, index=0, doc_item_type="text"),
            Chunk(text="| a | b |\n|---|---|\n| 1 | 2 |", section="Appendix",
                  chunk_type="table", page=31, index=1, doc_item_type="table"),
            Chunk(text="$K = 5$", section="2. Model", chunk_type="equation",
                  page=8, index=2, doc_item_type="formula"),
        ]

    def test_round_trip_preserves_every_persisted_field(self):
        original = self._chunks()
        restored = _dicts_to_chunks(_chunks_to_dicts(original))
        assert len(restored) == len(original)
        for a, b in zip(original, restored):
            for attr in ("text", "section", "chunk_type", "page", "index",
                         "doc_item_type"):
                assert getattr(a, attr) == getattr(b, attr), attr

    def test_rrf_score_is_deliberately_transient(self):
        # rrf_score is computed per query and must not persist, or a cached
        # parse would carry one run's ranking into another.
        c = Chunk(text="x", index=0, rrf_score=0.87)
        assert "rrf_score" not in _chunks_to_dicts([c])[0]
        assert _dicts_to_chunks(_chunks_to_dicts([c]))[0].rrf_score == 0.0

    def test_survives_json_encoding(self):
        original = self._chunks()
        blob = json.dumps({"version": CACHE_VERSION,
                           "chunks": _chunks_to_dicts(original)})
        restored = _dicts_to_chunks(json.loads(blob)["chunks"])
        assert [c.index for c in restored] == [c.index for c in original]

    def test_indices_are_preserved_exactly(self):
        # Not merely present: identical.  A shifted index invalidates every
        # citation in the run.
        original = self._chunks()
        restored = _dicts_to_chunks(_chunks_to_dicts(original))
        assert [c.index for c in restored] == [0, 1, 2]


class TestDictsToChunksDefaults:
    """
    Deserialisation of dicts written by an OLDER cache layout.

    _dicts_to_chunks uses .get defaults for every optional key, so a cache
    written before a field existed still loads. The defaults are behavioural:
    chunk_type defaults into the vocabulary retrieval branches on, and a wrong
    default there would silently reroute a chunk through the wrong ranking
    path. Several of the uncovered mutants replaced these defaults.
    """

    def test_minimal_dict_gets_documented_defaults(self):
        [c] = _dicts_to_chunks([{"text": "t", "index": 7}])
        assert c.text == "t"
        assert c.index == 7
        assert c.section == ""
        assert c.chunk_type == "text"
        assert c.page is None
        assert c.doc_item_type is None

    def test_explicit_values_override_the_defaults(self):
        [c] = _dicts_to_chunks([{
            "text": "t", "index": 3, "section": "Appendix",
            "chunk_type": "footnote", "page": 12, "doc_item_type": "footnote",
        }])
        assert (c.section, c.chunk_type, c.page, c.doc_item_type) == \
            ("Appendix", "footnote", 12, "footnote")

    def test_required_keys_fail_loudly(self):
        # text and index are identifiers, not decoration: a chunk without an
        # index cannot be cited. Absence must raise, not default.
        with pytest.raises(KeyError):
            _dicts_to_chunks([{"index": 0}])
        with pytest.raises(KeyError):
            _dicts_to_chunks([{"text": "t"}])

    def test_empty_list_round_trips_to_empty(self):
        assert _dicts_to_chunks([]) == []

    def test_order_is_input_order_not_index_order(self):
        # The cache stores document order; deserialisation must not re-sort,
        # since callers rely on position for adjacency merging.
        out = _dicts_to_chunks([{"text": "b", "index": 1},
                                {"text": "a", "index": 0}])
        assert [c.index for c in out] == [1, 0]


class TestCacheVersioning:

    def test_version_mismatch_triggers_reparse(self, tmp_path, monkeypatch):
        """
        A cache written under different pipeline options must not be reused.

        This is one of the two real failure modes the cache guards: enabling
        formula enrichment changed the parse output format without changing the
        PDF, so a surviving v1 cache would supply chunks lacking LaTeX.
        """
        pdf = tmp_path / "paper.pdf"
        pdf.write_bytes(b"%PDF-1.4 fake")
        cache = tmp_path / "paper.pdf.chunks.json"
        cache.write_text(json.dumps({
            "version": "v1", "pdf": "paper.pdf", "n_chunks": 1,
            "chunks": _chunks_to_dicts([Chunk(text="stale", index=0)]),
        }), encoding="utf-8")

        called = {"reparsed": False}

        def _fake_parse(_path):
            called["reparsed"] = True
            return [Chunk(text="fresh", index=0)]

        monkeypatch.setattr(
            "llm_pipeline.stage1_extraction.chunking.parse_pdf", _fake_parse)
        chunks = parse_pdf_cached(pdf)
        assert called["reparsed"] is True
        assert chunks[0].text == "fresh"

    def test_matching_version_uses_cache(self, tmp_path, monkeypatch):
        pdf = tmp_path / "paper.pdf"
        pdf.write_bytes(b"%PDF-1.4 fake")
        cache = tmp_path / "paper.pdf.chunks.json"
        cache.write_text(json.dumps({
            "version": CACHE_VERSION, "pdf": "paper.pdf", "n_chunks": 1,
            "chunks": _chunks_to_dicts([Chunk(text="cached", index=0)]),
        }), encoding="utf-8")

        def _should_not_run(_path):
            raise AssertionError("re-parsed despite a matching cache version")

        monkeypatch.setattr(
            "llm_pipeline.stage1_extraction.chunking.parse_pdf", _should_not_run)
        assert parse_pdf_cached(pdf)[0].text == "cached"


# ---------------------------------------------------------------------------
# Post-processing that needs no third party
# ---------------------------------------------------------------------------

class TestChunkPostProcessing:

    def test_merge_joins_same_section_neighbours(self):
        chunks = [
            Chunk(text="A", section="Appendix", index=0),
            Chunk(text="B", section="Appendix", index=1),
            Chunk(text="C", section="Results", index=2),
        ]
        merged = merge_adjacent_same_section(chunks)
        assert len(merged) == 2
        assert merged[0].text == "A\n\nB"

    def test_merge_keeps_best_constituent_score(self):
        chunks = [
            Chunk(text="A", section="S", index=0, rrf_score=0.2),
            Chunk(text="B", section="S", index=1, rrf_score=0.9),
        ]
        assert merge_adjacent_same_section(chunks)[0].rrf_score == 0.9

    @pytest.mark.parametrize("text,expected", [
        ("Table 1: Summary statistics", "caption"),
        ("| a | b |\n| 1 | 2 |\n| 3 | 4 |", "table"),
        ("Ordinary prose with no markers at all.", "text"),
    ])
    def test_heuristic_fallback_classification(self, text, expected):
        assert _infer_chunk_type(text) == expected
