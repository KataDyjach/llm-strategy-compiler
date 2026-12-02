"""
Integration tests for the Docling adapter.

These test OUR code against SOMEONE ELSE'S code: that the connection and the
translation work, not that the pipeline's logic is right.  The logic is covered
by the unit suite, which touches no external library.

The chunk-cache serialisation tests are in tests/test_chunk_cache.py, in the
unit tier: they are plain Python.

Marked `integration` so the fast loop stays fast:
    pytest -m "not integration"     unit only, sub-second
    pytest -m integration           these only
"""

from __future__ import annotations

from pathlib import Path

import pytest

pytestmark = pytest.mark.integration

VALID_CHUNK_TYPES = {"text", "table", "equation", "caption", "footnote"}


@pytest.fixture(scope="module")
def parsed_fixture_pdf():
    """
    Parse the fixture PDF ONCE for the whole module.

    Docling runs layout detection, table structure recognition and OCR models,
    which takes minutes per document.  Parsing per test made the suite take ten
    minutes; the parse is identical for every assertion, so it is shared.

    Skips when Docling is absent or the fixture is missing, since the point is
    the third-party boundary and there is nothing to test without both.
    """
    pytest.importorskip("docling")
    pdf = Path(__file__).parent / "fixtures" / "sample.pdf"
    if not pdf.exists():
        pytest.skip("no tests/fixtures/sample.pdf; see the module docstring")
    from llm_pipeline.stage1_extraction.chunking import parse_pdf
    return parse_pdf(pdf)


class TestDoclingAdapter:
    """
    Translation from Docling's object model into the Chunk dataclass.

    Asserts the properties the rest of the pipeline depends on: that chunks
    exist, that their types fall in the vocabulary retrieval branches on, and
    that indices are contiguous from zero, since every provenance and citation
    record refers to a chunk by index.
    """

    def test_produces_chunks(self, parsed_fixture_pdf):
        assert parsed_fixture_pdf, "Docling returned no chunks"

    def test_chunk_types_are_in_the_expected_vocabulary(self, parsed_fixture_pdf):
        for c in parsed_fixture_pdf:
            assert c.chunk_type in VALID_CHUNK_TYPES, c.chunk_type

    def test_indices_are_contiguous_from_zero(self, parsed_fixture_pdf):
        # A gap or repeat would silently misdirect every citation.
        assert [c.index for c in parsed_fixture_pdf] == \
            list(range(len(parsed_fixture_pdf)))

    def test_section_metadata_is_populated(self, parsed_fixture_pdf):
        """Headings drive merge_adjacent_same_section and the caption index."""
        assert any(c.section for c in parsed_fixture_pdf), \
            "no chunk carries a section heading; layout metadata was lost"
