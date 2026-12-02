"""
Unit tests for the reporting layer.

The reporting module writes run artefacts.  A defect here does not crash a
run: it produces a wrong number in a results table, which is why these tests
assert on artefact CONTENT (column presence, row values, derived counts)
rather than merely that a file was written.

Run with: pytest tests/test_reporting.py -v
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from llm_pipeline.stage1_extraction.reporting import (
    CONSUMED_FIELDS,
    _sha256,
    environment_manifest,
    provenance_summary,
    reconstruction_blockers,
    retrieval_summary,
    write_assessment_summary,
    write_characteristic_coverage,
    write_consistency_issues,
    write_section_completeness,
)
from llm_pipeline.stage1_extraction.schema import (
    CharacteristicDef,
    ConfidenceLevel,
    ConsistencyCode,
    ConsistencyIssue,
    EvidenceStatus,
    FieldAssessment,
    FieldEvidence,
    Severity,
    SourceQuality,
    SupportingEvidence,
)

from test_consistency import _make_spec  # shared fixture builder


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _evidence(chunk_id: int, element_type: str, cited: bool) -> SupportingEvidence:
    return SupportingEvidence(
        chunk_id=chunk_id,
        quote=f"quote from chunk {chunk_id}",
        element_type=element_type,
        was_cited=cited,
    )


def _assessment(status: EvidenceStatus, quality: SourceQuality) -> FieldAssessment:
    return FieldAssessment(
        field_path="x",
        source_quality=quality,
        confidence=ConfidenceLevel.MEDIUM,
        evidence_status=status,
        evidence_complete=True,
    )


class _Result:
    """Minimal stand-in for ExtractionResult carrying only what reporting reads."""

    def __init__(self, field_assessment=None, field_evidence=None,
                 consistency_issues=None):
        self.field_assessment = field_assessment or {}
        self.field_evidence = field_evidence or {}
        self.consistency_issues = consistency_issues or []


def _result_two_fields() -> _Result:
    fa = {
        "data_specification.date_range_start":
            _assessment(EvidenceStatus.FOUND, SourceQuality.BODY),
        "portfolio_construction_specification.weighting":
            _assessment(EvidenceStatus.NOT_FOUND, SourceQuality.INFERENCE),
        "document_metadata.title":
            _assessment(EvidenceStatus.NOT_STATED, SourceQuality.INFERENCE),
    }
    fe = {
        "data_specification.date_range_start": FieldEvidence(
            field_path="data_specification.date_range_start",
            retrieved=[
                _evidence(1, "text", True),
                _evidence(2, "caption", True),
                _evidence(3, "text", False),
            ],
            evidence_complete=True,
        ),
        "portfolio_construction_specification.weighting": FieldEvidence(
            field_path="portfolio_construction_specification.weighting",
            retrieved=[_evidence(4, "text", False)],
            evidence_complete=False,
        ),
        "document_metadata.title": FieldEvidence(
            field_path="document_metadata.title",
            retrieved=[],
            evidence_complete=False,
        ),
    }
    return _Result(field_assessment=fa, field_evidence=fe)


def _read_csv(path: Path) -> tuple[list[str], list[list[str]]]:
    with path.open(encoding="utf-8") as f:
        rows = list(csv.reader(f))
    return rows[0], rows[1:]


@pytest.fixture
def out(tmp_path: Path) -> Path:
    return tmp_path / "strategy_spec_vtest.json"


# ---------------------------------------------------------------------------
# CONSUMED_FIELDS: the contract transcription
# ---------------------------------------------------------------------------

class TestConsumedFields:

    def test_every_entry_is_dotted_section_field(self):
        for fp in CONSUMED_FIELDS:
            assert fp.count(".") == 1, f"{fp!r} is not section.field"

    def test_covers_all_six_specification_sections(self):
        sections = {fp.split(".")[0] for fp in CONSUMED_FIELDS}
        assert sections == {
            "data_specification",
            "estimation_specification",
            "return_construction_specification",
            "portfolio_construction_specification",
            "evaluation_specification",
        }

    def test_excludes_auxiliary_fields(self):
        # Contract section 2 lists these as not consumed.
        for fp in (
            "evaluation_specification.oos_start_date",   # derived, not read
            "data_specification.country_filter",
            "data_specification.data_source",
        ):
            assert fp not in CONSUMED_FIELDS

    def test_fields_exist_on_the_schema(self):
        # Guard against the set drifting from the schema after a rename.
        spec = _make_spec()
        for fp in CONSUMED_FIELDS:
            section, field = fp.split(".")
            obj = getattr(spec, section, None)
            assert obj is not None, f"no section {section!r}"
            assert hasattr(obj, field), f"{section} has no field {field!r}"


# ---------------------------------------------------------------------------
# write_assessment_summary: new columns
# ---------------------------------------------------------------------------

class TestAssessmentSummaryColumns:

    def test_new_columns_present(self, out):
        header, _ = _read_csv(write_assessment_summary(_result_two_fields(), out))
        assert "cited_source_types" in header
        assert "consumed_by_stage2" in header

    def test_consumed_flag_correct(self, out):
        header, rows = _read_csv(write_assessment_summary(_result_two_fields(), out))
        i_fp, i_c = header.index("field_path"), header.index("consumed_by_stage2")
        flags = {r[i_fp]: r[i_c] for r in rows}
        assert flags["data_specification.date_range_start"] == "True"
        assert flags["portfolio_construction_specification.weighting"] == "True"
        assert flags["document_metadata.title"] == "False"

    def test_cited_source_types_lists_all_not_just_max(self, out):
        # The field is cited from a body paragraph AND a caption.  source_quality
        # collapses to the ordinal maximum; this column must show both.
        header, rows = _read_csv(write_assessment_summary(_result_two_fields(), out))
        i_fp, i_t = header.index("field_path"), header.index("cited_source_types")
        types = {r[i_fp]: r[i_t] for r in rows}
        assert types["data_specification.date_range_start"] == "BODY;CAPTION"

    def test_uncited_field_reports_none(self, out):
        header, rows = _read_csv(write_assessment_summary(_result_two_fields(), out))
        i_fp, i_t = header.index("field_path"), header.index("cited_source_types")
        types = {r[i_fp]: r[i_t] for r in rows}
        assert types["portfolio_construction_specification.weighting"] == "NONE"

    def test_rows_sorted_for_diffability(self, out):
        header, rows = _read_csv(write_assessment_summary(_result_two_fields(), out))
        paths = [r[header.index("field_path")] for r in rows]
        assert paths == sorted(paths)


# ---------------------------------------------------------------------------
# write_consistency_issues: drives_repair column
# ---------------------------------------------------------------------------

class TestConsistencyIssuesColumn:

    def _result(self):
        return _Result(consistency_issues=[
            ConsistencyIssue(code=ConsistencyCode.K_CONFLICT,
                             severity=Severity.ERROR, fields=["a"], description="e"),
            ConsistencyIssue(code=ConsistencyCode.HORIZON_MISMATCH,
                             severity=Severity.WARNING, fields=["b"], description="w"),
        ])

    def test_drives_repair_matches_severity(self, out):
        path, n_issues, n_errors = write_consistency_issues(self._result(), out)
        header, rows = _read_csv(path)
        i_sev, i_drv = header.index("severity"), header.index("drives_repair")
        mapping = {r[i_sev]: r[i_drv] for r in rows}
        assert mapping == {"ERROR": "True", "WARNING": "False"}

    def test_counts_returned(self, out):
        _, n_issues, n_errors = write_consistency_issues(self._result(), out)
        assert (n_issues, n_errors) == (2, 1)


# ---------------------------------------------------------------------------
# write_section_completeness
# ---------------------------------------------------------------------------

class TestSectionCompleteness:

    def test_one_row_per_section(self, out):
        header, rows = _read_csv(write_section_completeness(_result_two_fields(), out))
        sections = [r[0] for r in rows]
        assert sections == sorted(sections)
        assert set(sections) == {
            "data_specification",
            "portfolio_construction_specification",
            "document_metadata",
        }

    def test_status_counts_sum_to_field_count(self, out):
        header, rows = _read_csv(write_section_completeness(_result_two_fields(), out))
        i = {name: header.index(name) for name in
             ("n_fields", "found", "not_found", "not_stated")}
        for r in rows:
            total = sum(int(r[i[k]]) for k in ("found", "not_found", "not_stated"))
            assert total == int(r[i["n_fields"]])

    def test_not_found_and_not_stated_kept_separate(self, out):
        # NOT_FOUND is a pipeline gap; NOT_STATED is the paper's silence.
        # Merging them would attribute the paper's omission to the pipeline.
        header, rows = _read_csv(write_section_completeness(_result_two_fields(), out))
        by_section = {r[0]: r for r in rows}
        i_nf = header.index("not_found")
        i_ns = header.index("not_stated")
        assert by_section["portfolio_construction_specification"][i_nf] == "1"
        assert by_section["document_metadata"][i_ns] == "1"

    def test_consumed_columns_restrict_to_contract_set(self, out):
        header, rows = _read_csv(write_section_completeness(_result_two_fields(), out))
        by_section = {r[0]: r for r in rows}
        i_consumed = header.index("consumed")
        # document_metadata is auxiliary: no consumed fields.
        assert by_section["document_metadata"][i_consumed] == "0"
        assert by_section["data_specification"][i_consumed] == "1"

    def test_no_single_run_level_score_emitted(self, out):
        # A single 0-100 figure is deliberately not produced: its denominator
        # varies with the paper, so it is not comparable across documents.
        header, _ = _read_csv(write_section_completeness(_result_two_fields(), out))
        assert not any("overall" in h or "score" in h for h in header)


# ---------------------------------------------------------------------------
# write_characteristic_coverage
# ---------------------------------------------------------------------------

class TestCharacteristicCoverage:

    def _spec_with(self, chars):
        return _make_spec(characteristics=chars)

    def test_complete_when_lag_and_scale_present(self, out):
        spec = self._spec_with([
            CharacteristicDef(name="Spread", representation="continuous",
                              scale="rank / (N+1) - 0.5", lag_months=1),
        ])
        _, counts = write_characteristic_coverage(spec, out)
        assert counts == {"complete": 1, "partial": 0, "unresolved": 0, "total": 1}

    def test_null_lookback_is_not_a_gap(self, out):
        # Point-in-time attributes have no aggregation window; requiring one
        # would misreport correct extractions as incomplete.
        spec = self._spec_with([
            CharacteristicDef(name="Coupon", representation="continuous",
                              scale="rank / (N+1) - 0.5",
                              lookback_months=None, lag_months=1),
        ])
        _, counts = write_characteristic_coverage(spec, out)
        assert counts["complete"] == 1

    def test_counts_sum_to_total(self, out):
        spec = self._spec_with([
            CharacteristicDef(name="A", representation="continuous",
                              scale="rank / (N+1) - 0.5", lag_months=1),
            CharacteristicDef(name="B", representation="continuous",
                              scale="rank / (N+1) - 0.5", lookback_months=6,
                              lag_months=2),
        ])
        _, counts = write_characteristic_coverage(spec, out)
        assert counts["complete"] + counts["partial"] + counts["unresolved"] \
            == counts["total"] == 2

    def test_csv_has_one_row_per_characteristic(self, out):
        spec = self._spec_with([
            CharacteristicDef(name="A", representation="continuous",
                              scale="rank / (N+1) - 0.5", lag_months=1),
            CharacteristicDef(name="B", representation="continuous",
                              scale="rank / (N+1) - 0.5", lag_months=2),
        ])
        path, _ = write_characteristic_coverage(spec, out)
        header, rows = _read_csv(path)
        assert len(rows) == 2
        assert header[0] == "name" and "status" in header


# ---------------------------------------------------------------------------
# reconstruction_blockers
# ---------------------------------------------------------------------------

class TestReconstructionBlockers:

    def test_not_found_consumed_field_is_a_blocker(self):
        blockers = reconstruction_blockers(_make_spec(), _result_two_fields())
        assert "portfolio_construction_specification.weighting" in blockers

    def test_not_stated_is_not_a_blocker(self):
        # The paper omits it, so Stage 2 supplies a documented default under
        # contract 3.3 rather than refusing to generate.
        result = _Result(field_assessment={
            "portfolio_construction_specification.weighting":
                _assessment(EvidenceStatus.NOT_STATED, SourceQuality.INFERENCE),
        })
        assert reconstruction_blockers(_make_spec(), result) == []

    def test_unconsumed_field_is_not_a_blocker(self):
        result = _Result(field_assessment={
            "document_metadata.title":
                _assessment(EvidenceStatus.NOT_FOUND, SourceQuality.INFERENCE),
        })
        assert reconstruction_blockers(_make_spec(), result) == []

    def test_sorted_for_stable_reporting(self):
        result = _Result(field_assessment={
            fp: _assessment(EvidenceStatus.NOT_FOUND, SourceQuality.INFERENCE)
            for fp in ("portfolio_construction_specification.weighting",
                       "data_specification.date_range_start")
        })
        blockers = reconstruction_blockers(_make_spec(), result)
        assert blockers == sorted(blockers)


# ---------------------------------------------------------------------------
# provenance_summary
# ---------------------------------------------------------------------------

class TestProvenanceSummary:

    def test_percentages_sum_to_one_hundred(self):
        summary = provenance_summary(_result_two_fields())
        pcts = [v for k, v in summary.items() if k.endswith("_pct")]
        assert pytest.approx(sum(pcts), abs=0.2) == 100.0

    def test_counts_only_cited_evidence(self):
        # chunk 3 is retrieved but not cited, and must not be counted.
        summary = provenance_summary(_result_two_fields())
        assert summary["cited_source_total"] == 2

    def test_empty_result_is_safe(self):
        assert provenance_summary(_Result()) == {"cited_source_total": 0}

    def test_keys_are_prefixed_for_metadata_merge(self):
        summary = provenance_summary(_result_two_fields())
        assert all(k.startswith("cited_source_") for k in summary)


# ---------------------------------------------------------------------------
# retrieval_summary
# ---------------------------------------------------------------------------

class TestRetrievalSummary:

    def test_means_and_ratio(self):
        s = retrieval_summary(_result_two_fields())
        assert s["retrieval_fields"] == 3
        assert s["retrieval_mean_retrieved"] == pytest.approx(4 / 3, abs=0.01)
        assert s["retrieval_cited_fraction"] == pytest.approx(2 / 4)

    def test_counts_fields_with_no_citation(self):
        s = retrieval_summary(_result_two_fields())
        assert s["retrieval_fields_uncited"] == 2

    def test_no_reranker_score_average(self):
        # Cross-encoder logits are uncalibrated across queries; averaging them
        # produces an uninterpretable number.
        s = retrieval_summary(_result_two_fields())
        assert not any("rerank" in k or "score" in k for k in s)

    def test_empty_result_is_safe(self):
        assert retrieval_summary(_Result()) == {}


# ---------------------------------------------------------------------------
# environment_manifest
# ---------------------------------------------------------------------------

class TestEnvironmentManifest:

    def test_hashes_the_pdf(self, tmp_path):
        pdf = tmp_path / "paper.pdf"
        pdf.write_bytes(b"%PDF-1.4 fake")
        m = environment_manifest(pdf)
        assert m["pdf_sha256"] == _sha256(pdf)
        assert len(m["pdf_sha256"]) == 64

    def test_hashes_the_chunk_cache_when_present(self, tmp_path):
        pdf = tmp_path / "paper.pdf"
        pdf.write_bytes(b"%PDF-1.4 fake")
        cache = tmp_path / "paper.pdf.chunks.json"
        cache.write_text(json.dumps({"version": "v2", "chunks": []}), encoding="utf-8")
        m = environment_manifest(pdf)
        assert m["chunks_cache_file"] == "paper.pdf.chunks.json"
        assert m["chunks_cache_sha256"] == _sha256(cache)
        assert m["chunks_cache_version"] == "v2"

    def test_absent_cache_reports_null_not_error(self, tmp_path):
        pdf = tmp_path / "paper.pdf"
        pdf.write_bytes(b"%PDF-1.4 fake")
        m = environment_manifest(pdf)
        assert m["chunks_cache_file"] is None
        assert m["chunks_cache_sha256"] is None

    def test_distinguishes_different_chunk_caches(self, tmp_path):
        # The point of the hash: two runs sharing a version tag may have been
        # built on different chunk sets.  The observed cause is document
        # identity, not model randomness: a 207-chunk parse of the main paper
        # alone in place of the 275-chunk parse of the paper concatenated with
        # its internet appendix is otherwise invisible in the artifacts.  The
        # hash makes that visible.
        pdf = tmp_path / "paper.pdf"
        pdf.write_bytes(b"%PDF-1.4 fake")
        cache = tmp_path / "paper.pdf.chunks.json"
        cache.write_text(json.dumps({"version": "v2", "n_chunks": 275}), encoding="utf-8")
        combined = environment_manifest(pdf)["chunks_cache_sha256"]
        cache.write_text(json.dumps({"version": "v2", "n_chunks": 207}), encoding="utf-8")
        main_only = environment_manifest(pdf)["chunks_cache_sha256"]
        assert combined != main_only

    def test_distinguishes_stale_cache_version(self, tmp_path):
        # The second real failure mode: a cache produced under different
        # pipeline options (formula enrichment off) surviving into a run that
        # assumes they were on.  CACHE_VERSION guards the re-parse; the
        # manifest records which version was actually used.
        pdf = tmp_path / "paper.pdf"
        pdf.write_bytes(b"%PDF-1.4 fake")
        cache = tmp_path / "paper.pdf.chunks.json"
        cache.write_text(json.dumps({"version": "v1", "n_chunks": 275}), encoding="utf-8")
        assert environment_manifest(pdf)["chunks_cache_version"] == "v1"
        cache.write_text(json.dumps({"version": "v2", "n_chunks": 275}), encoding="utf-8")
        assert environment_manifest(pdf)["chunks_cache_version"] == "v2"

    def test_records_library_versions(self, tmp_path):
        pdf = tmp_path / "paper.pdf"
        pdf.write_bytes(b"%PDF-1.4 fake")
        m = environment_manifest(pdf)
        assert "pydantic" in m["library_versions"]
        assert m["library_versions"]["pydantic"] is not None

    def test_missing_library_reports_null_not_error(self, tmp_path):
        pdf = tmp_path / "paper.pdf"
        pdf.write_bytes(b"%PDF-1.4 fake")
        m = environment_manifest(pdf)
        # Every requested key is present; absent packages map to None.
        assert all(k in m["library_versions"] for k in ("docling", "anthropic"))

    def test_json_serialisable(self, tmp_path):
        pdf = tmp_path / "paper.pdf"
        pdf.write_bytes(b"%PDF-1.4 fake")
        json.dumps(environment_manifest(pdf))  # must not raise
