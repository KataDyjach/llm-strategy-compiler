"""
build_extraction_result: the evidence-layer constructor.

This function decides which fields get a FieldEvidence and a FieldAssessment
record, and therefore which fields the rest of the verification architecture can
see at all.  A field it skips is not merely unreported: it is never attributed,
never enforceable, never a blocker, and absent from the assessment summary.

It was a hundred untested lines, and a hand-written field list at the top of it
omitted nine schema fields, five of them consumed by Stage 2.

These tests build a spec and a tracker directly, with no retrieval and no model.

Run with: pytest tests/test_extraction_result.py -v
"""

from __future__ import annotations

import pytest

from llm_pipeline.stage1_extraction.chunking import Chunk
from llm_pipeline.stage1_extraction.provenance import (
    ProvenanceTracker,
    build_extraction_result,
    section_evidence_fields,
)
from llm_pipeline.stage1_extraction.reporting import CONSUMED_FIELDS
from llm_pipeline.stage1_extraction.schema import CharacteristicDef, EvidenceStatus

from test_consistency import _make_spec


def _chunks() -> list[Chunk]:
    return [
        Chunk(text="Our sample runs from December 1999 to December 2020.",
              section="3. Data", chunk_type="text", index=0, doc_item_type="text"),
        Chunk(text="We use five latent factors (K = 5).",
              section="2. Model", chunk_type="equation", index=1,
              doc_item_type="formula"),
        Chunk(text="Bonds are equal weighted within each quintile leg.",
              section="4. Portfolios", chunk_type="text", index=2,
              doc_item_type="text"),
        Chunk(text="Transaction costs are 19 basis points.",
              section="5. Costs", chunk_type="footnote", index=3,
              doc_item_type="footnote"),
    ]


def _tracker(sections=None, targeted=None) -> ProvenanceTracker:
    """Tracker with the same chunks recorded against each requested section."""
    t = ProvenanceTracker()
    names = sections or [
        "data_specification", "estimation_specification",
        "return_construction_specification",
        "portfolio_construction_specification",
        "evaluation_specification", "characteristic_specification",
    ]
    t.record_section_chunks({name: _chunks() for name in names})
    if targeted:
        t.record_field_chunks(list(targeted), _chunks())
    return t


@pytest.fixture
def result():
    return build_extraction_result(_make_spec(), _tracker(), pipeline_version="vtest")


# ---------------------------------------------------------------------------
# Coverage of the schema
# ---------------------------------------------------------------------------

class TestFieldCoverage:

    def test_every_consumed_field_gets_an_assessment(self, result):
        """
        The assertion that would have caught the whitelist defect.  A consumed
        field without an assessment bypasses attribution, enforcement and the
        blocker gate silently.
        """
        missing = sorted(CONSUMED_FIELDS - set(result.field_assessment))
        assert missing == [], f"no FieldAssessment for consumed fields: {missing}"

    def test_every_consumed_field_gets_evidence(self, result):
        missing = sorted(CONSUMED_FIELDS - set(result.field_evidence))
        assert missing == [], f"no FieldEvidence for consumed fields: {missing}"

    def test_assessment_and_evidence_cover_the_same_paths(self, result):
        # A path with evidence but no assessment cannot be judged; the reverse
        # would be an assessment resting on nothing.
        assert set(result.field_evidence) == set(result.field_assessment)

    def test_v36_schema_additions_are_covered(self, result):
        for path in (
            "estimation_specification.strategy_family",
            "estimation_specification.hyperparameters",
            "return_construction_specification.prediction_horizon_months",
            "portfolio_construction_specification.portfolio_constraints",
            "data_specification.universe_rules",
        ):
            assert path in result.field_assessment, path

    def test_declared_fields_match_what_is_built(self, result):
        declared = {f"{s}.{f}"
                    for s, fs in section_evidence_fields(_make_spec()).items()
                    for f in fs}
        built = {p for p in result.field_assessment if not p.startswith("characteristic[")}
        assert declared == built


# ---------------------------------------------------------------------------
# Characteristics
# ---------------------------------------------------------------------------

class TestCharacteristicEvidence:

    def test_each_characteristic_gets_window_records(self):
        spec = _make_spec(characteristics=[
            CharacteristicDef(name="Spread", representation="continuous",
                              scale="rank / (N+1) - 0.5", lag_months=1),
            CharacteristicDef(name="Mom 6m", representation="continuous",
                              scale="rank / (N+1) - 0.5", lookback_months=6,
                              lag_months=2),
        ])
        r = build_extraction_result(spec, _tracker())
        paths = set(r.field_assessment)
        for name in ("Spread", "Mom 6m"):
            assert any(f"characteristic[{name}]" in p for p in paths), name

    def test_characteristic_count_scales_the_record_count(self):
        one = build_extraction_result(_make_spec(), _tracker())
        many = build_extraction_result(_make_spec(characteristics=[
            CharacteristicDef(name=f"C{i}", representation="continuous",
                              scale="rank / (N+1) - 0.5", lag_months=1)
            for i in range(5)
        ]), _tracker())
        assert len(many.field_assessment) > len(one.field_assessment)


# ---------------------------------------------------------------------------
# Status semantics
# ---------------------------------------------------------------------------

class TestEvidenceStatus:

    def test_non_null_value_is_found(self, result):
        fa = result.field_assessment["estimation_specification.n_factors_K"]
        assert fa.evidence_status == EvidenceStatus.FOUND

    def test_null_and_untargeted_is_not_stated(self):
        """
        NOT_STATED means the paper omits it; the loop never looked.  Conflating
        this with NOT_FOUND would attribute the paper's silence to the pipeline.
        """
        spec = _make_spec(transaction_cost_bps=None)
        r = build_extraction_result(spec, _tracker(targeted=[]))
        fa = r.field_assessment["evaluation_specification.transaction_cost_bps"]
        assert fa.evidence_status == EvidenceStatus.NOT_STATED

    def test_null_and_targeted_is_not_found(self):
        """NOT_FOUND means the loop searched and failed: a pipeline gap."""
        spec = _make_spec(transaction_cost_bps=None)
        r = build_extraction_result(spec, _tracker(targeted=["transaction_cost_bps"]))
        fa = r.field_assessment["evaluation_specification.transaction_cost_bps"]
        assert fa.evidence_status == EvidenceStatus.NOT_FOUND

    def test_the_two_null_states_are_distinguishable(self):
        spec = _make_spec(transaction_cost_bps=None)
        untargeted = build_extraction_result(spec, _tracker(targeted=[]))
        targeted = build_extraction_result(spec, _tracker(targeted=["transaction_cost_bps"]))
        p = "evaluation_specification.transaction_cost_bps"
        assert (untargeted.field_assessment[p].evidence_status
                != targeted.field_assessment[p].evidence_status)


# ---------------------------------------------------------------------------
# Determinism and integration
# ---------------------------------------------------------------------------

class TestDeterminismAndIntegration:

    def test_identical_inputs_give_identical_records(self):
        a = build_extraction_result(_make_spec(), _tracker())
        b = build_extraction_result(_make_spec(), _tracker())
        assert set(a.field_assessment) == set(b.field_assessment)
        for p in a.field_assessment:
            assert (a.field_assessment[p].evidence_status
                    == b.field_assessment[p].evidence_status)

    def test_empty_tracker_still_produces_every_record(self):
        """
        No retrieval provenance must not mean no evidence layer: the fields
        exist, they simply have no supporting chunks.  Returning nothing would
        make a retrieval failure indistinguishable from a schema gap.
        """
        r = build_extraction_result(_make_spec(), ProvenanceTracker())
        assert CONSUMED_FIELDS <= set(r.field_assessment)

    def test_consistency_issues_are_carried_through(self):
        from llm_pipeline.stage1_extraction.consistency import ConsistencyChecker
        spec = _make_spec(n_factors_K=0)
        issues = ConsistencyChecker().run(spec)
        r = build_extraction_result(spec, _tracker(), consistency_issues=issues)
        assert len(r.consistency_issues) == len(issues)

    def test_pipeline_version_is_recorded(self):
        r = build_extraction_result(_make_spec(), _tracker(), pipeline_version="v99")
        assert r.pipeline_version == "v99"
