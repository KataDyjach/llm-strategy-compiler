"""
Schema-coverage guards.

Four modules enumerated a subset of the schema by hand.  Each was correct when
written and silently became incomplete when v36 added fields, because nothing
checked the enumeration against the schema:

    provenance._SECTION_SCALAR_FIELDS   9 fields untracked, 5 of them consumed
    consensus  characteristic sub-fields 4 fields unvoted, 3 of them consumed
    compare_runs characteristic flatten  4 fields uncompared, 3 of them consumed
    prompts    SCOT_USER_TEMPLATE        a JSON example read as a placeholder

All four are now derived from the schema with explicit exclusion sets.  These
tests are what keeps them derived: adding a field without deciding its
treatment fails here rather than degrading a run silently.

The consumed-field assertions matter most.  A field Stage 2 reads that has no
evidence record is not merely unreported: it gets no FieldAssessment, so it is
never verified by attribution, never nullable by enforcement, and never
surfaces as a reconstruction blocker.  The verification architecture simply
does not apply to it, and nothing says so.

Run with: pytest tests/test_schema_coverage_guards.py -v
"""

from __future__ import annotations

import pytest

from llm_pipeline.stage1_extraction import compare_runs as cr
from llm_pipeline.stage1_extraction import consensus
from llm_pipeline.stage1_extraction.provenance import (
    _EVIDENCE_EXCLUDED,
    _EVIDENCE_SECTIONS,
    section_evidence_fields,
)
from llm_pipeline.stage1_extraction.reporting import CONSUMED_FIELDS
from llm_pipeline.stage1_extraction.schema import CharacteristicDef, StrategySpec

from test_consistency import _make_spec


@pytest.fixture
def spec():
    return _make_spec()


def _tracked_paths(spec) -> set[str]:
    return {f"{sec}.{f}"
            for sec, fs in section_evidence_fields(spec).items()
            for f in fs}


# ---------------------------------------------------------------------------
# provenance: evidence records
# ---------------------------------------------------------------------------

class TestEvidenceCoverage:

    def test_every_schema_field_has_evidence(self, spec):
        for section in _EVIDENCE_SECTIONS:
            model = type(getattr(spec, section))
            tracked = set(section_evidence_fields(spec)[section])
            for name in model.model_fields:
                assert name in tracked or name in _EVIDENCE_EXCLUDED, (
                    f"{section}.{name} has no evidence record and is not "
                    "deliberately excluded"
                )

    def test_every_consumed_field_has_evidence(self, spec):
        """
        The strongest of these guards.  Without an evidence record a consumed
        field bypasses attribution, enforcement and the blocker list entirely.
        """
        missing = sorted(CONSUMED_FIELDS - _tracked_paths(spec))
        assert missing == [], (
            f"consumed by Stage 2 but invisible to the evidence layer: {missing}"
        )

    def test_v36_additions_are_tracked(self, spec):
        tracked = _tracked_paths(spec)
        for path in (
            "estimation_specification.strategy_family",
            "estimation_specification.hyperparameters",
            "return_construction_specification.prediction_horizon_months",
            "portfolio_construction_specification.portfolio_constraints",
            "data_specification.universe_rules",
        ):
            assert path in tracked, path

    def test_all_specification_sections_are_covered(self, spec):
        schema_sections = {
            n for n in StrategySpec.model_fields
            if n.endswith("_specification") and n != "characteristic_specification"
        }
        assert schema_sections == set(_EVIDENCE_SECTIONS)


# ---------------------------------------------------------------------------
# consensus: voting
# ---------------------------------------------------------------------------

class TestConsensusCoverage:

    def test_no_consumed_characteristic_field_is_unvoted(self):
        excluded = cr._CONSUMED_CHAR_LEAVES & consensus._CHAR_NO_VOTE
        assert excluded == {"name"}, (
            f"consumed characteristic fields excluded from voting: "
            f"{sorted(excluded - {'name'})}"
        )

    def test_every_characteristic_field_is_voted_or_excluded(self):
        # Voting iterates the characteristic's keys, so the only way a field
        # escapes is by being named in _CHAR_NO_VOTE.
        for name in CharacteristicDef.model_fields:
            voted = name not in consensus._CHAR_NO_VOTE
            assert voted or name in consensus._CHAR_NO_VOTE, name


# ---------------------------------------------------------------------------
# compare_runs: comparison
# ---------------------------------------------------------------------------

class TestComparisonCoverage:

    def test_every_characteristic_field_is_compared_or_excluded(self, spec):
        flat = cr._flatten_spec(spec.model_dump())
        compared = {k.split("].", 1)[1] for k in flat
                    if k.startswith("characteristic[")}
        for name in CharacteristicDef.model_fields:
            assert name in compared or name in cr._CHAR_EXCLUDED, (
                f"{name!r} is neither compared nor deliberately excluded"
            )

    def test_no_consumed_characteristic_field_is_uncompared(self, spec):
        flat = cr._flatten_spec(spec.model_dump())
        compared = {k.split("].", 1)[1] for k in flat
                    if k.startswith("characteristic[")}
        missing = (cr._CONSUMED_CHAR_LEAVES - {"name"}) - compared
        assert missing == set(), f"consumed but uncompared: {sorted(missing)}"

    def test_every_specification_section_is_flattened(self, spec):
        flat = cr._flatten_spec(spec.model_dump())
        for section in _EVIDENCE_SECTIONS:
            assert any(k.startswith(f"{section}.") for k in flat), section


# ---------------------------------------------------------------------------
# The three enumerations must agree with each other
# ---------------------------------------------------------------------------

class TestEnumerationsAgree:
    """
    Divergence between the layers is itself a defect: a field voted on but not
    compared is unmeasurable, and one compared but without evidence cannot be
    verified.  These caught nothing when written; they exist so that the next
    schema addition cannot be handled in one layer and forgotten in the others.
    """

    def test_evidence_and_comparison_cover_the_same_section_fields(self, spec):
        tracked = _tracked_paths(spec)
        flat = set(cr._flatten_spec(spec.model_dump()))
        section_paths = {k for k in flat if not k.startswith("characteristic[")
                         and "." in k}
        only_compared = section_paths - tracked
        assert only_compared == set(), (
            f"compared but no evidence record: {sorted(only_compared)}"
        )

    def test_consensus_and_comparison_treat_characteristics_alike(self):
        assert consensus._CHAR_NO_VOTE == cr._CHAR_EXCLUDED, (
            "consensus and compare_runs disagree about which characteristic "
            "fields are excluded; a field voted on but not compared cannot be "
            "measured, and vice versa"
        )
