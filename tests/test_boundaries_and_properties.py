"""
Boundary conditions, generated properties, artefact shape, and determinism.

Four instruments, each closing a class the existing suite does not reach.

BOUNDARIES.  Mutation testing scored consistency.py at 40% while statement
coverage reported 95%: sixty per cent of small semantic changes went unnoticed.
Most survivors were comparison operators (`>` to `>=`) and numeric constants,
which is the signature of tests that exercise clear-cut cases and never the
threshold itself.  Each test here kills a specific surviving mutant.

PROPERTIES.  Generated inputs cover cases nobody enumerated.  Where a rule has
a stated invariant, the property is that invariant, asserted over a range.

ARTEFACT SHAPE.  The evaluation chapter reads the CSVs and JSON this pipeline
writes.  A renamed column breaks an analysis silently, so the shape is asserted.

DETERMINISM.  Contract 5.1 requires the GENERATED code to be reproducible.
Establishing the same property in Stage 1 is what makes run-to-run comparison
meaningful in the first place.

Run with: pytest tests/test_boundaries_and_properties.py -v
"""

from __future__ import annotations

import csv

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from llm_pipeline.stage1_extraction.consistency import (
    ConsistencyChecker,
    FormationFractionRule,
    KRule,
    PortfolioRule,
    SampleLengthRule,
    TransactionCostRule,
)
from llm_pipeline.stage1_extraction.reporting import (
    write_assessment_summary,
    write_characteristic_coverage,
    write_consistency_issues,
    write_section_completeness,
)
from llm_pipeline.stage1_extraction.retrieval import fuse_rrf
from llm_pipeline.stage1_extraction.schema import CharacteristicDef, Severity

from test_consistency import _make_spec


def _char(name="Spread", **kw):
    base = dict(representation="continuous", scale="rank / (N+1) - 0.5",
                lag_months=1)
    base.update(kw)
    return CharacteristicDef(name=name, **base)


# ===========================================================================
# 1. BOUNDARY CONDITIONS  (each kills a surviving mutant)
# ===========================================================================

class TestPortfolioFractionBoundary:
    """
    `lf + sf > 1.0 + 1e-9`.  Mutating `>` to `>=` survived: no test sat on the
    boundary, so nothing distinguished "sums to exactly one" (valid: a full
    long-short split of the universe) from "exceeds one" (invalid).
    """
    rule = PortfolioRule()

    def test_fractions_summing_to_exactly_one_are_valid(self):
        # 50/50 is a legitimate full split, not an over-allocation.
        assert self.rule.check(_make_spec(long_fraction=0.5, short_fraction=0.5)) == []

    def test_just_over_one_is_invalid(self):
        issues = self.rule.check(_make_spec(long_fraction=0.5, short_fraction=0.51))
        assert len(issues) == 1

    def test_floating_point_slack_does_not_fire(self):
        # 0.3 + 0.7 is 1.0000000000000002 in binary floating point; the 1e-9
        # tolerance exists precisely so that this is not reported.
        assert self.rule.check(_make_spec(long_fraction=0.3, short_fraction=0.7)) == []


class TestFormationToleranceBoundary:
    """
    `abs(value - implied) > 0.02`.  Mutating `>` to `>=` survived.  The
    tolerance covers rounding of thirds (0.33 against 0.3333), so a deviation
    of exactly 0.02 must be tolerated, not flagged.
    """
    rule = FormationFractionRule()

    def _spec(self, fraction):
        spec = _make_spec(long_fraction=fraction, short_fraction=fraction)
        spec.portfolio_construction_specification.formation_type = "quintile"
        return spec

    def test_deviation_exactly_at_tolerance_is_accepted(self):
        assert self.rule.check(self._spec(0.22)) == []   # |0.22 - 0.20| == 0.02

    def test_deviation_beyond_tolerance_is_flagged(self):
        assert self.rule.check(self._spec(0.25)) != []

    def test_rounded_third_is_accepted(self):
        spec = _make_spec(long_fraction=0.33, short_fraction=0.33)
        spec.portfolio_construction_specification.formation_type = "tercile"
        assert self.rule.check(spec) == []


class TestSampleLengthBoundary:
    """
    `worst_warmup <= sample_months`.  A warm-up equal to the sample leaves
    exactly one observation and is valid; one month more is not.
    """
    rule = SampleLengthRule()

    def _spec(self, warmup):
        return _make_spec(
            date_range_start="1990-01", date_range_end="1995-01",   # 60 months
            characteristics=[_char("W", lookback_months=warmup - 1, lag_months=1)],
        )

    def test_warmup_equal_to_sample_is_valid(self):
        assert self.rule.check(self._spec(60)) == []

    def test_warmup_one_month_longer_is_invalid(self):
        assert self.rule.check(self._spec(61)) != []


class TestTransactionCostBandBoundaries:
    """`tc < LOW` and `tc > HIGH`: both endpoints must be inside the band."""
    rule = TransactionCostRule()

    @pytest.mark.parametrize("cost", [1.0, 500.0])
    def test_endpoints_are_plausible(self, cost):
        assert self.rule.check(_make_spec(transaction_cost_bps=cost)) == []

    @pytest.mark.parametrize("cost", [0.99, 500.01])
    def test_just_outside_is_flagged(self, cost):
        issues = self.rule.check(_make_spec(transaction_cost_bps=cost))
        assert len(issues) == 1
        assert issues[0].severity == Severity.WARNING


class TestKRuleBoundary:
    """`k <= 0`: zero is the smallest invalid value, one the smallest valid."""
    rule = KRule()

    def test_one_factor_is_valid(self):
        assert self.rule.check(_make_spec(n_factors_K=1)) == []

    def test_zero_factors_is_invalid(self):
        assert self.rule.check(_make_spec(n_factors_K=0)) != []


# ===========================================================================
# 2. GENERATED PROPERTIES
# ===========================================================================

# Property-based tests, at MODULE level rather than grouped in a class.
#
# Hypothesis raises the differing_executors health check when a @given test is a
# bound method, because each invocation arrives with a different instance and
# Hypothesis cannot tell whether that instance carries state the property
# depends on. It surfaced under mutation testing, which runs a test many times
# in one process, but Hypothesis documents it as a correctness warning rather
# than a nuisance, and advises fixing the cause rather than suppressing it.
#
# The cause here was purely organisational: none of these functions touched
# self. Moving them out of the class removes the ambiguity at its source, which
# is preferable to suppress_health_check, since a suppression would also hide
# the case where an instance DOES carry state.

@given(k=st.integers(min_value=-50, max_value=50))
@settings(max_examples=100, deadline=None)
def test_k_rule_fires_exactly_when_k_is_not_positive(k):
    """The stated invariant, asserted over a range rather than at points."""
    fired = bool(KRule().check(_make_spec(n_factors_K=k)))
    assert fired == (k <= 0)

@given(lf=st.floats(min_value=0.0, max_value=1.0),
       sf=st.floats(min_value=0.0, max_value=1.0))
@settings(max_examples=100, deadline=None)
def test_portfolio_rule_fires_exactly_when_fractions_exceed_one(lf, sf):
    fired = bool(PortfolioRule().check(
        _make_spec(long_fraction=lf, short_fraction=sf)))
    assert fired == (lf + sf > 1.0 + 1e-9)

@given(cost=st.floats(min_value=-10000, max_value=-0.001))
@settings(max_examples=100, deadline=None)
def test_negative_cost_is_always_an_error(cost):
    """
    Generated over negatives directly rather than filtering a wider range.
    `assume` discards inputs after generation, so filtering a mostly
    positive range wastes ninety per cent of draws and Hypothesis reports a
    health-check failure.  Constraining the STRATEGY is both faster and a
    more honest statement of the domain the property covers.
    """
    issues = TransactionCostRule().check(_make_spec(transaction_cost_bps=cost))
    assert issues and issues[0].severity == Severity.ERROR

@given(n=st.integers(min_value=1, max_value=30),
       k=st.integers(min_value=1, max_value=200))
@settings(max_examples=50, deadline=None)
def test_rrf_scores_are_positive_and_bounded(n, k):
    """
    Every chunk scores in (0, 2/k]: two retrievers, each contributing at
    most 1/k at rank zero.  Holds for any ranking and any smoothing value.
    """
    ranking = ({i: i for i in range(n)}, {i: n - 1 - i for i in range(n)})
    scores = fuse_rrf([ranking], n_chunks=n, rrf_k=k)
    assert all(0 < s <= 2.0 / k + 1e-12 for s in scores.values())

@given(n_queries=st.integers(min_value=1, max_value=8))
@settings(max_examples=30, deadline=None)
def test_rrf_accumulates_linearly_in_query_count(n_queries):
    one = fuse_rrf([({0: 0}, {0: 0})], n_chunks=1, rrf_k=60)
    many = fuse_rrf([({0: 0}, {0: 0})] * n_queries, n_chunks=1, rrf_k=60)
    assert many[0] == pytest.approx(n_queries * one[0])

@given(severities=st.lists(
    st.sampled_from([Severity.ERROR, Severity.WARNING, Severity.INFO]),
    min_size=0, max_size=10))
@settings(max_examples=50, deadline=None)
def test_only_errors_ever_drive_repair(severities):
    """
    The severity gate, over arbitrary issue sets.  A WARNING must never
    reach the repair loop, whatever else is present.
    """
    from llm_pipeline.stage1_extraction.consistency import collect_repair_targets
    from llm_pipeline.stage1_extraction.schema import (
        ConsistencyCode, ConsistencyIssue,
    )
    issues = [
        ConsistencyIssue(code=ConsistencyCode.K_CONFLICT, severity=s,
                         fields=[f"f{i}"], description="x")
        for i, s in enumerate(severities)
    ]
    targets = collect_repair_targets(issues)
    expected = {f"f{i}" for i, s in enumerate(severities) if s == Severity.ERROR}
    assert targets == expected


# ===========================================================================
# 3. ARTEFACT SHAPE
# ===========================================================================

class _Result:
    def __init__(self, fa=None, fe=None, ci=None):
        self.field_assessment = fa or {}
        self.field_evidence = fe or {}
        self.consistency_issues = ci or []


class TestArtefactShape:
    """
    The evaluation chapter reads these files.  A renamed or reordered column
    breaks an analysis without raising, so the contract is asserted here.
    """

    ASSESSMENT_COLUMNS = [
        "field_path", "evidence_status", "source_quality", "source_quality_name",
        "cited_source_types", "confidence", "retrieved_count", "cited_count",
        "evidence_complete", "consumed_by_stage2",
    ]
    ISSUE_COLUMNS = ["code", "severity", "drives_repair", "fields", "description"]
    COMPLETENESS_COLUMNS = [
        "section", "n_fields", "found", "not_found", "not_stated",
        "consumed", "consumed_found", "consumed_found_pct",
    ]
    CHARACTERISTIC_COLUMNS = [
        "name", "representation", "lookback_months", "lag_months",
        "derived_from", "has_formula", "status",
    ]

    def _header(self, path):
        with path.open(encoding="utf-8") as f:
            return next(csv.reader(f))

    def test_assessment_summary_columns(self, tmp_path):
        p = write_assessment_summary(_Result(), tmp_path / "strategy_spec_v.json")
        assert self._header(p) == self.ASSESSMENT_COLUMNS

    def test_consistency_issue_columns(self, tmp_path):
        p, _, _ = write_consistency_issues(_Result(), tmp_path / "strategy_spec_v.json")
        assert self._header(p) == self.ISSUE_COLUMNS

    def test_section_completeness_columns(self, tmp_path):
        p = write_section_completeness(_Result(), tmp_path / "strategy_spec_v.json")
        assert self._header(p) == self.COMPLETENESS_COLUMNS

    def test_characteristic_coverage_columns(self, tmp_path):
        p, _ = write_characteristic_coverage(_make_spec(),
                                             tmp_path / "strategy_spec_v.json")
        assert self._header(p) == self.CHARACTERISTIC_COLUMNS

    def test_every_artefact_is_named_from_the_spec_path(self, tmp_path):
        """Artefacts of one run must share its version tag, or a family's files
        cannot be gathered by name."""
        out = tmp_path / "strategy_spec_v99.json"
        paths = [
            write_assessment_summary(_Result(), out),
            write_consistency_issues(_Result(), out)[0],
            write_section_completeness(_Result(), out),
            write_characteristic_coverage(_make_spec(), out)[0],
        ]
        for p in paths:
            assert "v99" in p.name, p.name


# ===========================================================================
# 4. DETERMINISM
# ===========================================================================

class TestDeterminism:
    """
    Contract 5.1 requires generated backtests to be reproducible.  Stage 1's
    deterministic layers must hold the same property, or run-to-run comparison
    measures the pipeline's own noise rather than the model's.
    """

    def test_consistency_checker_is_deterministic(self):
        spec = _make_spec(n_factors_K=0, long_fraction=0.7, short_fraction=0.7)
        a = ConsistencyChecker().run(spec)
        b = ConsistencyChecker().run(spec)
        assert [(i.code, i.severity, tuple(i.fields)) for i in a] == \
               [(i.code, i.severity, tuple(i.fields)) for i in b]

    def test_rule_order_is_stable(self):
        """Issue order must not vary, or a diff between runs reports spurious
        differences."""
        spec = _make_spec(n_factors_K=0, long_fraction=0.7, short_fraction=0.7)
        orders = {tuple(i.code for i in ConsistencyChecker().run(spec))
                  for _ in range(5)}
        assert len(orders) == 1

    def test_rrf_fusion_is_deterministic(self):
        ranking = ({0: 1, 1: 0, 2: 2}, {0: 0, 1: 2, 2: 1})
        first = fuse_rrf([ranking], 3, rrf_k=60)
        second = fuse_rrf([ranking], 3, rrf_k=60)
        assert first == second

    def test_artefact_bytes_are_reproducible(self, tmp_path):
        """
        Byte-identical output for identical input is what makes `diff` between
        two runs a valid comparison.
        """
        a = write_assessment_summary(_Result(), tmp_path / "strategy_spec_a.json")
        b = write_assessment_summary(_Result(), tmp_path / "strategy_spec_b.json")
        assert a.read_bytes() == b.read_bytes()

    def test_spec_serialisation_is_stable(self):
        spec = _make_spec()
        first = spec.model_dump_json()
        second = spec.model_dump_json()
        assert first == second

    def test_characteristic_coverage_counts_are_stable(self, tmp_path):
        spec = _make_spec(characteristics=[_char("A"), _char("B", lookback_months=6)])
        _, first = write_characteristic_coverage(spec, tmp_path / "strategy_spec_1.json")
        _, second = write_characteristic_coverage(spec, tmp_path / "strategy_spec_2.json")
        assert first == second
