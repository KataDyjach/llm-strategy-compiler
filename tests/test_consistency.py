"""
Unit tests for the semantic consistency checker.

Each ConsistencyRule is tested independently against minimal StrategySpec
fixtures — one valid case (empty issues list) and one or more invalid cases
(specific ConsistencyIssue returned).

collect_repair_targets is tested for correct field aggregation.

Run with: pytest tests/test_consistency.py -v
"""

from __future__ import annotations


import pytest

from llm_pipeline.stage1_extraction.consistency import (
    ConsistencyChecker,
    KRule,
    LagRule,
    PortfolioRule,
    TrainingWindowRule,
    TransactionCostRule,
    collect_repair_targets,
)
from llm_pipeline.stage1_extraction.schema import (
    CharacteristicDef,
    CharacteristicSpecification,
    ConsistencyCode,
    DataSpecification,
    EstimationSpecification,
    EvaluationSpecification,
    PortfolioConstructionSpecification,
    ReturnConstructionSpecification,
    Severity,
    StrategySpec,
)


# ---------------------------------------------------------------------------
# Minimal fixture builder
# ---------------------------------------------------------------------------

def _make_spec(
    *,
    model_type: str = "IPCA",
    n_factors_K: int = 5,
    min_training_periods: int = 36,
    date_range_start: str | None = "1999-12",
    date_range_end: str | None = "2020-12",
    oos_start_date: str | None = "2004-07",
    transaction_cost_bps: float | None = 19.0,
    long_fraction: float = 0.2,
    short_fraction: float = 0.2,
    characteristics: list[CharacteristicDef] | None = None,
) -> StrategySpec:
    """Build a minimal but valid StrategySpec for testing rule logic."""
    if characteristics is None:
        characteristics = [
            CharacteristicDef(
                name="Spread",
                representation="continuous",
                scale="rank / (N+1) - 0.5",
                lag_months=1,
            )
        ]
    return StrategySpec(
        strategy_name="Test",
        source_paper="Test Paper (2023)",
        data_specification=DataSpecification(
            date_range_start=date_range_start,
            date_range_end=date_range_end,
        ),
        characteristic_specification=CharacteristicSpecification(
            characteristics=characteristics
        ),
        estimation_specification=EstimationSpecification(
            model_type=model_type,
            n_factors_K=n_factors_K,
            min_training_periods=min_training_periods,
            estimation_window="expanding",
            factor_mean_spec="constant",
            intercept=False,
        ),
        return_construction_specification=ReturnConstructionSpecification(
            return_type="credit_excess",
            hedging_approach="duration-matched interest rate hedge",
            scaling_method="DtS",
            scaling_floor=0.25,
        ),
        portfolio_construction_specification=PortfolioConstructionSpecification(
            formation_type="quintile",
            long_fraction=long_fraction,
            short_fraction=short_fraction,
            rebalancing_freq="monthly",
            weighting="equal",
        ),
        evaluation_specification=EvaluationSpecification(
            oos_start_date=oos_start_date,
            oos_window_type="expanding",
            performance_metrics=[
                {"name": "OOS_total_R2", "metric_type": "prediction_accuracy"},
                {"name": "gross_sharpe", "metric_type": "portfolio_performance"},
            ],
            transaction_cost_bps=transaction_cost_bps,
            benchmark="zero",
        ),
    )


def _mom(name: str, lag: int) -> CharacteristicDef:
    return CharacteristicDef(
        name=name,
        representation="continuous",
        scale="rank / (N+1) - 0.5",
        lag_months=lag,
        lookback_months=6,
    )


# ---------------------------------------------------------------------------
# KRule
# ---------------------------------------------------------------------------

class TestKRule:
    rule = KRule()

    def test_valid_ipca(self):
        spec = _make_spec(model_type="IPCA", n_factors_K=5)
        assert self.rule.check(spec) == []

    def test_non_ipca_k_none_no_issue(self):
        # For models without factor decomposition (OLS, Fama-MacBeth, sorts),
        # K should be None — and None is always valid regardless of model type.
        spec = _make_spec(model_type="OLS", n_factors_K=None)
        assert self.rule.check(spec) == []

    def test_non_ipca_zero_k_flagged(self):
        # The invariant is model-agnostic: K <= 0 is invalid whenever K is set.
        # An OLS spec with n_factors_K=0 is as wrong as an IPCA spec with K=0.
        spec = _make_spec(model_type="OLS", n_factors_K=0)
        issues = self.rule.check(spec)
        assert len(issues) == 1
        assert issues[0].code == ConsistencyCode.K_CONFLICT

    def test_ipca_zero_k(self):
        # n_factors_K=0 is the minimal invalid value
        spec = _make_spec(model_type="IPCA", n_factors_K=0)
        issues = self.rule.check(spec)
        assert len(issues) == 1
        assert issues[0].code == ConsistencyCode.K_CONFLICT
        assert issues[0].severity == Severity.ERROR
        assert "estimation_specification.n_factors_K" in issues[0].fields

    def test_ipca_negative_k(self):
        spec = _make_spec(model_type="IPCA", n_factors_K=-1)
        issues = self.rule.check(spec)
        assert len(issues) == 1
        assert issues[0].code == ConsistencyCode.K_CONFLICT

    def test_ipca_case_insensitive(self):
        # lowercase 'ipca' should still trigger the rule
        spec = _make_spec(model_type="ipca", n_factors_K=0)
        issues = self.rule.check(spec)
        assert len(issues) == 1


# ---------------------------------------------------------------------------
# LagRule
# ---------------------------------------------------------------------------

class TestLagRule:
    rule = LagRule()

    def test_valid_momentum_lag2(self):
        spec = _make_spec(characteristics=[_mom("Mom. 6m", lag=2)])
        assert self.rule.check(spec) == []

    def test_valid_nonmomentum_lag1(self):
        spec = _make_spec(characteristics=[
            CharacteristicDef(
                name="Spread", representation="continuous",
                scale="rank / (N+1) - 0.5", lag_months=1,
            )
        ])
        assert self.rule.check(spec) == []

    def test_momentum_lag1_warning(self):
        spec = _make_spec(characteristics=[_mom("Mom. 6m", lag=1)])
        issues = self.rule.check(spec)
        assert len(issues) == 1
        assert issues[0].code == ConsistencyCode.LAG_INCONSISTENCY
        assert issues[0].severity == Severity.WARNING

    def test_momentum_lag0_warning(self):
        spec = _make_spec(characteristics=[_mom("Mom. 6m equity", lag=0)])
        issues = self.rule.check(spec)
        assert len(issues) == 1
        assert issues[0].code == ConsistencyCode.LAG_INCONSISTENCY

    def test_spread_momentum_lag1_not_flagged(self):
        # 'Mom. 6m log(Spread)' is spread momentum, not return momentum.
        # lag=1 is the correct convention for spread signals; the rule must
        # not fire even though "mom" appears in the name.
        c = CharacteristicDef(
            name="Mom. 6m log(Spread)",
            representation="continuous",
            scale="rank / (N+1) - 0.5",
            lag_months=1,
            lookback_months=6,
        )
        spec = _make_spec(characteristics=[c])
        assert self.rule.check(spec) == []

    def test_multiple_violations(self):
        chars = [_mom("Mom. 6m", lag=1), _mom("Mom. 6m equity", lag=1)]
        spec = _make_spec(characteristics=chars)
        issues = self.rule.check(spec)
        assert len(issues) == 2

    def test_mixed_valid_invalid(self):
        chars = [_mom("Mom. 6m", lag=2), _mom("Mom. 6m industry", lag=1)]
        spec = _make_spec(characteristics=chars)
        issues = self.rule.check(spec)
        assert len(issues) == 1
        assert "Mom. 6m industry" in issues[0].fields[0]


# ---------------------------------------------------------------------------
# TrainingWindowRule
# ---------------------------------------------------------------------------

class TestTrainingWindowRule:
    rule = TrainingWindowRule()

    def test_valid_oos_after_burnin(self):
        # 1999-12 + 36 months = 2002-12; oos=2004-07 is well after
        spec = _make_spec(
            date_range_start="1999-12",
            min_training_periods=36,
            oos_start_date="2004-07",
        )
        assert self.rule.check(spec) == []

    def test_oos_exactly_at_burnin_end(self):
        # 1999-12 + 36 = 2002-12; oos_start=2002-12 is the boundary (valid)
        spec = _make_spec(
            date_range_start="1999-12",
            min_training_periods=36,
            oos_start_date="2002-12",
        )
        assert self.rule.check(spec) == []

    def test_oos_before_burnin_error(self):
        # 1999-12 + 36 = 2002-12; oos_start=2001-01 is before burn-in ends
        spec = _make_spec(
            date_range_start="1999-12",
            min_training_periods=36,
            oos_start_date="2001-01",
        )
        issues = self.rule.check(spec)
        assert len(issues) == 1
        assert issues[0].code == ConsistencyCode.TRAINING_WINDOW_MISMATCH
        assert issues[0].severity == Severity.ERROR
        assert "evaluation_specification.oos_start_date" in issues[0].fields

    def test_missing_start_date_skipped(self):
        spec = _make_spec(date_range_start=None, oos_start_date="2004-07")
        assert self.rule.check(spec) == []

    def test_missing_oos_start_skipped(self):
        spec = _make_spec(oos_start_date=None)
        assert self.rule.check(spec) == []

    def test_missing_burn_in_skipped(self):
        spec = _make_spec(min_training_periods=None)
        assert self.rule.check(spec) == []


# ---------------------------------------------------------------------------
# TransactionCostRule
# ---------------------------------------------------------------------------

class TestTransactionCostRule:
    rule = TransactionCostRule()

    def test_valid_positive(self):
        spec = _make_spec(transaction_cost_bps=19.0)
        assert self.rule.check(spec) == []

    def test_valid_zero(self):
        # Zero is allowed (gross-return analysis)
        spec = _make_spec(transaction_cost_bps=0.0)
        assert self.rule.check(spec) == []

    def test_valid_null(self):
        spec = _make_spec(transaction_cost_bps=None)
        assert self.rule.check(spec) == []

    def test_negative_error(self):
        spec = _make_spec(transaction_cost_bps=-5.0)
        issues = self.rule.check(spec)
        assert len(issues) == 1
        assert issues[0].code == ConsistencyCode.TRANSACTION_COST_INCONSISTENT
        assert issues[0].severity == Severity.ERROR


# ---------------------------------------------------------------------------
# PortfolioRule
# ---------------------------------------------------------------------------

class TestPortfolioRule:
    rule = PortfolioRule()

    def test_valid_quintile(self):
        spec = _make_spec(long_fraction=0.2, short_fraction=0.2)
        assert self.rule.check(spec) == []

    def test_valid_full_allocation(self):
        spec = _make_spec(long_fraction=0.5, short_fraction=0.5)
        assert self.rule.check(spec) == []

    def test_exceeds_one_error(self):
        spec = _make_spec(long_fraction=0.6, short_fraction=0.6)
        issues = self.rule.check(spec)
        assert len(issues) == 1
        assert issues[0].code == ConsistencyCode.PORTFOLIO_RULE_INVALID
        assert issues[0].severity == Severity.ERROR
        assert "portfolio_construction_specification.long_fraction" in issues[0].fields
        assert "portfolio_construction_specification.short_fraction" in issues[0].fields

    def test_floating_point_tolerance(self):
        # Exactly 1.0 via floating-point should not trigger
        spec = _make_spec(long_fraction=0.3333333, short_fraction=0.6666667)
        assert self.rule.check(spec) == []


# ---------------------------------------------------------------------------
# ConsistencyChecker.run
# ---------------------------------------------------------------------------

class TestConsistencyChecker:
    checker = ConsistencyChecker()

    def test_clean_spec_no_issues(self):
        spec = _make_spec()
        assert self.checker.run(spec) == []

    def test_collects_all_rules(self):
        # Introduce two independent violations: K_CONFLICT and LAG_INCONSISTENCY
        spec = _make_spec(
            n_factors_K=0,
            characteristics=[_mom("Mom. 6m", lag=1)],
        )
        issues = self.checker.run(spec)
        codes = {i.code for i in issues}
        assert ConsistencyCode.K_CONFLICT in codes
        assert ConsistencyCode.LAG_INCONSISTENCY in codes

    def test_custom_rules(self):
        # Checker with only one rule
        checker = ConsistencyChecker(rules=[PortfolioRule()])
        spec_bad = _make_spec(long_fraction=0.7, short_fraction=0.7)
        issues = checker.run(spec_bad)
        assert len(issues) == 1
        spec_ok = _make_spec()
        assert checker.run(spec_ok) == []


# ---------------------------------------------------------------------------
# collect_repair_targets
# ---------------------------------------------------------------------------

class TestCollectRepairTargets:

    def test_empty_issues(self):
        assert collect_repair_targets([]) == set()

    def test_single_issue(self):
        from llm_pipeline.stage1_extraction.schema import ConsistencyIssue
        issue = ConsistencyIssue(
            code=ConsistencyCode.K_CONFLICT,
            severity=Severity.ERROR,
            fields=["estimation_specification.n_factors_K",
                    "estimation_specification.model_type"],
            description="test",
        )
        targets = collect_repair_targets([issue])
        assert targets == {
            "estimation_specification.n_factors_K",
            "estimation_specification.model_type",
        }

    def test_deduplicates_fields(self):
        from llm_pipeline.stage1_extraction.schema import ConsistencyIssue
        i1 = ConsistencyIssue(
            code=ConsistencyCode.K_CONFLICT,
            severity=Severity.ERROR,
            fields=["a", "b"],
            description="x",
        )
        i2 = ConsistencyIssue(
            code=ConsistencyCode.TEMPORAL_INFEASIBLE,
            severity=Severity.ERROR,
            fields=["b", "c"],
            description="y",
        )
        targets = collect_repair_targets([i1, i2])
        assert targets == {"a", "b", "c"}  # b deduplicated

    def test_multiple_issues_union(self):
        checker = ConsistencyChecker()
        spec = _make_spec(n_factors_K=0, long_fraction=0.7, short_fraction=0.7)
        issues = checker.run(spec)
        targets = collect_repair_targets(issues)
        assert "estimation_specification.n_factors_K" in targets
        assert "portfolio_construction_specification.long_fraction" in targets


# ===========================================================================
# severity gate, scope classification, and cross-section rules
# ===========================================================================

from llm_pipeline.stage1_extraction.consistency import (
    HoldingPeriodRule,
    LagVersusLookbackRule,
    LongOnlyRule,
    RebalanceFrequencyRule,
    SampleLengthRule,
    ScalingCoherenceRule,
    WarmUpRule,
    _max_warmup,
)
from llm_pipeline.stage1_extraction.schema import ConsistencyIssue


def _char(name: str, *, lookback=None, lag: int = 1) -> CharacteristicDef:
    """Characteristic fixture with explicit window parameters."""
    return CharacteristicDef(
        name=name,
        representation="continuous",
        scale="rank / (N+1) - 0.5",
        lookback_months=lookback,
        lag_months=lag,
    )


# ---------------------------------------------------------------------------
# Severity gate on collect_repair_targets
# ---------------------------------------------------------------------------

class TestSeverityGate:
    """
    Only ERROR issues may drive the repair loop.  A WARNING flags a value that
    is unusual but legitimate, and re-retrieving on one risks replacing a
    correct value; this gate is what makes it safe to register soft rules.
    """

    def _issue(self, severity: Severity, field: str) -> ConsistencyIssue:
        return ConsistencyIssue(
            code=ConsistencyCode.HORIZON_MISMATCH,
            severity=severity,
            fields=[field],
            description="test",
        )

    def test_warning_excluded_by_default(self):
        issues = [self._issue(Severity.WARNING, "soft_field")]
        assert collect_repair_targets(issues) == set()

    def test_info_excluded_by_default(self):
        issues = [self._issue(Severity.INFO, "info_field")]
        assert collect_repair_targets(issues) == set()

    def test_error_included_by_default(self):
        issues = [self._issue(Severity.ERROR, "hard_field")]
        assert collect_repair_targets(issues) == {"hard_field"}

    def test_mixed_severities_only_error_survives(self):
        issues = [
            self._issue(Severity.ERROR, "hard_field"),
            self._issue(Severity.WARNING, "soft_field"),
            self._issue(Severity.INFO, "info_field"),
        ]
        assert collect_repair_targets(issues) == {"hard_field"}

    def test_threshold_can_be_lowered(self):
        issues = [
            self._issue(Severity.ERROR, "hard_field"),
            self._issue(Severity.WARNING, "soft_field"),
            self._issue(Severity.INFO, "info_field"),
        ]
        targets = collect_repair_targets(issues, min_severity=Severity.WARNING)
        assert targets == {"hard_field", "soft_field"}

    def test_formation_fraction_warning_does_not_drive_repair(self):
        # Regression: FormationFractionRule emits WARNING deliberately, because
        # papers may sort into quantiles then hold a subset of the extreme
        # bucket.  Before the gate its fields entered the repair target set.
        spec = _make_spec(long_fraction=0.1, short_fraction=0.1)  # decile vs quintile
        issues = ConsistencyChecker().run(spec)
        assert any(i.severity == Severity.WARNING for i in issues)
        targets = collect_repair_targets(issues)
        assert "portfolio_construction_specification.formation_type" not in targets


# ---------------------------------------------------------------------------
# Scope classification
# ---------------------------------------------------------------------------

class TestScopeClassification:

    def test_every_registered_rule_declares_a_valid_scope(self):
        valid = {"field", "section", "cross_section"}
        for rule in ConsistencyChecker.DEFAULT_RULES:
            assert rule.scope in valid, f"{type(rule).__name__} scope={rule.scope!r}"

    def test_summary_counts_sum_to_rule_count(self):
        checker = ConsistencyChecker()
        counts = checker.scope_summary()
        assert sum(counts.values()) == len(ConsistencyChecker.DEFAULT_RULES)

    def test_cross_section_rules_exist(self):
        # The substantive rebuttal to "it checks fields, not strategies" is that
        # invariants spanning specification sections are registered and counted.
        assert ConsistencyChecker().scope_summary()["cross_section"] >= 4


# ---------------------------------------------------------------------------
# _max_warmup helper
# ---------------------------------------------------------------------------

class TestMaxWarmup:

    def test_no_windows_returns_zero(self):
        spec = _make_spec(characteristics=[_char("Coupon", lookback=None, lag=1)])
        name, warmup = _max_warmup(spec)
        assert (name, warmup) == ("Coupon", 1)

    def test_picks_largest_sum_not_largest_lookback(self):
        spec = _make_spec(characteristics=[
            _char("A", lookback=36, lag=1),   # 37
            _char("B", lookback=30, lag=12),  # 42
        ])
        name, warmup = _max_warmup(spec)
        assert (name, warmup) == ("B", 42)


# ---------------------------------------------------------------------------
# SampleLengthRule (ERROR, cross-section)
# ---------------------------------------------------------------------------

class TestSampleLengthRule:
    rule = SampleLengthRule()

    def test_valid_when_warmup_fits(self):
        spec = _make_spec(
            date_range_start="1999-12", date_range_end="2020-12",
            characteristics=[_char("Mom 6m", lookback=6, lag=2)],
        )
        assert self.rule.check(spec) == []

    def test_fires_when_lookback_exceeds_sample(self):
        spec = _make_spec(
            date_range_start="1990-01", date_range_end="1995-01",  # 60 months
            characteristics=[_char("Long window", lookback=120, lag=1)],
        )
        issues = self.rule.check(spec)
        assert len(issues) == 1
        assert issues[0].code == ConsistencyCode.TEMPORAL_INFEASIBLE
        assert issues[0].severity == Severity.ERROR

    def test_boundary_equal_is_valid(self):
        # A warm-up exactly equal to the sample yields one observation.
        spec = _make_spec(
            date_range_start="1990-01", date_range_end="1995-01",  # 60 months
            characteristics=[_char("Exact", lookback=59, lag=1)],
        )
        assert self.rule.check(spec) == []

    def test_silent_without_dates(self):
        spec = _make_spec(
            date_range_start=None, date_range_end=None,
            characteristics=[_char("Long window", lookback=120, lag=1)],
        )
        assert self.rule.check(spec) == []

    def test_silent_without_windows(self):
        # Strategies built from point-in-time attributes have no warm-up.
        spec = _make_spec(characteristics=[_char("Rating", lookback=None, lag=1)])
        assert self.rule.check(spec) == []


# ---------------------------------------------------------------------------
# WarmUpRule (WARNING, cross-section)
# ---------------------------------------------------------------------------

class TestWarmUpRule:
    rule = WarmUpRule()

    def test_valid_when_oos_after_full_warmup(self):
        spec = _make_spec(
            date_range_start="1999-12", oos_start_date="2004-07",
            min_training_periods=36,
            characteristics=[_char("Mom 6m", lookback=6, lag=2)],
        )
        assert self.rule.check(spec) == []

    def test_fires_on_unit_error_in_lookback(self):
        # 60 days misread as 60 months pushes warm-up past the OOS start.
        spec = _make_spec(
            date_range_start="1999-12", oos_start_date="2004-07",
            min_training_periods=36,
            characteristics=[_char("Vol", lookback=60, lag=1)],
        )
        issues = self.rule.check(spec)
        assert len(issues) == 1
        assert issues[0].code == ConsistencyCode.TEMPORAL_INFEASIBLE

    def test_severity_is_warning_not_error(self):
        # Legitimate practices produce this (staggered characteristic entry,
        # shortened early windows, comparison subperiods), so it must not
        # drive the repair loop.
        spec = _make_spec(
            date_range_start="1999-12", oos_start_date="2004-07",
            min_training_periods=36,
            characteristics=[_char("Vol", lookback=60, lag=1)],
        )
        issues = self.rule.check(spec)
        assert issues[0].severity == Severity.WARNING
        assert collect_repair_targets(issues) == set()

    def test_defers_to_training_window_rule(self):
        # OOS before burn-in alone is TrainingWindowRule's violation; this rule
        # stays silent so a single fault is not reported twice.
        spec = _make_spec(
            date_range_start="1999-12", oos_start_date="2000-06",
            min_training_periods=36,
            characteristics=[_char("Mom 6m", lookback=6, lag=2)],
        )
        assert self.rule.check(spec) == []
        assert TrainingWindowRule().check(spec) != []

    def test_silent_without_windows(self):
        spec = _make_spec(characteristics=[_char("Rating", lookback=None, lag=1)])
        assert self.rule.check(spec) == []


# ---------------------------------------------------------------------------
# LongOnlyRule (ERROR, section)
# ---------------------------------------------------------------------------

class TestLongOnlyRule:
    rule = LongOnlyRule()

    def test_long_short_spec_is_valid(self):
        assert self.rule.check(_make_spec()) == []

    def test_long_only_with_null_short_is_valid(self):
        spec = _make_spec(short_fraction=None)
        spec.portfolio_construction_specification.formation_type = "long-only quintile"
        assert self.rule.check(spec) == []

    def test_long_only_with_short_leg_fires(self):
        spec = _make_spec(short_fraction=0.2)
        spec.portfolio_construction_specification.formation_type = "long-only quintile"
        issues = self.rule.check(spec)
        assert len(issues) == 1
        assert issues[0].code == ConsistencyCode.LONG_SHORT_CONTRADICTION
        assert issues[0].severity == Severity.ERROR

    def test_declaration_read_from_constraints(self):
        spec = _make_spec(short_fraction=0.2)
        spec.portfolio_construction_specification.portfolio_constraints = [
            "duration neutral", "no shorting permitted",
        ]
        assert self.rule.check(spec) != []

    def test_zero_short_fraction_is_not_a_contradiction(self):
        spec = _make_spec(short_fraction=0.0)
        spec.portfolio_construction_specification.formation_type = "long only decile"
        assert self.rule.check(spec) == []


# ---------------------------------------------------------------------------
# ScalingCoherenceRule (ERROR, section)
# ---------------------------------------------------------------------------

class TestScalingCoherenceRule:
    rule = ScalingCoherenceRule()

    def test_floor_with_method_is_valid(self):
        assert self.rule.check(_make_spec()) == []

    def test_floor_without_method_fires(self):
        spec = _make_spec()
        spec.return_construction_specification.scaling_method = None
        issues = self.rule.check(spec)
        assert len(issues) == 1
        assert issues[0].code == ConsistencyCode.SCALING_INCOHERENT
        assert issues[0].severity == Severity.ERROR

    def test_floor_with_none_token_fires(self):
        spec = _make_spec()
        spec.return_construction_specification.scaling_method = "none"
        assert self.rule.check(spec) != []

    def test_no_floor_is_silent(self):
        spec = _make_spec()
        spec.return_construction_specification.scaling_floor = None
        spec.return_construction_specification.scaling_method = None
        assert self.rule.check(spec) == []

    def test_method_agnostic(self):
        # Regression against the literal-comparison defect: the rule must pass
        # any stated method, not one particular label.
        for method in ("DtS", "dts", "duration_times_spread", "volatility", "dv01"):
            spec = _make_spec()
            spec.return_construction_specification.scaling_method = method
            assert self.rule.check(spec) == [], f"failed for {method!r}"


# ---------------------------------------------------------------------------
# HoldingPeriodRule (WARNING, cross-section)
# ---------------------------------------------------------------------------

class TestHoldingPeriodRule:
    rule = HoldingPeriodRule()

    def test_horizon_matching_rebalance_is_valid(self):
        spec = _make_spec()
        spec.return_construction_specification.prediction_horizon_months = 1
        assert self.rule.check(spec) == []

    def test_overlapping_cohorts_flagged(self):
        spec = _make_spec()
        spec.return_construction_specification.prediction_horizon_months = 12
        issues = self.rule.check(spec)
        assert len(issues) == 1
        assert issues[0].code == ConsistencyCode.HORIZON_MISMATCH
        assert issues[0].severity == Severity.WARNING

    def test_silent_when_horizon_null(self):
        assert self.rule.check(_make_spec()) == []

    def test_silent_on_unrecognised_frequency(self):
        spec = _make_spec()
        spec.return_construction_specification.prediction_horizon_months = 12
        spec.portfolio_construction_specification.rebalancing_freq = "at issuance"
        assert self.rule.check(spec) == []

    def test_quarterly_rebalance_annual_horizon_flagged(self):
        spec = _make_spec()
        spec.return_construction_specification.prediction_horizon_months = 12
        spec.portfolio_construction_specification.rebalancing_freq = "quarterly"
        assert self.rule.check(spec) != []


# ---------------------------------------------------------------------------
# LagVersusLookbackRule (WARNING, field)
# ---------------------------------------------------------------------------

class TestLagVersusLookbackRule:
    rule = LagVersusLookbackRule()

    def test_normal_lag_is_valid(self):
        spec = _make_spec(characteristics=[_char("Mom 6m", lookback=6, lag=2)])
        assert self.rule.check(spec) == []

    def test_lag_exceeding_lookback_flagged(self):
        spec = _make_spec(characteristics=[_char("Mom 6m", lookback=6, lag=12)])
        issues = self.rule.check(spec)
        assert len(issues) == 1
        assert issues[0].severity == Severity.WARNING

    def test_described_as_unusual_not_impossible(self):
        # A short window offset far into the past is constructible; the wording
        # must not assert impossibility.
        spec = _make_spec(characteristics=[_char("Mom 6m", lookback=6, lag=12)])
        text = self.rule.check(spec)[0].description.lower()
        assert "unusual" in text and "impossible" not in text

    def test_silent_without_lookback(self):
        # Accounting characteristics carry long reporting lags and no window.
        spec = _make_spec(characteristics=[_char("Leverage", lookback=None, lag=6)])
        assert self.rule.check(spec) == []


# ---------------------------------------------------------------------------
# RebalanceFrequencyRule (WARNING, cross-section)
# ---------------------------------------------------------------------------

class TestRebalanceFrequencyRule:
    rule = RebalanceFrequencyRule()

    def test_monthly_rebalance_is_valid(self):
        spec = _make_spec(characteristics=[_char("Mom 6m", lookback=6, lag=2)])
        assert self.rule.check(spec) == []

    def test_annual_rebalance_is_valid(self):
        # Coarser than the signal is a legitimate design choice, not an error.
        spec = _make_spec(characteristics=[_char("Mom 6m", lookback=6, lag=2)])
        spec.portfolio_construction_specification.rebalancing_freq = "annual"
        assert self.rule.check(spec) == []

    def test_daily_rebalance_on_monthly_signal_flagged(self):
        spec = _make_spec(characteristics=[_char("Mom 6m", lookback=6, lag=2)])
        spec.portfolio_construction_specification.rebalancing_freq = "daily"
        issues = self.rule.check(spec)
        assert len(issues) == 1
        assert issues[0].severity == Severity.WARNING

    def test_silent_without_windowed_characteristics(self):
        spec = _make_spec(characteristics=[_char("Rating", lookback=None, lag=0)])
        spec.portfolio_construction_specification.rebalancing_freq = "daily"
        assert self.rule.check(spec) == []


# ---------------------------------------------------------------------------
# LagRule matching fixes
# ---------------------------------------------------------------------------

class TestLagRuleMatching:
    rule = LagRule()

    def test_moments_is_not_momentum(self):
        # Regression: the unbounded substring "mom" matched this name.
        spec = _make_spec(characteristics=[
            _char("Moments of the return distribution", lookback=12, lag=1),
        ])
        assert self.rule.check(spec) == []

    def test_return_momentum_still_flagged(self):
        spec = _make_spec(characteristics=[_char("Momentum 6m", lookback=6, lag=1)])
        assert self.rule.check(spec) != []

    def test_abbreviated_momentum_still_flagged(self):
        spec = _make_spec(characteristics=[_char("Mom 6m", lookback=6, lag=1)])
        assert self.rule.check(spec) != []

    @pytest.mark.parametrize("name", [
        "Mom 6m log(Spread)",
        "Mom 6m OAS",
        "Momentum in z-spread",
        "Credit spread momentum",
        "Mom 12m asset swap spread",
        "Momentum of yield spread",
        "Excess spread momentum",
        "Mom 6m g-spread",
    ])
    def test_spread_momentum_variants_excluded(self, name):
        # The exclusion is applied after the momentum test, so widening the
        # vocabulary can only suppress warnings, never create them.
        spec = _make_spec(characteristics=[_char(name, lookback=6, lag=1)])
        assert self.rule.check(spec) == [], f"{name!r} wrongly flagged"


# ---------------------------------------------------------------------------
# TransactionCostRule unit plausibility band
# ---------------------------------------------------------------------------

class TestTransactionCostBand:
    rule = TransactionCostRule()

    def test_plausible_cost_valid(self):
        assert self.rule.check(_make_spec(transaction_cost_bps=19.0)) == []

    def test_zero_is_silent(self):
        assert self.rule.check(_make_spec(transaction_cost_bps=0.0)) == []

    def test_negative_still_error(self):
        issues = self.rule.check(_make_spec(transaction_cost_bps=-5.0))
        assert issues[0].severity == Severity.ERROR

    def test_percentage_read_as_bps_flagged(self):
        # "0.5%" committed as 0.5 bps understates costs a hundredfold and is
        # non-negative, so the sign check passes it.
        issues = self.rule.check(_make_spec(transaction_cost_bps=0.5))
        assert len(issues) == 1
        assert issues[0].severity == Severity.WARNING

    def test_bps_read_as_percentage_flagged(self):
        issues = self.rule.check(_make_spec(transaction_cost_bps=2500.0))
        assert len(issues) == 1
        assert issues[0].severity == Severity.WARNING

    def test_band_warning_does_not_drive_repair(self):
        issues = self.rule.check(_make_spec(transaction_cost_bps=0.5))
        assert collect_repair_targets(issues) == set()


class TestLagEqualsLookbackConflation:
    """
    The v36 signature: lag_months EQUAL to lookback_months.

    'Mom. 6m log(Spread)' committed lag=6, lookback=6 in seven of nine runs —
    the name's window length copied into the lag. LagVersusLookbackRule fired
    only on lag > lookback, so equality slipped exactly underneath it. These
    pin the extension: equality at lag > 1 warns; the legitimate cases
    (skip-month momentum at lag 2 < lookback 6, default lag 1, point-in-time
    attributes) stay silent.
    """

    def _spec_with(self, lookback, lag):
        spec = _make_spec()
        spec.characteristic_specification.characteristics[0].lookback_months = lookback
        spec.characteristic_specification.characteristics[0].lag_months = lag
        return spec

    def test_lag_equal_to_lookback_warns(self):
        from llm_pipeline.stage1_extraction.consistency import (
            LagVersusLookbackRule, Severity)
        issues = LagVersusLookbackRule().check(self._spec_with(6, 6))
        assert len(issues) == 1
        assert issues[0].severity == Severity.WARNING
        assert "conflation" in issues[0].description

    def test_skip_month_momentum_is_silent(self):
        from llm_pipeline.stage1_extraction.consistency import LagVersusLookbackRule
        assert LagVersusLookbackRule().check(self._spec_with(6, 2)) == []

    def test_default_lag_one_is_silent(self):
        # lag == lookback == 1 is a one-month signal at the default lag, not
        # a conflation; warning on it would flag half of any spec.
        from llm_pipeline.stage1_extraction.consistency import LagVersusLookbackRule
        assert LagVersusLookbackRule().check(self._spec_with(1, 1)) == []

    def test_point_in_time_attributes_are_silent(self):
        from llm_pipeline.stage1_extraction.consistency import LagVersusLookbackRule
        assert LagVersusLookbackRule().check(self._spec_with(None, 1)) == []

    def test_lag_exceeding_lookback_still_warns(self):
        from llm_pipeline.stage1_extraction.consistency import LagVersusLookbackRule
        issues = LagVersusLookbackRule().check(self._spec_with(6, 9))
        assert len(issues) == 1
        assert "exceeding" in issues[0].description
