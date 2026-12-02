"""
Semantic consistency checker for Stage 1 extraction.

Runs deterministic logical checks on an extracted StrategySpec to detect
internal inconsistencies that cannot be caught by schema validation alone.
No retrieval, no LLM, no provenance — pure logic on the StrategySpec values.

Architecture
------------
ConsistencyChecker executes a list of ConsistencyRule subclasses, each
responsible for one class of semantic invariant.  Each rule exposes:

    check(spec: StrategySpec) -> list[ConsistencyIssue]

Empty list means the rule's invariant holds; otherwise one or more
ConsistencyIssue objects describe each detected violation.

collect_repair_targets(issues) converts a list of ConsistencyIssue objects
into the set of field tokens fed to the agentic repair loop, alongside the
output of check_coverage.

Integration point in extract.py (run_agentic_loop):

    coverage_targets  = check_coverage(spec)           # null fields
    issues            = checker.run(spec)               # inconsistencies
    consistency_targets = collect_repair_targets(issues)
    repair_targets    = list(coverage_targets | consistency_targets)
    if not repair_targets:
        break  # converged

Design notes
------------
- Rules are domain-agnostic at the framework level; only the rule logic
  itself contains finance-specific knowledge.
- Rules that cannot fire for papers without the relevant fields simply
  return [] when those fields are null.
- Each rule carries a documented invariant so code and dissertation align.
- Codes are stable identifiers; descriptions are human-readable only.

Generalisation note
-------------------
The ConsistencyRule / ConsistencyChecker framework is domain-independent.
Any empirical paper processed by the pipeline can have its own rule set
added without changing the base classes or the integration point.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from typing import Any, Optional

from llm_pipeline.stage1_extraction.schema import (
    ConsistencyCode,
    ConsistencyIssue,
    EvidenceConflict,
    FieldEvidence,
    Severity,
    StrategySpec,
)

# ---------------------------------------------------------------------------
# Base class
# ---------------------------------------------------------------------------


class ConsistencyRule(ABC):
    """
    Abstract base for all semantic consistency rules.

    Subclasses implement check and return [] on a valid spec.
    All rules are stateless: no side effects, no shared state.

    Scope
    -----
    Every rule declares the breadth of the invariant it enforces.  This is a
    reporting classification only; the checker treats all rules identically.

        "field"         one value judged against its own admissible range
                        (e.g. K must be positive).
        "section"       a relation between values inside one specification
                        section (e.g. a scaling floor requires a method).
        "cross_section" a relation spanning specification sections, i.e. an
                        invariant of the strategy rather than of a value
                        (e.g. characteristic warm-up must fit in the sample).

    The distinction answers the criticism that a rule set checks field
    validity rather than strategy validity: cross-section rules are precisely
    the strategy-level invariants, and the grouped summary reports how many of
    each class are enforced.
    """

    #: Reporting scope: "field", "section", or "cross_section".  See class doc.
    scope: str = "field"

    @abstractmethod
    def check(self, spec: StrategySpec) -> list[ConsistencyIssue]:
        """
        Check one semantic invariant against the extracted StrategySpec.

        Returns
        -------
        list[ConsistencyIssue]
            Empty if the invariant holds.  One or more issues otherwise.
        """


# ---------------------------------------------------------------------------
# Rule implementations
# ---------------------------------------------------------------------------


class KRule(ConsistencyRule):
    """
    Invariant: if n_factors_K is specified, it must be a positive integer (>= 1).

    Rationale: n_factors_K is Optional — papers that do not use a factor
    decomposition (OLS, Fama-MacBeth, portfolio sorts) legitimately omit it
    and n_factors_K will be None.  But when K *is* specified, any value <= 0
    is semantically invalid: you cannot have zero or negative factors.

    This check is completely model-agnostic.  It does not gate on model_type;
    the invariant "K must be positive if present" holds across all factor
    models (IPCA, PCA, PLS, dynamic factor models, etc.).

    Direction: this rule checks only that a stated K is admissible.  The
    converse — a factor-model strategy_family with K absent — is a missing
    required field and is handled as conditional coverage in agentic.py, so
    that it becomes a retrieval target rather than a report-only issue.
    """

    scope = "field"

    def check(self, spec: StrategySpec) -> list[ConsistencyIssue]:
        k = spec.estimation_specification.n_factors_K
        if k is not None and k <= 0:
            return [
                ConsistencyIssue(
                    code=ConsistencyCode.K_CONFLICT,
                    severity=Severity.ERROR,
                    fields=["estimation_specification.n_factors_K"],
                    description=(
                        f"n_factors_K is {k!r}, which is not a positive integer. "
                        "When specified, n_factors_K must be >= 1."
                    ),
                )
            ]
        return []


class LagRule(ConsistencyRule):
    """
    Invariant: return-momentum characteristics must have lag_months >= 2
    (skip-month convention).

    Rationale: return-momentum signals (e.g. "N-M momentum of bond/stock
    returns") are computed over a look-back window ending one month before
    the portfolio formation date to avoid microstructure biases (Jegadeesh
    and Titman, 1993).  A lag of 0 or 1 for a return-momentum characteristic
    is almost certainly an extraction error and would introduce look-ahead
    bias into the backtest.

    Scope: applies only to RETURN momentum (on prices or returns), not spread
    momentum.  Spread-momentum characteristics (e.g. "Mom. 6m log(Spread)")
    measure the change in credit spread level, which uses a different
    convention (typically lag=1) and must not be flagged.

    Finance-specific note: the distinction between return momentum and spread
    momentum matters because the two signal types enter the strategy via the
    same schema field but carry different lag conventions.  The rule uses a
    heuristic exclusion for spread-related naming.  A future schema addition
    of CharacteristicCategory would allow a cleaner semantic check.

    Matching notes
    --------------
    The momentum test is word-bounded.  An unbounded substring test on "mom"
    also matches names such as "Moments of the return distribution", which are
    not momentum signals at all.

    The spread vocabulary is deliberately generous.  It is applied as an
    exclusion after the momentum test, so widening it can only suppress
    warnings and never create them; a term that fails to match at worst leaves
    the previous behaviour unchanged.  Papers name the same quantity in many
    ways (option-adjusted, z-, g-, i-, asset-swap, yield, credit, excess), so
    a narrow set would flag spread momentum in any paper not using the two or
    three spellings a single source happened to prefer.
    """

    _MOMENTUM_RE = re.compile(r'\b(mom|momentum)\b', re.IGNORECASE)
    # Spread-related terms that indicate spread momentum rather than return
    # momentum.  Characteristics containing these terms are excluded from the
    # skip-month lag check even if a momentum keyword is also present.
    _SPREAD_EXCLUSIONS  = frozenset({
        "spread", "oas", "option-adjusted", "option adjusted",
        "z-spread", "zspread", "g-spread", "i-spread",
        "asset swap", "asw", "yield spread", "credit spread",
        "excess spread", "spread duration", "spread slope",
    })

    scope = "field"

    def check(self, spec: StrategySpec) -> list[ConsistencyIssue]:
        issues: list[ConsistencyIssue] = []
        chars = spec.characteristic_specification.characteristics
        for c in chars:
            name_lower = c.name.lower()
            is_momentum = bool(self._MOMENTUM_RE.search(name_lower))
            is_spread   = any(kw in name_lower for kw in self._SPREAD_EXCLUSIONS)
            # Spread-momentum signals use lag=1 by convention; exclude them.
            if is_momentum and not is_spread and c.lag_months is not None and c.lag_months < 2:
                issues.append(
                    ConsistencyIssue(
                        code=ConsistencyCode.LAG_INCONSISTENCY,
                        severity=Severity.WARNING,
                        fields=[f"characteristic[{c.name}].lag_months"],
                        description=(
                            f"'{c.name}' appears to be a return-momentum characteristic "
                            f"but has lag_months={c.lag_months}. "
                            "Return-momentum signals use the skip-month convention "
                            "(lag_months >= 2) to avoid microstructure biases."
                        ),
                    )
                )
        return issues


class TrainingWindowRule(ConsistencyRule):
    """
    Invariant: the OOS evaluation window cannot start before the minimum
    training burn-in period is complete.

    Specifically: if date_range_start, min_training_periods, and oos_start_date
    are all non-null, then:

        oos_start_date >= date_range_start + min_training_periods months

    Rationale: an out-of-sample model requires min_training_periods months of
    data before it can produce an OOS prediction.  An evaluation window start
    before this point would mean the model is being evaluated on in-sample
    data, producing inflated OOS metrics.

    Note: oos_start_date may legitimately be well after the burn-in end (e.g.
    for cross-model comparability), so only the strict violation (oos before
    burn-in) is flagged.

    Field caveat: oos_start_date holds an evaluation window stated as a
    calendar date, which the Stage 1 / Stage 2 contract (3.1) notes may belong
    to a comparison exercise rather than the primary analysis.  The invariant
    holds regardless — any evaluation window lies after burn-in — but the rule
    should not be described as validating the primary out-of-sample boundary,
    which Stage 2 derives arithmetically instead.
    """

    scope = "cross_section"

    _ISO_RE = re.compile(r"^(\d{4})-(\d{2})$")

    @staticmethod
    def _to_months(iso: str) -> int | None:
        """Convert 'YYYY-MM' to total months since year 0."""
        m = TrainingWindowRule._ISO_RE.match(iso)
        if not m:
            return None
        return int(m.group(1)) * 12 + int(m.group(2))

    def check(self, spec: StrategySpec) -> list[ConsistencyIssue]:
        ds = spec.data_specification
        es = spec.estimation_specification
        ev = spec.evaluation_specification

        start = ds.date_range_start
        burn_in = es.min_training_periods
        oos_start = ev.oos_start_date

        if start is None or burn_in is None or oos_start is None:
            return []  # cannot check without all three values

        start_months = self._to_months(start)
        oos_months = self._to_months(oos_start)
        if start_months is None or oos_months is None:
            return []  # malformed date strings; skip

        earliest_oos = start_months + burn_in
        if oos_months < earliest_oos:
            earliest_str = f"{earliest_oos // 12:04d}-{earliest_oos % 12:02d}"
            return [
                ConsistencyIssue(
                    code=ConsistencyCode.TRAINING_WINDOW_MISMATCH,
                    severity=Severity.ERROR,
                    fields=[
                        "evaluation_specification.oos_start_date",
                        "data_specification.date_range_start",
                        "estimation_specification.min_training_periods",
                    ],
                    description=(
                        f"oos_start_date '{oos_start}' is before the earliest "
                        f"possible OOS date '{earliest_str}' "
                        f"(date_range_start '{start}' + "
                        f"min_training_periods {burn_in} months). "
                        "The evaluation window starts before burn-in is complete."
                    ),
                )
            ]
        return []


class TransactionCostRule(ConsistencyRule):
    """
    Invariants on transaction_cost_bps: non-negativity, and unit plausibility.

    Non-negativity (ERROR): a negative transaction cost is not economically
    meaningful in a net-return calculation.

    Unit plausibility (WARNING): the realistic extraction error in this field
    is not a sign flip but a unit confusion.  A paper writing "0.5%" whose
    figure is committed as 0.5 into a field denominated in basis points
    understates costs by two orders of magnitude, and the resulting value is
    non-negative, so the sign check passes it.  Because that error propagates
    directly into every net performance metric, a value outside the range
    observed in the transaction-cost literature is worth flagging.

    The band is deliberately wide.  It is not a claim about what costs should
    be, only about which magnitudes indicate a units error: a cost below one
    basis point or above five hundred is far more likely to be a percentage
    figure recorded as basis points, or the reverse, than a genuine estimate.

    WARNING rather than ERROR because a paper may legitimately state an
    unusual figure, and because the value is not unexecutable.  Zero is
    permitted and silent: papers explicitly set it for gross-return analysis.
    """

    scope = "field"

    _IMPLAUSIBLE_LOW  = 1.0     # below 1 bp
    _IMPLAUSIBLE_HIGH = 500.0   # above 500 bps

    def check(self, spec: StrategySpec) -> list[ConsistencyIssue]:
        tc = spec.evaluation_specification.transaction_cost_bps
        if tc is None:
            return []
        if tc < 0:
            return [
                ConsistencyIssue(
                    code=ConsistencyCode.TRANSACTION_COST_INCONSISTENT,
                    severity=Severity.ERROR,
                    fields=["evaluation_specification.transaction_cost_bps"],
                    description=(
                        f"transaction_cost_bps is {tc}, which is negative. "
                        "Transaction costs must be >= 0 bps."
                    ),
                )
            ]
        if tc == 0:
            return []  # explicit gross-return analysis
        if tc < self._IMPLAUSIBLE_LOW or tc > self._IMPLAUSIBLE_HIGH:
            return [
                ConsistencyIssue(
                    code=ConsistencyCode.TRANSACTION_COST_INCONSISTENT,
                    severity=Severity.WARNING,
                    fields=["evaluation_specification.transaction_cost_bps"],
                    description=(
                        f"transaction_cost_bps is {tc}, outside the plausible "
                        f"range [{self._IMPLAUSIBLE_LOW}, "
                        f"{self._IMPLAUSIBLE_HIGH}] bps. A percentage figure "
                        "recorded as basis points, or the reverse, is the most "
                        "common cause; verify the stated unit."
                    ),
                )
            ]
        return []


class PortfolioRule(ConsistencyRule):
    """
    Invariant: long_fraction + short_fraction must not exceed 1.0.

    Rationale: in a long-short portfolio the combined allocated fraction of
    the universe cannot exceed 100%.  long_fraction=0.2, short_fraction=0.2
    (top and bottom quintile) is valid.  long_fraction=0.6, short_fraction=0.6
    is not: it would mean assigning 120% of the universe to positions, which
    is undefined for this strategy type.

    Semantics: the fractions are fractions of the UNIVERSE, not capital
    weights.  Under a leverage interpretation a 130/30 mandate would carry
    1.3 and 0.3 and violate the sum, which is why the schema documents these
    as universe fractions and why this invariant must not be read as a claim
    about gross exposure.
    """

    scope = "section"

    def check(self, spec: StrategySpec) -> list[ConsistencyIssue]:
        pc = spec.portfolio_construction_specification
        lf = pc.long_fraction
        sf = pc.short_fraction
        if sf is None:  # long-only strategy: no short leg to sum
            return []
        if lf + sf > 1.0 + 1e-9:  # small tolerance for floating-point
            return [
                ConsistencyIssue(
                    code=ConsistencyCode.PORTFOLIO_RULE_INVALID,
                    severity=Severity.ERROR,
                    fields=[
                        "portfolio_construction_specification.long_fraction",
                        "portfolio_construction_specification.short_fraction",
                    ],
                    description=(
                        f"long_fraction ({lf}) + short_fraction ({sf}) = "
                        f"{lf + sf:.4f}, which exceeds 1.0. "
                        "Portfolio allocations cannot sum to more than 100%."
                    ),
                )
            ]
        return []


class FormationFractionRule(ConsistencyRule):
    """
    Invariant: a named quantile formation implies its corresponding fraction.

    Rationale: 'quintile' means fifths, so the extreme leg is 0.2 of the
    universe; 'decile' means 0.1; 'tercile' or 'tertile' roughly 0.333;
    'quartile' 0.25. If formation_type names a quantile scheme but the
    fractions disagree with it, one of the two was misread — the pair is
    internally incoherent even though each value is individually plausible.

    WARNING rather than ERROR: some papers sort into quantiles but then hold
    a subset of the extreme bucket, so a genuine mismatch is possible. The
    rule flags the incoherence for inspection rather than rejecting the spec.

    Formation types that do not name a quantile scheme (e.g. a top-N or
    threshold rule) are skipped: no implied fraction exists.
    """

    scope = "section"

    _IMPLIED_FRACTION: dict[str, float] = {
        "tercile": 1 / 3, "tertile": 1 / 3, "third": 1 / 3,
        "quartile": 0.25,
        "quintile": 0.20,
        "decile": 0.10,
        "vigintile": 0.05,
    }

    def check(self, spec: StrategySpec) -> list[ConsistencyIssue]:
        pc = spec.portfolio_construction_specification
        ft = (pc.formation_type or "").strip().lower()
        implied = next(
            (v for k, v in self._IMPLIED_FRACTION.items() if k in ft), None
        )
        if implied is None:
            return []

        issues: list[ConsistencyIssue] = []
        for name, value in (("long_fraction", pc.long_fraction),
                            ("short_fraction", pc.short_fraction)):
            if value is None:
                continue
            # Tolerance covers rounding of thirds (0.33 vs 0.3333).
            if abs(value - implied) > 0.02:
                issues.append(
                    ConsistencyIssue(
                        code=ConsistencyCode.PORTFOLIO_RULE_INVALID,
                        severity=Severity.WARNING,
                        fields=[
                            "portfolio_construction_specification.formation_type",
                            f"portfolio_construction_specification.{name}",
                        ],
                        description=(
                            f"formation_type is {pc.formation_type!r}, which implies a "
                            f"leg fraction of about {implied:.3f}, but {name} is "
                            f"{value}. One of the two values may have been misread; "
                            "verify against the paper."
                        ),
                    )
                )
        return issues


def _max_warmup(spec: StrategySpec) -> tuple[Optional[str], int]:
    """
    Return the characteristic requiring the most history, and that requirement.

    A characteristic's warm-up is lookback_months + lag_months: the window it
    aggregates, plus the offset between the end of that window and the return
    period.  Both are counted because both must elapse before the first value
    of that characteristic exists.

    Returns (None, 0) when no characteristic states a window, which is the
    case for strategies built entirely from point-in-time attributes.
    """
    worst_name: Optional[str] = None
    worst: int = 0
    for c in spec.characteristic_specification.characteristics:
        warmup = (c.lookback_months or 0) + (c.lag_months or 0)
        if warmup > worst:
            worst_name, worst = c.name, warmup
    return worst_name, worst


class SampleLengthRule(ConsistencyRule):
    """
    Invariant: no characteristic may require more history than the sample holds.

    A characteristic with a lookback of L months and a lag of G months has its
    first computable value G + L months after the sample begins.  If that
    exceeds the sample's own length, the characteristic has zero observations
    and the strategy cannot be run at all.

    This is a hard invariant with no methodological exception.  Unlike a
    warm-up that merely delays the first observation, a warm-up exceeding the
    entire sample leaves nothing to delay to: no shortened-window convention,
    staggered entry, or expanding-window practice can produce an observation
    from data that does not exist.  One of the three values was therefore
    misread, and ERROR severity is warranted so the repair loop revisits them.

    Generality: fires for any strategy whose signals aggregate history.
    Papers stating no windows yield no maximum and the rule returns [].
    """

    scope = "cross_section"

    def check(self, spec: StrategySpec) -> list[ConsistencyIssue]:
        ds = spec.data_specification
        start, end = ds.date_range_start, ds.date_range_end
        if start is None or end is None:
            return []
        s = TrainingWindowRule._to_months(start)
        e = TrainingWindowRule._to_months(end)
        if s is None or e is None:
            return []  # malformed date strings; skip
        sample_months = e - s
        worst_name, worst_warmup = _max_warmup(spec)
        if worst_name is None or worst_warmup <= sample_months:
            return []
        return [
            ConsistencyIssue(
                code=ConsistencyCode.TEMPORAL_INFEASIBLE,
                severity=Severity.ERROR,
                fields=[
                    f"characteristic[{worst_name}].lookback_months",
                    "data_specification.date_range_start",
                    "data_specification.date_range_end",
                ],
                description=(
                    f"'{worst_name}' requires {worst_warmup} months of history "
                    f"(lookback plus lag), but the stated sample '{start}' to "
                    f"'{end}' spans only {sample_months} months. No observation "
                    "of this characteristic is computable within the sample."
                ),
            )
        ]


class WarmUpRule(ConsistencyRule):
    """
    Invariant (soft): the evaluation window should begin after both the
    estimation burn-in and the longest characteristic warm-up have elapsed.

    TrainingWindowRule counts min_training_periods only.  But a model needs
    that many observations, and each observation needs its characteristics
    computed first, so the fully-loaded earliest date is

        date_range_start + max(lookback + lag) + min_training_periods

    WARNING, not ERROR, and the distinction from SampleLengthRule matters.
    Exceeding the whole sample is impossible; beginning evaluation before the
    fully-loaded date is merely unusual, because several legitimate practices
    produce it: a long-window characteristic may enter the panel later than
    its peers, an expanding-window implementation may compute a characteristic
    from whatever history is available subject to a minimum, and the stated
    oos_start_date may belong to a comparison subperiod (contract 3.1).
    Driving the repair loop on any of these would risk replacing a correct
    value, so the rule reports and does not repair.

    Its purpose is detecting unit errors in window lengths: a lookback read as
    60 months where the paper states 60 days pushes warm-up past any plausible
    evaluation start.

    Defers to TrainingWindowRule where that rule already fires, so a single
    violation is not reported twice.
    """

    scope = "cross_section"

    def check(self, spec: StrategySpec) -> list[ConsistencyIssue]:
        ds = spec.data_specification
        es = spec.estimation_specification
        ev = spec.evaluation_specification

        if ds.date_range_start is None or ev.oos_start_date is None:
            return []
        s = TrainingWindowRule._to_months(ds.date_range_start)
        o = TrainingWindowRule._to_months(ev.oos_start_date)
        if s is None or o is None:
            return []

        burn_in = es.min_training_periods or 0
        _, warmup = _max_warmup(spec)
        if warmup == 0:
            return []  # nothing beyond what TrainingWindowRule already checks

        earliest = s + warmup + burn_in
        if o >= earliest:
            return []
        if burn_in and o < s + burn_in:
            return []  # TrainingWindowRule reports this violation already

        return [
            ConsistencyIssue(
                code=ConsistencyCode.TEMPORAL_INFEASIBLE,
                severity=Severity.WARNING,
                fields=[
                    "evaluation_specification.oos_start_date",
                    "data_specification.date_range_start",
                    "estimation_specification.min_training_periods",
                ],
                description=(
                    f"oos_start_date '{ev.oos_start_date}' precedes the fully "
                    f"loaded earliest date "
                    f"'{earliest // 12:04d}-{earliest % 12:02d}' (sample start "
                    f"plus {warmup} months of characteristic warm-up plus "
                    f"{burn_in} months of burn-in). Verify the window lengths; "
                    "a length stated in days or years may have been recorded "
                    "as months."
                ),
            )
        ]


class LongOnlyRule(ConsistencyRule):
    """
    Invariant: a long-only construction has no short leg.

    short_fraction is Optional, with None meaning no short leg.  A
    specification that describes itself as long-only while carrying a positive
    short_fraction asserts both that there is no short leg and that there is
    one, so one of the two statements was misread.

    The long-only declaration is read from formation_type, weighting and
    portfolio_constraints together, because papers state it in any of the
    three and the schema does not carry a dedicated flag.
    """

    scope = "section"

    _LONG_ONLY = (
        "long-only", "long only", "longonly",
        "no short", "no shorting", "without shorting",
        "unlevered long",
    )

    def check(self, spec: StrategySpec) -> list[ConsistencyIssue]:
        pc = spec.portfolio_construction_specification
        haystack = " ".join(
            filter(
                None,
                [
                    pc.formation_type or "",
                    pc.weighting or "",
                    " ".join(pc.portfolio_constraints or []),
                ],
            )
        ).lower()
        declared_long_only = any(t in haystack for t in self._LONG_ONLY)
        if not declared_long_only:
            return []
        if pc.short_fraction is None or pc.short_fraction == 0:
            return []
        return [
            ConsistencyIssue(
                code=ConsistencyCode.LONG_SHORT_CONTRADICTION,
                severity=Severity.ERROR,
                fields=[
                    "portfolio_construction_specification.short_fraction",
                    "portfolio_construction_specification.formation_type",
                ],
                description=(
                    f"The specification describes a long-only construction but "
                    f"short_fraction is {pc.short_fraction}. A long-only "
                    "strategy has no short leg; short_fraction should be null."
                ),
            )
        ]


class ScalingCoherenceRule(ConsistencyRule):
    """
    Invariant: a scaling floor requires a scaling method to apply it to.

    The Stage 1 / Stage 2 contract (3.3) states that a null scaling_floor
    means no floor is applied.  The converse case is not benign: a floor
    without a method is a parameter with nothing to parameterise, so either
    the method was missed in extraction or the floor belongs to a different
    quantity entirely.

    Method-agnostic by construction.  The rule tests for the PRESENCE of a
    method, never for a particular method name.  A comparison against a single
    literal is what silently disabled the scaling_floor coverage check once
    enum values were normalised to lowercase: the literal stopped matching,
    no exception was raised, and the check simply never fired again.
    """

    scope = "section"

    _NULL_TOKENS = frozenset({
        "", "none", "null", "n/a", "na", "not applicable",
        "no scaling", "unscaled",
    })

    def check(self, spec: StrategySpec) -> list[ConsistencyIssue]:
        rc = spec.return_construction_specification
        floor = rc.scaling_floor
        if floor is None:
            return []
        method = (rc.scaling_method or "").strip().lower()
        if method and method not in self._NULL_TOKENS:
            return []
        return [
            ConsistencyIssue(
                code=ConsistencyCode.SCALING_INCOHERENT,
                severity=Severity.ERROR,
                fields=[
                    "return_construction_specification.scaling_floor",
                    "return_construction_specification.scaling_method",
                ],
                description=(
                    f"scaling_floor is {floor} but scaling_method is "
                    f"{rc.scaling_method!r}. A floor cannot be applied without "
                    "a scaling method; one of the two values is missing or "
                    "was misread."
                ),
            )
        ]


class HoldingPeriodRule(ConsistencyRule):
    """
    Invariant (soft): a prediction horizon longer than the rebalancing interval
    implies overlapping portfolios, which Stage 2 must implement deliberately.

    A twelve-month horizon rebalanced monthly is not an error.  It is the
    standard overlapping-cohort construction: twelve portfolios run in
    parallel, one formed each month, with the reported return their average.
    The specification is nonetheless incomplete, because it does not say
    whether cohorts overlap, and the two readings produce different results.

    WARNING, and the substantive response is the contract clause rather than
    the flag: Stage 2 must state which construction it generates and record
    that choice, since the specification does not determine it.

    Silent when either field is null, or when the horizon fits inside the
    rebalancing interval, where no overlap arises.
    """

    scope = "cross_section"

    #: Rebalancing labels mapped to their interval in months.  Open-ended
    #: matching is avoided: an unrecognised label yields no issue.
    _FREQ_MONTHS: dict[str, int] = {
        "annual": 12, "annually": 12, "yearly": 12,
        "semiannual": 6, "semi-annual": 6, "semiannually": 6,
        "quarterly": 3, "quarter": 3,
        "monthly": 1, "month": 1,
    }

    def check(self, spec: StrategySpec) -> list[ConsistencyIssue]:
        pc = spec.portfolio_construction_specification
        rc = spec.return_construction_specification
        horizon = rc.prediction_horizon_months
        if horizon is None or horizon <= 0:
            return []
        freq = (pc.rebalancing_freq or "").strip().lower()
        interval = next(
            (v for k, v in self._FREQ_MONTHS.items() if k in freq), None
        )
        if interval is None or horizon <= interval:
            return []
        return [
            ConsistencyIssue(
                code=ConsistencyCode.HORIZON_MISMATCH,
                severity=Severity.WARNING,
                fields=[
                    "return_construction_specification.prediction_horizon_months",
                    "portfolio_construction_specification.rebalancing_freq",
                ],
                description=(
                    f"prediction_horizon_months is {horizon} but rebalancing is "
                    f"{pc.rebalancing_freq!r} ({interval} month(s)). Positions "
                    "formed at successive rebalances overlap. This is a valid "
                    "construction, but the specification does not state whether "
                    "overlapping cohorts are held; Stage 2 must choose and "
                    "record the treatment."
                ),
            )
        ]


class LagVersusLookbackRule(ConsistencyRule):
    """
    Invariant (soft): a characteristic's lag rarely exceeds its lookback.

    The two are orthogonal quantities.  lookback_months is the LENGTH of the
    window aggregated; lag_months is the OFFSET between the end of that window
    and the return period.  A short window ending far in the past is therefore
    perfectly constructible, and such signals appear in the literature where
    momentum is decomposed into recent and distant components.  Accounting
    characteristics likewise carry long lags by convention, because financial
    statements are published with a reporting delay.

    So this is not an impossibility, and the rule is WARNING only.  What makes
    it worth flagging is that the most common way to produce it accidentally
    is to record a window LENGTH in the lag field.

    Fires only when both values are present and positive, so characteristics
    with no window (point-in-time attributes) are silent.
    """

    scope = "field"

    def check(self, spec: StrategySpec) -> list[ConsistencyIssue]:
        issues: list[ConsistencyIssue] = []
        for c in spec.characteristic_specification.characteristics:
            lb, lag = c.lookback_months, c.lag_months
            if lb is None or lag is None or lb <= 0 or lag <= 0:
                continue
            if lag > lb:
                issues.append(
                    ConsistencyIssue(
                        code=ConsistencyCode.HORIZON_MISMATCH,
                        severity=Severity.WARNING,
                        fields=[
                            f"characteristic[{c.name}].lag_months",
                            f"characteristic[{c.name}].lookback_months",
                        ],
                        description=(
                            f"'{c.name}' has lag_months={lag} exceeding "
                            f"lookback_months={lb}. This is constructible but "
                            "unusual; verify that a window length was not "
                            "recorded as a lag."
                        ),
                    )
                )
            elif lag == lb and lag > 1:
                # The exact signature of the window/lag conflation observed in
                # the v36 family: 'Mom. 6m log(Spread)' committed lag=6 with
                # lookback=6, the name's window length copied into the lag.
                # The original rule fired only on lag > lookback, so equality
                # slipped exactly underneath it. Equality at lag > 1 is far
                # more often a copied window than a genuine design (a signal
                # whose window ends precisely one window-length ago), so it
                # is flagged for review, never auto-corrected.
                issues.append(
                    ConsistencyIssue(
                        code=ConsistencyCode.HORIZON_MISMATCH,
                        severity=Severity.WARNING,
                        fields=[
                            f"characteristic[{c.name}].lag_months",
                            f"characteristic[{c.name}].lookback_months",
                        ],
                        description=(
                            f"'{c.name}' has lag_months equal to "
                            f"lookback_months ({lag}). This is the signature "
                            "of the window/lag conflation (a window length "
                            "recorded as a lag); verify against the paper's "
                            "stated timing."
                        ),
                    )
                )
        return issues


class RebalanceFrequencyRule(ConsistencyRule):
    """
    Invariant (soft): rebalancing should not be finer than the frequency at
    which the signal can change.

    Every characteristic window in the schema is denominated in months.  If
    rebalancing is daily or weekly while all characteristics carry monthly
    windows, most rebalances act on an unchanged signal.  The reverse
    direction is unremarkable and deliberately not flagged: annual rebalancing
    on monthly characteristics simply discards intermediate signal updates,
    which is a legitimate design choice.

    WARNING, because a paper may rebalance sub-monthly to spread execution
    across the month rather than to act on new information, and because the
    likelier fault is a misread rebalancing_freq than an unexecutable spec.
    """

    scope = "cross_section"

    _SUB_MONTHLY = ("daily", "weekly", "day", "week", "intraday", "continuous")

    def check(self, spec: StrategySpec) -> list[ConsistencyIssue]:
        pc = spec.portfolio_construction_specification
        freq = (pc.rebalancing_freq or "").strip().lower()
        if not any(t in freq for t in self._SUB_MONTHLY):
            return []
        windowed = [
            c for c in spec.characteristic_specification.characteristics
            if (c.lookback_months or 0) > 0 or (c.lag_months or 0) > 0
        ]
        if not windowed:
            return []
        return [
            ConsistencyIssue(
                code=ConsistencyCode.HORIZON_MISMATCH,
                severity=Severity.WARNING,
                fields=["portfolio_construction_specification.rebalancing_freq"],
                description=(
                    f"rebalancing_freq is {pc.rebalancing_freq!r} but all "
                    f"{len(windowed)} characteristic windows are denominated in "
                    "months, so the signal cannot change between consecutive "
                    "rebalances. Verify the stated rebalancing frequency."
                ),
            )
        ]


# ---------------------------------------------------------------------------
# Checker and aggregator
# ---------------------------------------------------------------------------


class ConsistencyChecker:
    """
    Runs all registered ConsistencyRules against a StrategySpec.

    To add a new rule: instantiate it in the DEFAULT_RULES list.  The
    checker itself requires no modification — it iterates whatever rules
    are registered.

    Usage
    -----
        checker = ConsistencyChecker
        issues  = checker.run(spec)
    """

    DEFAULT_RULES: list[ConsistencyRule] = [
        # field scope
        KRule(),
        LagRule(),
        TransactionCostRule(),
        LagVersusLookbackRule(),
        # section scope
        PortfolioRule(),
        FormationFractionRule(),
        LongOnlyRule(),
        ScalingCoherenceRule(),
        # cross-section scope
        TrainingWindowRule(),
        SampleLengthRule(),
        WarmUpRule(),
        HoldingPeriodRule(),
        RebalanceFrequencyRule(),
    ]

    def __init__(self, rules: list[ConsistencyRule] | None = None) -> None:
        self._rules = rules if rules is not None else self.DEFAULT_RULES

    def run(self, spec: StrategySpec) -> list[ConsistencyIssue]:
        """
        Execute all rules and return the combined list of issues.

        Returns [] if no inconsistencies are detected.  Guaranteed to be
        deterministic: same spec always produces the same issues in the
        same order (rules execute in registration order).
        """
        issues: list[ConsistencyIssue] = []
        for rule in self._rules:
            issues.extend(rule.check(spec))
        return issues

    def scope_summary(self) -> dict[str, int]:
        """
        Count registered rules by scope.

        Reporting aid for the evaluation chapter: it distinguishes invariants
        over a single value from invariants spanning specification sections,
        the latter being the strategy-level checks rather than field-level
        ones.  Ordered field, section, cross_section for stable presentation.
        """
        counts = {"field": 0, "section": 0, "cross_section": 0}
        for rule in self._rules:
            counts[getattr(rule, "scope", "field")] += 1
        return counts


# ---------------------------------------------------------------------------
# Evidence conflict detection
# ---------------------------------------------------------------------------

# Month names → zero-padded number, for parsing "Month [of] YYYY" patterns.
# Includes common abbreviations: "Dec. 1999", "Sept 2004", "Jan 2010".
_MONTH_MAP: dict[str, str] = {
    "january": "01", "jan": "01",
    "february": "02", "feb": "02",
    "march": "03", "mar": "03",
    "april": "04", "apr": "04",
    "may": "05",
    "june": "06", "jun": "06",
    "july": "07", "jul": "07",
    "august": "08", "aug": "08",
    "september": "09", "sept": "09", "sep": "09",
    "october": "10", "oct": "10",
    "november": "11", "nov": "11",
    "december": "12", "dec": "12",
}

# Longest-first so 'September' wins over 'Sept' and 'Sep' in alternation.
_MONTH_NAMES = "|".join(sorted(_MONTH_MAP, key=len, reverse=True))

_DATE_PROSE_RE = re.compile(
    rf'\b({_MONTH_NAMES})\.?\s+(?:of\s+)?(\d{{4}})\b',
    re.IGNORECASE,
)
_DATE_ISO_RE = re.compile(r'\b(\d{4})-(\d{2})\b')

_BPS_RE = re.compile(r'\b(\d+(?:\.\d+)?)\s*(?:basis\s*points?|bps?)\b', re.IGNORECASE)


def _extract_dates_from_quote(text: str) -> set[str]:
    """Return normalised YYYY-MM date strings mentioned in text."""
    found: set[str] = set()
    for m in _DATE_PROSE_RE.finditer(text):
        month_num = _MONTH_MAP[m.group(1).lower()]
        found.add(f"{m.group(2)}-{month_num}")
    for m in _DATE_ISO_RE.finditer(text):
        year, month = int(m.group(1)), int(m.group(2))
        if 1900 <= year <= 2100 and 1 <= month <= 12:
            found.add(f"{m.group(1)}-{m.group(2)}")
    return found


def _extract_bps_from_quote(text: str) -> set[float]:
    """Return numeric basis-point values found in text."""
    return {float(m.group(1)) for m in _BPS_RE.finditer(text)}


class EvidenceConflictDetector:
    """
    Detects retrieval conflicts in scalar metadata fields.

    Pipeline per field:
        retrieved chunks  →  extract candidate values  →  normalise
        →  deduplicate  →  |distinct values| > 1 → EvidenceConflict

    Operates on normalised candidate values, not raw chunk text, so
    "December 1999" and "December of 1999" produce one candidate value
    (1999-12) and do NOT trigger a conflict.

    Scope is limited to scalar fields where a single authoritative value
    is expected and multi-value retrieval is genuinely suspicious:
      - Date fields: date_range_start, date_range_end, oos_start_date.
      - Transaction cost: transaction_cost_bps (basis-point numeric).

    Characteristic lists, performance metrics, and other multi-valued
    fields are excluded to avoid false positives.
    """

    _DATE_FIELDS: frozenset[str] = frozenset({
        "data_specification.date_range_start",
        "data_specification.date_range_end",
        "evaluation_specification.oos_start_date",
    })

    _BPS_FIELDS: frozenset[str] = frozenset({
        "evaluation_specification.transaction_cost_bps",
    })

    def detect(
        self,
        field_evidence: dict[str, FieldEvidence],
        strategy_spec: StrategySpec,
    ) -> list[EvidenceConflict]:
        """
        Inspect FieldEvidence records and return any detected conflicts.

        Parameters
        ----------
        field_evidence  : Keyed by field_path; built by build_extraction_result.
        strategy_spec   : The finalised StrategySpec (used to retrieve committed values).

        Returns
        -------
        list[EvidenceConflict] — empty if no conflicts detected.
        """
        conflicts: list[EvidenceConflict] = []

        for field_path, fe in field_evidence.items():
            if field_path in self._DATE_FIELDS:
                conflict = self._check_dates(field_path, fe, strategy_spec)
                if conflict:
                    conflicts.append(conflict)
            elif field_path in self._BPS_FIELDS:
                conflict = self._check_bps(field_path, fe, strategy_spec)
                if conflict:
                    conflicts.append(conflict)

        return conflicts

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _get_committed(field_path: str, spec: StrategySpec) -> Any:
        """Retrieve the value committed to the spec for a dot-path field."""
        parts = field_path.split(".", 1)
        if len(parts) != 2:
            return None
        section_obj = getattr(spec, parts[0], None)
        return getattr(section_obj, parts[1], None) if section_obj else None

    def _check_dates(
        self, field_path: str, fe: FieldEvidence, spec: StrategySpec
    ) -> Optional[EvidenceConflict]:
        per_chunk: dict[int, set[str]] = {}
        for ev in fe.retrieved:
            dates = _extract_dates_from_quote(ev.quote)
            if dates:
                per_chunk[ev.chunk_id] = dates

        all_dates: set[str] = {d for ds in per_chunk.values() for d in ds}
        if len(all_dates) <= 1:
            return None

        return EvidenceConflict(
            field_path=field_path,
            extracted_value=self._get_committed(field_path, spec),
            candidate_values=sorted(all_dates),
            chunk_indices=sorted(per_chunk.keys()),
            description=(
                f"'{field_path}': retrieved passages contain "
                f"{len(all_dates)} distinct date values {sorted(all_dates)}. "
                f"Committed value: {self._get_committed(field_path, spec)!r}. "
                "Body prose is likely the authoritative source; verify manually."
            ),
        )

    def _check_bps(
        self, field_path: str, fe: FieldEvidence, spec: StrategySpec
    ) -> Optional[EvidenceConflict]:
        per_chunk: dict[int, set[float]] = {}
        for ev in fe.retrieved:
            vals = _extract_bps_from_quote(ev.quote)
            if vals:
                per_chunk[ev.chunk_id] = vals

        all_vals: set[float] = {v for vs in per_chunk.values() for v in vs}
        if len(all_vals) <= 1:
            return None

        return EvidenceConflict(
            field_path=field_path,
            extracted_value=self._get_committed(field_path, spec),
            candidate_values=[str(v) for v in sorted(all_vals)],
            chunk_indices=sorted(per_chunk.keys()),
            description=(
                f"'{field_path}': retrieved passages contain "
                f"{len(all_vals)} distinct basis-point values {sorted(all_vals)}. "
                f"Committed value: {self._get_committed(field_path, spec)!r}."
            ),
        )


#: Ordering over Severity, for threshold comparison in collect_repair_targets.
_SEVERITY_ORDER: dict[Severity, int] = {
    Severity.INFO: 0,
    Severity.WARNING: 1,
    Severity.ERROR: 2,
}


def collect_repair_targets(
    issues: list[ConsistencyIssue],
    min_severity: Severity = Severity.ERROR,
) -> set[str]:
    """
    Extract the repair field tokens from a list of ConsistencyIssues.

    Unions the ``fields`` lists of every issue at or above ``min_severity``.
    The result is merged with check_coverage output in run_agentic_loop
    to form the target set for the next focused retrieval iteration.

    Severity gate
    -------------
    Only ERROR issues drive repair by default.  ERROR means the specification
    is logically impossible to execute, so re-retrieval is always justified:
    the current value is certainly wrong.  WARNING means a value is unusual
    but legitimate under some methodology, and launching a repair pass on one
    risks replacing a correct value with a worse one, because the loop has no
    way to tell an unusual-but-correct value from an incorrect one.

    WARNING and INFO issues are still reported and written to the run
    artifacts; they simply do not consume retrieval iterations.  This is what
    makes it safe to register soft heuristic rules alongside hard invariants.

    Parameters
    ----------
    issues       : Issues returned by ConsistencyChecker.run.
    min_severity : Lowest severity that drives repair.  Defaults to ERROR.

    Returns
    -------
    set[str]
        Field path strings, e.g. {'evaluation_specification.oos_start_date'}.
        Empty set if no issue meets the threshold.
    """
    threshold = _SEVERITY_ORDER[min_severity]
    return {
        field
        for issue in issues
        if _SEVERITY_ORDER[issue.severity] >= threshold
        for field in issue.fields
    }
