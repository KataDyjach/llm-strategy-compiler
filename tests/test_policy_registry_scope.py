"""
The extraction-policy registry is partial BY DESIGN. This pins that design.

FIELD_METADATA annotates only fields with documented extraction failures, as
its own docstring states. It is not a mirror of the schema and is
not meant to be complete, so a test demanding completeness would be asserting
the opposite of the intended design.

What is worth asserting is that the partial scope stays DELIBERATE. Two things
can go wrong silently:

  1. A field is added to CONSUMED_FIELDS (Stage 2 starts reading it) and nobody
     considers whether it needs a policy. The registry then becomes partial by
     neglect rather than by decision, the failure mode of a hand-maintained
     enumeration.

  2. A field is added to or removed from the registry, silently widening or
     narrowing what enforcement can null. Because enforcement scope determines
     which values may be deleted, that change alters pipeline output, and a run
     family measured before it would no longer describe the pipeline after it.

The tests below therefore characterise the current scope rather than demanding a
larger one. They fail on CHANGE, not on incompleteness, and the failure message
says what to do: confirm the change was intended, then update the expected set
in the same commit so the intent is recorded.
"""

from __future__ import annotations

from llm_pipeline.stage1_extraction.attribution import _is_enforceable_policy
from llm_pipeline.stage1_extraction.reporting import CONSUMED_FIELDS
from llm_pipeline.stage1_extraction.schema import (
    FIELD_METADATA,
    ExtractionPolicy,
)

#: The enforcement scope as deliberately constituted. Every entry was annotated
#: because it had a documented extraction failure, not because it appeared in
#: the schema. Changing this set changes what the pipeline may delete.
EXPECTED_ENFORCEABLE = {
    "characteristic_specification.lookback_months",
    "data_specification.data_source",
    "data_specification.date_range_end",
    "data_specification.date_range_start",
    "estimation_specification.min_training_periods",
    "evaluation_specification.oos_start_date",
    "evaluation_specification.transaction_cost_bps",
    "portfolio_construction_specification.weighting",
    "return_construction_specification.scaling_floor",
}

#: Fields Stage 2 consumes that carry NO policy, and so can never be enforced.
#: Recorded explicitly so the exclusion is visible in the repository rather than
#: implicit in an absence. n_factors_K is the case the schema docstring itself
#: singles out: a paper stating "five factors" against a field holding 5 is a
#: representational mismatch, so enforcing it would delete a correct value.
EXPECTED_UNENFORCEABLE_CONSUMED = {
    "data_specification.universe_rules",
    "estimation_specification.convergence_tol",
    "estimation_specification.estimation_window",
    "estimation_specification.factor_mean_spec",
    "estimation_specification.hyperparameters",
    "estimation_specification.intercept",
    "estimation_specification.max_iter",
    "estimation_specification.model_type",
    "estimation_specification.n_factors_K",
    "estimation_specification.strategy_family",
    "evaluation_specification.benchmark",
    "evaluation_specification.oos_window_type",
    "evaluation_specification.performance_metrics",
    "portfolio_construction_specification.formation_type",
    "portfolio_construction_specification.long_fraction",
    "portfolio_construction_specification.portfolio_constraints",
    "portfolio_construction_specification.rebalancing_freq",
    "portfolio_construction_specification.short_fraction",
    # additional_constructions: the paper's further systematic strategies
    # from the same estimation (e.g. factor tangency); both KPP constructions
    # are extracted and compiled. List-of-objects valued -> unenforceable.
    "portfolio_construction_specification.additional_constructions",
    # return_definition: the paper's raw-return
    # formula, needed when implementation data does not pre-supply returns.
    # Unenforceable for the same reason as signal_definition below.
    "return_construction_specification.return_definition",
    # signal_definition: in the contract because the ranking signal is the
    # object connecting estimation to portfolio formation. Deliberately
    # unenforceable: it is formula-valued with no claim template, so
    # verification is UNSCORED and enforcement would have nothing sound to
    # act on.
    "portfolio_construction_specification.signal_definition",
    "return_construction_specification.hedging_approach",
    "return_construction_specification.prediction_horizon_months",
    "return_construction_specification.return_type",
    "return_construction_specification.scaling_method",
}

_CHANGE_ADVICE = (
    "\n\nThis test fails on CHANGE, not on incompleteness. If the change was "
    "intended, update the expected set in this file in the SAME commit, so the "
    "history records that enforcement scope moved deliberately. If it was not "
    "intended, the registry has drifted. Note that widening the scope changes "
    "what the pipeline may delete, so it must land BEFORE a run family, never "
    "in the middle of one."
)


def test_enforcement_scope_is_unchanged():
    """The set of fields enforcement may act on."""
    actual = {f for f in FIELD_METADATA if _is_enforceable_policy(f)}
    assert actual == EXPECTED_ENFORCEABLE, (
        f"enforcement scope changed.\n"
        f"  newly enforceable: {sorted(actual - EXPECTED_ENFORCEABLE)}\n"
        f"  no longer enforceable: {sorted(EXPECTED_ENFORCEABLE - actual)}"
        + _CHANGE_ADVICE
    )


def test_consumed_fields_without_a_policy_are_unchanged():
    """
    The complement: fields Stage 2 reads that enforcement cannot touch.

    This is the assertion that would have fired had a consumed field been added
    without anyone considering its policy.
    """
    unenforceable = {f for f in CONSUMED_FIELDS if not _is_enforceable_policy(f)}
    assert unenforceable == EXPECTED_UNENFORCEABLE_CONSUMED, (
        f"the set of consumed-but-unenforceable fields changed.\n"
        f"  newly unenforceable: "
        f"{sorted(unenforceable - EXPECTED_UNENFORCEABLE_CONSUMED)}\n"
        f"  no longer unenforceable: "
        f"{sorted(EXPECTED_UNENFORCEABLE_CONSUMED - unenforceable)}"
        + _CHANGE_ADVICE
    )


def test_the_two_sets_partition_the_consumed_fields():
    """
    Internal consistency of this file.

    Guards against the two expected sets drifting apart from each other, which
    would let one be updated without the other and quietly disarm a test.
    """
    consumed = set(CONSUMED_FIELDS)
    covered = (EXPECTED_ENFORCEABLE & consumed) | EXPECTED_UNENFORCEABLE_CONSUMED
    assert covered == consumed, (
        "the expected sets no longer partition CONSUMED_FIELDS; a field is "
        f"missing from both or present in both: {sorted(consumed ^ covered)}"
    )
    assert not (EXPECTED_ENFORCEABLE & EXPECTED_UNENFORCEABLE_CONSUMED), (
        "a field appears in both expected sets"
    )


def test_enforcement_covers_a_minority_of_consumed_fields():
    """
    States the design property in the form a reader will want it.

    Enforcement is deliberately narrow: it acts only where extraction has been
    observed to fail. Asserting the minority relation makes that a checked claim
    rather than a remark, and would fire if enforcement were ever quietly
    broadened to most of the schema.
    """
    consumed = set(CONSUMED_FIELDS)
    enforceable = {f for f in consumed if _is_enforceable_policy(f)}
    assert 0 < len(enforceable) < len(consumed) / 2, (
        f"{len(enforceable)} of {len(consumed)} consumed fields are "
        "enforceable. Enforcement is designed to be a narrow, defect-driven "
        "mechanism; this ratio suggests it has become a general one."
        + _CHANGE_ADVICE
    )


def test_registry_uses_only_declared_policies():
    """
    No field carries a policy outside the enum.

    Cheap, but it is the assertion that catches a string being used where an
    ExtractionPolicy member was meant, which would make _is_enforceable_policy
    return False silently and remove a field from enforcement.
    """
    for path, meta in FIELD_METADATA.items():
        assert isinstance(meta.extraction_policy, ExtractionPolicy), (
            f"{path} carries {meta.extraction_policy!r}, which is not an "
            "ExtractionPolicy member; enforcement would silently skip it"
        )


def test_no_registry_entry_names_a_field_that_does_not_exist():
    """
    Every registered path resolves against the schema.

    A registry entry naming a renamed or deleted field is dead: it annotates
    nothing, and its absence from enforcement looks like a deliberate exclusion
    rather than a broken reference.
    """
    from llm_pipeline.stage1_extraction.schema import StrategySpec

    def paths(model, prefix=""):
        for name, f in model.model_fields.items():
            ann = f.annotation
            sub = getattr(ann, "model_fields", None)
            if sub is not None:
                yield from paths(ann, f"{prefix}{name}.")
            else:
                yield f"{prefix}{name}"

    schema_paths = set(paths(StrategySpec))
    # Characteristic sub-fields are registered under a generic path that has no
    # direct schema counterpart, since they apply to every characteristic.
    generic = {p for p in FIELD_METADATA
               if p.startswith("characteristic_specification.")}
    dangling = [p for p in FIELD_METADATA if p not in schema_paths and p not in generic]
    assert not dangling, (
        f"registry entries naming no schema field: {dangling}. These annotate "
        "nothing, and their silence is indistinguishable from a deliberate "
        "decision not to annotate."
    )
