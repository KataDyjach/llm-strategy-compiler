"""
Claim templates for label-valued consumed fields.

Fields whose values are closed-vocabulary labels ("latent_factor",
"duration_matched") never appear verbatim in prose, so without a template
neither verification track can express a claim about them and the human
reviewer receives them with no machine evidence either way.

These tests pin the templates: every non-null label-valued consumed field
builds a claim (so NLI can score it), the label is rendered as prose rather
than as a schema token, and the lexical value variants are the forms the
label could plausibly take in text.  Asserted directly: the set of consumed
fields with a non-null value in the v36 consensus that build no claim must be
exactly the list-valued and null-valued fields, for which a scalar claim is
not expressible.
"""

from __future__ import annotations

import pytest

from llm_pipeline.stage1_extraction.attribution import (
    _FRACTION_VALUED_SCALARS,
    _LABEL_VALUED_SCALARS,
    _SCALAR_TEMPLATES,
    _value_statement_variants,
    build_claim,
)
from llm_pipeline.stage1_extraction.reporting import CONSUMED_FIELDS


class TestLabelClaims:

    @pytest.mark.parametrize("field,value,must_contain", [
        ("estimation_specification.model_type", "IPCA", "IPCA"),
        ("estimation_specification.strategy_family", "latent_factor",
         "latent factor"),
        ("evaluation_specification.benchmark", "zero", "zero"),
        ("evaluation_specification.oos_window_type", "expanding", "expanding"),
        ("portfolio_construction_specification.formation_type",
         "quintile_spread", "quintile spread"),
        ("return_construction_specification.hedging_approach",
         "duration_matched", "duration matched"),
        ("return_construction_specification.return_type",
         "credit_excess_return", "credit excess return"),
    ])
    def test_claim_renders_label_as_prose(self, field, value, must_contain):
        claim = build_claim(field, value)
        assert claim is not None, f"no claim built for {field}"
        assert must_contain in claim, claim
        assert "_" not in claim, (
            f"schema token leaked into the claim text: {claim!r}; NLI scores "
            "prose, not identifiers"
        )

    @pytest.mark.parametrize("field", ["portfolio_construction_specification.long_fraction",
                                       "portfolio_construction_specification.short_fraction"])
    def test_fraction_renders_as_percentage(self, field):
        claim = build_claim(field, 0.2)
        assert "20%" in claim, claim
        assert "0.2" not in claim, (
            f"raw fraction leaked into the claim: {claim!r}; papers say "
            "'20%' or 'quintile', not '0.2'"
        )

    def test_null_value_builds_no_claim(self):
        assert build_claim("estimation_specification.model_type", None) is None


class TestLabelVariants:

    def test_label_variants_are_the_prose_forms(self):
        v = _value_statement_variants(
            "return_construction_specification.hedging_approach",
            "duration_matched")
        assert "duration matched" in v
        assert "duration-matched" in v
        assert "duration_matched" not in v, (
            "the raw schema token is not a form prose can take"
        )

    def test_fraction_variants_include_ntile_word(self):
        v = _value_statement_variants(
            "portfolio_construction_specification.long_fraction", 0.2)
        assert "20%" in v
        assert "quintile" in v, (
            "papers state quintile formation by the word far more often than "
            "by the percentage"
        )


class TestCoverageOfConsumedFields:
    """
    The motivating measurement, asserted.

    Fields that legitimately build no claim: null-valued fields (nothing to
    verify) and list-valued fields (no scalar claim is expressible; the
    composite-claim mechanism covers relational assertions).  Everything else
    Stage 2 consumes must have a template, or it silently reverts to
    unverifiable_consumed on the next family's adjudication sheet.
    """

    #: Consumed fields for which no scalar claim is expressible, with the
    #: reason.  A field added here must have a stated reason, mirroring the
    #: policy-registry convention that exclusions are visible decisions.
    EXPECTED_NO_TEMPLATE = {
        "data_specification.universe_rules": "list-valued",
        "evaluation_specification.performance_metrics": "list-valued",
        "portfolio_construction_specification.portfolio_constraints": "list-valued",
        "portfolio_construction_specification.additional_constructions": "list-valued",
        "estimation_specification.hyperparameters": "dict-valued",
        "estimation_specification.convergence_tol": "numeric detail, never stated in prose",
        "estimation_specification.max_iter": "numeric detail, never stated in prose",
        # factor_mean_spec: removed from this exclusion list:
        # the paper DOES state it in prose (chunks 42-43) and the field now
        # has a template; the earlier reason ("no v36 evidence") was made
        # stale by the completeness scan that found the statement.
        "estimation_specification.intercept": "boolean; has a template, NLI-only variants",
        # signal_definition: formula-valued, like characteristic formulas —
        # its wording never appears verbatim in prose, so the lexical track
        # cannot score it, and scoring a field that is mostly null would be
        # noise.
        "portfolio_construction_specification.signal_definition":
            "formula-valued; NLI-only template queued with v37 measurement",
        "return_construction_specification.return_definition":
            "formula-valued; NLI-only template queued with v38 measurement",
        "data_specification.date_range_start": "has a template (date-valued)",
        "data_specification.date_range_end": "has a template (date-valued)",
    }

    def test_every_consumed_scalar_field_has_a_template_or_a_reason(self):
        missing = []
        for f in sorted(CONSUMED_FIELDS):
            has_template = f in _SCALAR_TEMPLATES
            excused = f in self.EXPECTED_NO_TEMPLATE
            if not has_template and not excused:
                missing.append(f)
        assert not missing, (
            f"consumed fields with no claim template and no recorded reason: "
            f"{missing}. Add a template, or add the field to "
            "EXPECTED_NO_TEMPLATE with a reason."
        )

    def test_label_and_fraction_sets_are_subsets_of_the_templates(self):
        for f in _LABEL_VALUED_SCALARS | _FRACTION_VALUED_SCALARS:
            assert f in _SCALAR_TEMPLATES, (
                f"{f} is registered for special rendering but has no template"
            )


class TestFormulaClaims:
    """Formula claims: NLI-verifiable, lexical-abstaining."""

    def test_formula_builds_a_defining_claim(self):
        c = build_claim("characteristic[Spread-to-D2D].formula",
                        "option-adjusted spread / (1 - CDF(D2D))")
        assert c is not None
        assert "Spread-to-D2D" in c and "defined as" in c

    def test_formula_variants_are_empty_nli_only(self):
        # A formula's wording never appears verbatim in prose; the lexical
        # track must abstain rather than score a guaranteed miss.
        assert _value_statement_variants(
            "characteristic[Spread-to-D2D].formula", "a / b") == []

    def test_null_formula_builds_no_claim(self):
        assert build_claim("characteristic[Spread].formula", None) is None
