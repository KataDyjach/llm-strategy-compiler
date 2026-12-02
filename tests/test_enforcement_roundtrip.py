"""
The two-condition enforcement rule, end to end.

This is the pipeline's central verification claim, so its behaviour deserves to
be stated as tests rather than described in prose.  The rule nulls a field only
when ALL THREE hold:

    (a) the field is under an enforceable extraction policy, AND
    (b) its citation fails verification or is absent, AND
    (c) a whole-document audit finds no support anywhere.

Condition (c) is what separates the two failure modes, and getting it wrong
breaks the pipeline in opposite directions:

    FABRICATION  a value supported nowhere            -> must be nulled
    MISCITATION  a correct value, wrong passage cited -> must be KEPT

An enforcement trusting only the cited chunk would null correct values.  One
ignoring citations entirely would keep fabrications.

Run with: pytest tests/test_enforcement_roundtrip.py -v
"""

from __future__ import annotations


from llm_pipeline.stage1_extraction.attribution import apply_enforcement
from llm_pipeline.stage1_extraction.schema import CharacteristicDef, CitationRecord

from test_consistency import _make_spec


def _record(field_path, value, *, would_enforce, verdict="UNSUPPORTED",
            global_supported=False, lexical=False, nli=0.01):
    return CitationRecord(
        field_path=field_path,
        value=value,
        reported_chunk_ids=[7],
        claim=f"{field_path} is {value}",
        lexical_supported=lexical,
        nli_entailment=nli,
        verdict=verdict,
        global_supported=global_supported,
        would_enforce=would_enforce,
        enforcement_applied=False,
    )


def _get(spec, path):
    section, field = path.split(".", 1)
    return getattr(getattr(spec, section), field)


class TestFabricationIsNulled:

    def test_unsupported_field_is_nulled(self):
        spec = _make_spec(transaction_cost_bps=19.0)
        rec = _record("evaluation_specification.transaction_cost_bps", 19.0,
                      would_enforce=True)
        enforced, n = apply_enforcement(spec, [rec])
        assert n == 1
        assert _get(enforced, "evaluation_specification.transaction_cost_bps") is None

    def test_count_matches_the_number_nulled(self):
        spec = _make_spec()
        recs = [
            _record("evaluation_specification.transaction_cost_bps", 19.0,
                    would_enforce=True),
            _record("evaluation_specification.benchmark", "zero",
                    would_enforce=True),
        ]
        _, n = apply_enforcement(spec, recs)
        assert n == 2

    def test_record_is_marked_as_applied(self):
        spec = _make_spec()
        rec = _record("evaluation_specification.transaction_cost_bps", 19.0,
                      would_enforce=True)
        apply_enforcement(spec, [rec])
        assert rec.enforcement_applied is True


class TestMiscitationIsPreserved:
    """
    The asymmetry that condition (c) exists for.  A value the model committed
    correctly but attributed to the wrong passage must survive, or the pipeline
    would destroy correct extractions in the name of verification.
    """

    def test_globally_supported_value_survives_failed_citation(self):
        spec = _make_spec(transaction_cost_bps=19.0)
        rec = _record("evaluation_specification.transaction_cost_bps", 19.0,
                      would_enforce=False,          # audit found support elsewhere
                      verdict="UNSUPPORTED",
                      global_supported=True)
        enforced, n = apply_enforcement(spec, [rec])
        assert n == 0
        assert _get(enforced, "evaluation_specification.transaction_cost_bps") == 19.0

    def test_supported_citation_survives(self):
        spec = _make_spec(transaction_cost_bps=19.0)
        rec = _record("evaluation_specification.transaction_cost_bps", 19.0,
                      would_enforce=False, verdict="SUPPORTED",
                      global_supported=True, lexical=True, nli=0.99)
        enforced, _ = apply_enforcement(spec, [rec])
        assert _get(enforced, "evaluation_specification.transaction_cost_bps") == 19.0

    def test_would_enforce_is_the_sole_trigger(self):
        """
        apply_enforcement acts on the decision, not on the raw signals.  The
        three conditions are combined upstream, so a record with a failing
        verdict but would_enforce False must be left alone.
        """
        spec = _make_spec(transaction_cost_bps=19.0)
        rec = _record("evaluation_specification.transaction_cost_bps", 19.0,
                      would_enforce=False, verdict="UNSUPPORTED",
                      global_supported=False)
        _, n = apply_enforcement(spec, [rec])
        assert n == 0


class TestSpecIsNeverMutated:
    """
    Raw and enforced specifications must both survive, because reporting only
    one of them is misleading in opposite directions and the gap between them is
    the evidence that enforcement does work.
    """

    def test_original_spec_is_unchanged(self):
        spec = _make_spec(transaction_cost_bps=19.0)
        rec = _record("evaluation_specification.transaction_cost_bps", 19.0,
                      would_enforce=True)
        apply_enforcement(spec, [rec])
        assert _get(spec, "evaluation_specification.transaction_cost_bps") == 19.0

    def test_returned_spec_is_a_distinct_object(self):
        spec = _make_spec()
        enforced, _ = apply_enforcement(spec, [])
        assert enforced is not spec

    def test_untouched_fields_are_carried_through(self):
        spec = _make_spec()
        rec = _record("evaluation_specification.transaction_cost_bps", 19.0,
                      would_enforce=True)
        enforced, _ = apply_enforcement(spec, [rec])
        assert _get(enforced, "estimation_specification.n_factors_K") == 5
        assert _get(enforced, "data_specification.date_range_start") == "1999-12"


class TestCharacteristicEnforcement:

    def _spec(self):
        return _make_spec(characteristics=[
            CharacteristicDef(name="Mom 6m", representation="continuous",
                              scale="rank / (N+1) - 0.5",
                              lookback_months=6, lag_months=2),
        ])

    def test_characteristic_field_is_nulled(self):
        spec = self._spec()
        rec = _record("characteristic[Mom 6m].lookback_months", 6,
                      would_enforce=True)
        enforced, n = apply_enforcement(spec, [rec])
        assert n == 1
        char = enforced.characteristic_specification.characteristics[0]
        assert char.lookback_months is None

    def test_sibling_field_is_untouched(self):
        spec = self._spec()
        rec = _record("characteristic[Mom 6m].lookback_months", 6,
                      would_enforce=True)
        enforced, _ = apply_enforcement(spec, [rec])
        char = enforced.characteristic_specification.characteristics[0]
        assert char.lag_months == 2

    def test_unknown_characteristic_name_is_a_no_op(self):
        """A stale path must not silently null the wrong entry."""
        spec = self._spec()
        rec = _record("characteristic[Does not exist].lookback_months", 6,
                      would_enforce=True)
        enforced, _ = apply_enforcement(spec, [rec])
        assert enforced.characteristic_specification.characteristics[0].lookback_months == 6


class TestEnforcementRaisesAgreement:
    """
    The property that makes reporting BOTH stability figures necessary.
    """

    def test_two_disagreeing_runs_agree_after_enforcement(self):
        a = _make_spec(transaction_cost_bps=19.0)
        b = _make_spec(transaction_cost_bps=25.0)
        assert (_get(a, "evaluation_specification.transaction_cost_bps")
                != _get(b, "evaluation_specification.transaction_cost_bps"))

        ea, _ = apply_enforcement(a, [_record(
            "evaluation_specification.transaction_cost_bps", 19.0,
            would_enforce=True)])
        eb, _ = apply_enforcement(b, [_record(
            "evaluation_specification.transaction_cost_bps", 25.0,
            would_enforce=True)])

        # Both nulled: the runs now agree, without extraction having improved.
        assert (_get(ea, "evaluation_specification.transaction_cost_bps")
                == _get(eb, "evaluation_specification.transaction_cost_bps") is None)


class TestEmptyAndDegenerateInputs:

    def test_no_records_changes_nothing(self):
        spec = _make_spec()
        enforced, n = apply_enforcement(spec, [])
        assert n == 0
        assert enforced.model_dump() == spec.model_dump()

    def test_enforced_spec_still_validates(self):
        """
        Nulling must not produce a spec the schema rejects, or the artifact
        cannot be written and the run aborts.
        """
        from llm_pipeline.stage1_extraction.schema import StrategySpec
        spec = _make_spec()
        recs = [_record("evaluation_specification.transaction_cost_bps", 19.0,
                        would_enforce=True),
                _record("evaluation_specification.benchmark", "zero",
                        would_enforce=True)]
        enforced, _ = apply_enforcement(spec, recs)
        revalidated = StrategySpec.model_validate(enforced.model_dump())
        # Round-trips without loss: nulling must not perturb other fields.
        assert revalidated.model_dump() == enforced.model_dump()
