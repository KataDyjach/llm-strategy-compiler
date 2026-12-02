"""
Contents of the citation report, not merely its shape.

Mutation testing measured 88 surviving mutants in build_citation_report, and
inspecting them showed almost all of one kind: a field of the emitted
CitationRecord replaced by None, or dropped from the constructor entirely, with
no test objecting. The existing tests assert that a record EXISTS for a path and
that its verdict is right. They never assert what the rest of the record says.

That matters because the record is not a diagnostic. Stage 2 and the enforcement
step read `would_enforce`, `global_supported` and `value` off it, so a field
silently set to None changes what the pipeline does, not merely what it reports.

The tests below therefore assert three things the mutants showed were unguarded:

  1. every field of a record carries the value it is supposed to carry;
  2. `would_enforce` is the exact conjunction of its three conditions, tested
     as a truth table rather than at a single point;
  3. the loop's control flow, since `continue` mutated to `break` survived
     twice, and a `break` there would silently truncate the report.
"""

from __future__ import annotations

import pytest

from llm_pipeline.stage1_extraction.attribution import (
    _STATED_FILTER_FIELDS,
    _is_enforceable_policy,
    build_citation_report,
    normalise_field_path,
)
from llm_pipeline.stage1_extraction.chunking import Chunk
from tests.test_consistency import _make_spec

#: An EXPLICIT-policy field, so enforcement applies to it.
ENFORCEABLE = "estimation_specification.min_training_periods"

#: A field carrying no extraction policy, so enforcement never applies however
#: badly it verifies. Asserted rather than assumed, because the whole point of
#: the truth-table tests below is that the policy term is load-bearing.
NON_ENFORCEABLE = "estimation_specification.n_factors_K"


def mk(text: str, index: int = 0) -> Chunk:
    return Chunk(text=text, section="", chunk_type="text", index=index)


def _spec():
    return _make_spec(model_type="IPCA", n_factors_K=5, min_training_periods=36)


SUPPORTING = (
    "The model requires a minimum of 36 months of training data before the "
    "first out-of-sample prediction."
)
IRRELEVANT = "This passage discusses duration hedging and nothing else."


def test_policy_assumptions_hold():
    """
    Guards the two constants above.

    If the policy of either field changes, the truth-table tests below would
    still pass while testing something other than what they claim. This makes
    that failure loud instead of silent.
    """
    assert _is_enforceable_policy(ENFORCEABLE), (
        f"{ENFORCEABLE} is no longer an enforceable policy; the truth-table "
        "tests in this module need a different field."
    )
    assert not _is_enforceable_policy(NON_ENFORCEABLE), (
        f"{NON_ENFORCEABLE} has become enforceable; it can no longer serve as "
        "the negative case for the policy term of would_enforce."
    )


def _record_for(report, path):
    return next(r for r in report if r.field_path == path)


class TestRecordCarriesItsContents:
    """
    Each constructor argument, asserted.

    A record whose `value` is None reads as an absent extraction rather than a
    verified one, and a record whose `claim` is None cannot be re-checked by a
    human reader, so both are behavioural rather than cosmetic.
    """

    def test_supported_record_is_fully_populated(self):
        spec = _spec()
        report = build_citation_report(
            {ENFORCEABLE: [4]}, spec, [mk(SUPPORTING, 4)], nli=None)
        rec = _record_for(report, ENFORCEABLE)

        assert rec.value == 36, "the extracted value is not carried on the record"
        assert rec.reported_chunk_ids == [4], "the cited identifiers are lost"
        assert rec.claim, "no claim text, so the record cannot be re-verified"
        assert "36" in str(rec.claim), (
            "the claim does not mention the value it is a claim about"
        )
        assert rec.lexical_supported is True
        assert rec.verdict == "SUPPORTED"

    def test_uncited_record_is_fully_populated(self):
        """The UNCITED path builds its own claim, so it is asserted separately."""
        spec = _spec()
        report = build_citation_report({}, spec, [mk(IRRELEVANT, 0)], nli=None)
        rec = _record_for(report, ENFORCEABLE)

        assert rec.verdict == "UNCITED"
        assert rec.value == 36
        assert rec.claim and "36" in str(rec.claim)
        assert rec.reported_chunk_ids == []
        assert rec.global_supported is not None, (
            "the global audit result is missing, so the two-condition rule "
            "cannot be evaluated from the record"
        )

    def test_unresolvable_citation_still_carries_the_value(self):
        """
        A citation naming chunk identifiers that do not exist.

        This is a missing citation rather than a failed verification, so the
        record must still report what was extracted.
        """
        spec = _spec()
        report = build_citation_report(
            {ENFORCEABLE: [999]}, spec, [mk(IRRELEVANT, 0)], nli=None)
        rec = _record_for(report, ENFORCEABLE)

        assert rec.verdict == "UNCITED"
        assert rec.value == 36
        assert rec.reported_chunk_ids == [999], (
            "the unresolvable identifiers are dropped, so a reader cannot see "
            "WHICH chunks the model claimed to be citing"
        )
        assert rec.claim


class TestWouldEnforceTruthTable:
    """
    would_enforce as a conjunction of three conditions, each tested for
    necessity.

    Mutants that deleted `_is_enforceable_policy(field_path)` or `g is False`
    from the conjunction survived, which means enforcement could have fired on
    a field it must never touch, or on a value that IS supported elsewhere in
    the document. Both are the failure enforcement exists to prevent, so each
    term is given a row that fails if the term is removed.
    """

    def test_unsupported_and_no_global_support_enforces(self):
        """All three conditions true: the fabrication case."""
        spec = _spec()
        report = build_citation_report(
            {ENFORCEABLE: [1]}, spec, [mk(IRRELEVANT, 1)], nli=None)
        rec = _record_for(report, ENFORCEABLE)

        assert rec.verdict == "UNSUPPORTED"
        assert rec.global_supported is False
        assert rec.would_enforce is True

    def test_unsupported_but_globally_supported_does_not_enforce(self):
        """
        Third condition false: miscitation, not fabrication.

        The value is stated in the document, just not in the passage cited. The
        citation is wrong; the value is not. Enforcing here would delete a
        correct extraction, so this row is what the `g is False` term protects.
        """
        spec = _spec()
        chunks = [mk(IRRELEVANT, 1), mk(SUPPORTING, 2)]
        report = build_citation_report({ENFORCEABLE: [1]}, spec, chunks, nli=None)
        rec = _record_for(report, ENFORCEABLE)

        assert rec.verdict == "UNSUPPORTED"
        assert rec.global_supported is True
        assert rec.would_enforce is False, (
            "enforcement fired on a value that IS supported elsewhere in the "
            "document; that deletes a correct extraction over a bad citation"
        )

    def test_non_enforceable_policy_never_enforces(self):
        """
        Second condition false.

        The field verifies exactly as badly as the enforcing case above, so if
        this row passes while that one enforces, the policy term is doing the
        work. If the policy term is deleted, this row fails.
        """
        spec = _spec()
        report = build_citation_report(
            {NON_ENFORCEABLE: [1]}, spec, [mk(IRRELEVANT, 1)], nli=None)
        rec = _record_for(report, NON_ENFORCEABLE)

        assert rec.verdict == "UNSUPPORTED"
        assert rec.global_supported is False
        assert rec.would_enforce is False, (
            "enforcement fired on a field with no enforceable policy"
        )

    def test_supported_never_enforces(self):
        """First condition false."""
        spec = _spec()
        report = build_citation_report(
            {ENFORCEABLE: [4]}, spec, [mk(SUPPORTING, 4)], nli=None)
        rec = _record_for(report, ENFORCEABLE)

        assert rec.verdict == "SUPPORTED"
        assert rec.would_enforce is False

    def test_global_audit_runs_only_when_the_citation_fails(self):
        """
        The audit is conditional, and the condition is `verdict ==
        "UNSUPPORTED"`.

        Inverting that comparison survived mutation. Asserting that a SUPPORTED
        record leaves global_supported unset makes the inversion detectable, and
        the behaviour is worth pinning in its own right: the audit scans every
        chunk, so running it on the majority of fields that verify would be the
        expensive path taken by default.
        """
        spec = _spec()
        report = build_citation_report(
            {ENFORCEABLE: [4]}, spec, [mk(SUPPORTING, 4)], nli=None)
        rec = _record_for(report, ENFORCEABLE)

        assert rec.verdict == "SUPPORTED"
        assert rec.global_supported is None, (
            "the global audit ran on a citation that verified; it is meant to "
            "run only to distinguish miscitation from fabrication"
        )


class TestLoopControlFlow:
    """
    `continue` mutated to `break` survived twice.

    A `break` in either skip path truncates the report at the first skipped
    entry, so every field cited after it silently loses its record. Silent
    truncation is the worst failure mode available to this function: the
    downstream consumer sees a shorter report, not an error.
    """

    def test_non_verifiable_subfield_does_not_stop_later_fields(self):
        """
        The path that normalises to None.

        Reaching this branch requires a CHARACTERISTIC sub-field listed in
        _SKIP_SUBS. Section-scalar paths never normalise to None; they fall
        through unchanged and produce an UNSCORED record, which is a different
        branch. Getting the input right matters here: an invented section path
        does not normalise to None, so a test using one would pass while never
        executing the line it is written to guard.
        """
        spec = _spec()
        char_name = spec.characteristic_specification.characteristics[0].name
        skipped = f"characteristic[{char_name}].evidence_snippet"
        assert normalise_field_path(skipped, spec) is None, (
            "this path no longer normalises to None, so the test would not "
            "reach the branch it exists to cover"
        )

        citations = {skipped: [1], ENFORCEABLE: [4]}
        report = build_citation_report(citations, spec, [mk(SUPPORTING, 4)], nli=None)

        rec = _record_for(report, ENFORCEABLE)
        assert rec.verdict == "SUPPORTED", (
            "a field cited AFTER a non-verifiable sub-field was not processed, "
            "so the skip is terminating the loop rather than skipping one entry"
        )
        assert not [r for r in report if r.field_path == skipped], (
            "a non-verifiable sub-field produced a record of its own"
        )

    def test_stated_filter_path_does_not_stop_later_fields(self):
        """The second skip path, which defers to the dedicated filter sweep."""
        spec = _spec()
        stated_filter = next(iter(_STATED_FILTER_FIELDS))
        citations = {stated_filter: [1], ENFORCEABLE: [4]}
        report = build_citation_report(citations, spec, [mk(SUPPORTING, 4)], nli=None)

        rec = _record_for(report, ENFORCEABLE)
        assert rec.verdict == "SUPPORTED"

    def test_a_cited_field_is_not_also_reported_as_uncited(self):
        """
        The cited-path set, which the UNCITED sweep consults.

        Mutating `cited_paths.add(field_path)` to `add(None)` survived. Under
        that mutation the set never fills, so every successfully cited field is
        ALSO emitted as UNCITED, and an enforceable one would then be marked
        for enforcement despite having verified.
        """
        spec = _spec()
        report = build_citation_report(
            {ENFORCEABLE: [4]}, spec, [mk(SUPPORTING, 4)], nli=None)

        matching = [r for r in report if r.field_path == ENFORCEABLE]
        assert len(matching) == 1, (
            f"{len(matching)} records for one cited field; a verified field is "
            "also being reported as uncited"
        )
        assert matching[0].verdict == "SUPPORTED"


class TestListValuedFields:
    """
    The universe-rule sweep.

    `spec.data_specification.universe_rules or []` mutated to `and []` survived.
    That substitution makes the expression evaluate to `[]` whenever the rules
    are present, so a populated list produces no records at all: the sweep goes
    quiet in exactly the case it exists for.
    """

    def test_populated_universe_rules_produce_one_record_each(self):
        spec = _spec()
        spec.data_specification.universe_rules = [
            "Bonds rated below investment grade are excluded.",
            "Bonds with less than one year to maturity are excluded.",
        ]
        report = build_citation_report({}, spec, [mk(IRRELEVANT, 0)], nli=None)

        entries = [r for r in report
                   if r.field_path.startswith("data_specification.universe_rules[")]
        assert len(entries) == 2, (
            f"{len(entries)} records for 2 universe rules; the list sweep is "
            "not emitting one record per entry"
        )
        assert {r.value for r in entries} == set(spec.data_specification.universe_rules)
        for r in entries:
            assert r.claim == r.value, (
                "a list entry IS its own claim; no template is applied to it"
            )
            assert r.would_enforce is False, (
                "list entries are never enforceable: nulling one entry of a "
                "list is not a defined operation"
            )

    def test_empty_universe_rules_produce_no_records(self):
        spec = _spec()
        spec.data_specification.universe_rules = []
        report = build_citation_report({}, spec, [mk(IRRELEVANT, 0)], nli=None)

        assert not [r for r in report
                    if r.field_path.startswith("data_specification.universe_rules[")]

    def test_blank_entries_are_skipped_without_stopping_the_rest(self):
        spec = _spec()
        spec.data_specification.universe_rules = [
            "   ", "Bonds rated below investment grade are excluded."]
        report = build_citation_report({}, spec, [mk(IRRELEVANT, 0)], nli=None)

        entries = [r for r in report
                   if r.field_path.startswith("data_specification.universe_rules[")]
        assert len(entries) == 1, (
            "a blank entry either produced a record or terminated the sweep"
        )
        assert entries[0].value.startswith("Bonds rated")


def test_report_is_not_empty_for_a_populated_spec():
    """
    A guard against the whole function degenerating.

    Several mutants deleted a constructor argument outright. If a future one
    made the function return early, every assertion above that uses `next`
    would raise StopIteration rather than fail with a readable message, so the
    non-degeneracy is stated once, plainly.
    """
    spec = _spec()
    report = build_citation_report({}, spec, [mk(IRRELEVANT, 0)], nli=None)
    assert report, "no records at all for a fully populated specification"
    assert all(r.field_path for r in report), "a record with no field path"


def test_next_raises_clearly_when_a_path_is_absent():
    """
    The helper used throughout this module fails loudly on a missing record.

    Stated explicitly so that a reader of a future failure knows a
    StopIteration from `_record_for` means "no record was emitted for this
    path", not "the assertion was wrong".
    """
    with pytest.raises(StopIteration):
        _record_for([], ENFORCEABLE)
