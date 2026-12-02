"""
The adjudication record.

Where the pipeline flags an ambiguity it cannot resolve without encoding a
judgement, a human resolves it and the resolution is recorded here.  These tests
enforce the properties that make the record trustworthy:

    - an unreviewed item never alters the specification
    - "reviewed and agreed" is distinguishable from "not reviewed"
    - re-running consensus does not discard decisions already made
    - a failed override is reported, not silently dropped

Run with: pytest tests/test_adjudication.py -v
"""

from __future__ import annotations

import json

import pytest

from llm_pipeline.stage1_extraction.adjudication import (
    DECISIONS,
    FLAG_KINDS,
    adjudication_summary,
    apply_adjudications,
    build_adjudication_sheet,
)

from test_consistency import _make_spec


@pytest.fixture
def provenance():
    return {
        "versions": ["r1", "r2", "r3"],
        "votes": [
            {"field": "portfolio_construction_specification.weighting",
             "consumed_by_stage2": True, "margin": "2/3",
             "winner": "equal", "values": {"r1": "equal", "r2": "equal",
                                            "r3": "value"}},
            {"field": "strategy_name", "consumed_by_stage2": False,
             "margin": "2/3", "winner": "A", "values": {"r1": "A", "r2": "A",
                                                         "r3": "B"}},
        ],
        "unanimous_uncited": [
            {"field": "estimation_specification.n_factors_K", "value": 5,
             "consumed_by_stage2": True, "note": "agreed everywhere, cited nowhere"},
        ],
        "minority_characteristics": [
            {"characteristic": "Rare", "support": "1/3",
             "present_in": ["r1"], "absent_from": ["r2", "r3"],
             "minority_supported": True},
        ],
        "name_alignments": [
            {"normalised": "mom 6m", "raw_names": {"r1": "Mom. 6m", "r2": "Mom 6m",
                                                    "r3": "Mom 6m"}},
        ],
    }


@pytest.fixture
def sheet(provenance):
    return build_adjudication_sheet(provenance, "v36_family")


class TestSheetConstruction:

    def test_every_flagged_item_appears(self, sheet):
        assert sheet["n_items"] == 5   # 2 votes + 1 unanimous + 1 minority + 1 alignment

    def test_all_items_start_pending(self, sheet):
        assert all(e["decision"] == "PENDING" for e in sheet["items"])
        assert sheet["n_pending"] == sheet["n_items"]

    def test_consumed_and_unconsumed_votes_are_distinguished(self, sheet):
        kinds = {e["field"]: e["kind"] for e in sheet["items"] if "field" in e}
        assert kinds["portfolio_construction_specification.weighting"] == \
            "contested_consumed"
        assert kinds["strategy_name"] == "contested_other"

    def test_items_are_ordered_by_consequence(self, sheet):
        """Unsupported consumed fields are reviewed before cosmetic alignments."""
        order = [e["kind"] for e in sheet["items"]]
        assert order.index("unanimous_uncited") < order.index("name_alignment")

    def test_sheet_is_keyed_to_its_consensus_run(self, sheet):
        assert sheet["consensus_tag"] == "v36_family"

    def test_keys_are_unique(self, sheet):
        keys = [e["key"] for e in sheet["items"]]
        assert len(keys) == len(set(keys))

    def test_empty_provenance_yields_an_empty_sheet(self):
        s = build_adjudication_sheet({}, "tag")
        assert s["n_items"] == 0 and s["items"] == []


class TestDecisionsSurviveRegeneration:

    def test_existing_decision_is_preserved(self, provenance, sheet):
        sheet["items"][0]["decision"] = "ACCEPT"
        sheet["items"][0]["reason"] = "checked against the paper"
        regenerated = build_adjudication_sheet(provenance, "v36_family",
                                               existing=sheet)
        kept = [e for e in regenerated["items"] if e["key"] == sheet["items"][0]["key"]][0]
        assert kept["decision"] == "ACCEPT"
        assert kept["reason"] == "checked against the paper"

    def test_new_items_appear_as_pending(self, provenance, sheet):
        sheet["items"][0]["decision"] = "ACCEPT"
        provenance["votes"].append({
            "field": "evaluation_specification.benchmark",
            "consumed_by_stage2": True, "margin": "2/3", "winner": "zero",
            "values": {"r1": "zero", "r2": "zero", "r3": "index"},
        })
        regenerated = build_adjudication_sheet(provenance, "v36_family",
                                               existing=sheet)
        new = [e for e in regenerated["items"]
               if e.get("field") == "evaluation_specification.benchmark"][0]
        assert new["decision"] == "PENDING"

    def test_pending_count_reflects_preserved_decisions(self, provenance, sheet):
        for e in sheet["items"]:
            e["decision"] = "ACCEPT"
        regenerated = build_adjudication_sheet(provenance, "v36_family",
                                               existing=sheet)
        assert regenerated["n_pending"] == 0


class TestApplication:

    def _spec(self):
        return _make_spec().model_dump()

    def test_pending_never_alters_the_spec(self, sheet):
        spec = self._spec()
        out, applied = apply_adjudications(spec, sheet)
        assert applied == []
        assert out == spec

    def test_accept_is_recorded_without_effect(self, sheet):
        spec = self._spec()
        for e in sheet["items"]:
            e["decision"] = "ACCEPT"
        out, applied = apply_adjudications(spec, sheet)
        assert out == spec
        assert applied == []   # no change made; the decision lives in the sheet

    def test_override_replaces_the_value(self, sheet):
        spec = self._spec()
        item = [e for e in sheet["items"]
                if e.get("field") == "portfolio_construction_specification.weighting"][0]
        item["decision"] = "OVERRIDE"
        item["value"] = "value_weighted"
        item["reason"] = "paper states value weighting in Table 3"
        out, applied = apply_adjudications(spec, sheet)
        assert out["portfolio_construction_specification"]["weighting"] == "value_weighted"
        assert applied[0]["applied"] is True
        assert applied[0]["reason"] == "paper states value weighting in Table 3"

    def test_remove_drops_the_characteristic(self, sheet):
        spec = _make_spec().model_dump()
        spec["characteristic_specification"]["characteristics"].append(
            {"name": "Rare", "representation": "continuous",
             "scale": "rank / (N+1) - 0.5", "lag_months": 1})
        item = [e for e in sheet["items"] if e.get("characteristic") == "Rare"][0]
        item["decision"] = "REMOVE"
        item["reason"] = "not in the paper; retrieval artefact"
        out, applied = apply_adjudications(spec, sheet)
        names = {c["name"] for c in out["characteristic_specification"]["characteristics"]}
        assert "Rare" not in names
        assert applied[0]["applied"] is True

    def test_failed_override_is_reported_not_dropped(self, sheet):
        """
        A silently unapplied override would leave the specification and the
        audit record disagreeing about what was decided.
        """
        spec = self._spec()
        item = sheet["items"][0]
        item["decision"] = "OVERRIDE"
        item["field"] = "no_such_section.no_such_field"
        item["value"] = 1
        _, applied = apply_adjudications(spec, sheet)
        assert applied[0]["applied"] is False
        assert "error" in applied[0]

    def test_input_spec_is_not_mutated(self, sheet):
        spec = self._spec()
        original = json.dumps(spec, sort_keys=True, default=str)
        item = [e for e in sheet["items"]
                if e.get("field") == "portfolio_construction_specification.weighting"][0]
        item["decision"] = "OVERRIDE"
        item["value"] = "value_weighted"
        apply_adjudications(spec, sheet)
        assert json.dumps(spec, sort_keys=True, default=str) == original

    def test_defer_records_review_without_change(self, sheet):
        spec = self._spec()
        for e in sheet["items"]:
            e["decision"] = "DEFER"
        out, applied = apply_adjudications(spec, sheet)
        assert out == spec and applied == []


class TestSummaryStatistic:

    def test_counts_pending_and_resolved(self, sheet):
        sheet["items"][0]["decision"] = "ACCEPT"
        sheet["items"][1]["decision"] = "OVERRIDE"
        s = adjudication_summary(sheet)
        assert s["adjudication_items"] == 5
        assert s["adjudication_resolved"] == 2
        assert s["adjudication_pending"] == 3

    def test_breakdown_by_kind_sums_to_total(self, sheet):
        s = adjudication_summary(sheet)
        assert sum(s["adjudication_by_kind"].values()) == s["adjudication_items"]

    def test_every_permitted_decision_appears_in_the_breakdown(self, sheet):
        s = adjudication_summary(sheet)
        assert set(s["adjudication_by_decision"]) == set(DECISIONS)

    def test_all_flag_kinds_are_representable(self, sheet):
        s = adjudication_summary(sheet)
        assert set(s["adjudication_by_kind"]) == set(FLAG_KINDS)


class TestSetPathWithDottedCharacteristicNames:
    """
    Characteristic names contain dots and brackets: "Mom. 6m log(Spread)".

    _set_path originally located the sub-field by splitting the path at the
    FIRST dot, which for these names truncated the name mid-way and wrote the
    value under a junk key on the matched characteristic -- while returning
    True.  The apply audit then recorded applied=True with the target field
    unchanged: a silently wrong success, the worst failure mode an audit
    record can have.  Caught in a dry run of the first real v36 adjudication,
    where the lag override on "Mom. 6m log(Spread)" reported success and
    changed nothing.
    """

    def _spec_with(self, name):
        spec = _make_spec().model_dump()
        spec["characteristic_specification"]["characteristics"] = [
            {"name": name, "representation": "continuous", "lag_months": 6},
        ]
        return spec

    def _sheet_with_override(self, name, field, value):
        return {"consensus_tag": "t", "items": [{
            "key": f"vote:characteristic[{name}].{field}",
            "kind": "contested_consumed", "decision": "OVERRIDE",
            "reason": "r", "field": f"characteristic[{name}].{field}",
            "value": value,
        }]}

    @pytest.mark.parametrize("name", [
        "Mom. 6m log(Spread)",   # dot in name AND parentheses
        "Mom. 6m",               # dot in name
        "Equity market cap.",    # trailing dot
        "Spread",                # no dot
    ])
    def test_override_lands_on_the_named_field(self, name):
        spec = self._spec_with(name)
        sheet = self._sheet_with_override(name, "lag_months", 1)
        new, applied = apply_adjudications(spec, sheet)
        [char] = new["characteristic_specification"]["characteristics"]

        assert applied[0]["applied"] is True
        assert char["lag_months"] == 1, (
            f"override on {name!r} reported success but lag_months is "
            f"{char['lag_months']}; the value went to a junk key"
        )
        junk = [k for k in char if "]" in k or k.startswith(" ")]
        assert not junk, f"value written under junk key(s): {junk}"

    def test_path_without_subfield_fails_loudly(self):
        spec = self._spec_with("Spread")
        sheet = self._sheet_with_override("Spread", "", None)
        sheet["items"][0]["field"] = "characteristic[Spread]"
        _, applied = apply_adjudications(spec, sheet)
        assert applied[0]["applied"] is False


class TestEvidenceConflictItems:
    """
    Source-level ambiguity reaches the human.

    The EvidenceConflictDetector fires on date_range_start (main text:
    December 1999; table notes: January 1999); without this wiring the
    conflicts would stay inside the per-run extraction results and the
    reviewer resolving the field would not see that the source itself
    disagrees. These pin the wiring:
    conflicts in the consensus provenance become PENDING sheet items of their
    own kind, ordered directly after unverifiable_consumed.
    """

    def _prov(self):
        return {
            "versions": ["r1", "r2"],
            "evidence_conflicts": [{
                "field": "data_specification.date_range_start",
                "candidates": ["1999-01", "1999-12"],
                "chunks": [46, 84],
                "runs_reporting": 9,
            }],
        }

    def test_conflict_becomes_a_pending_item(self):
        sheet = build_adjudication_sheet(self._prov(), "t")
        [item] = [e for e in sheet["items"] if e["kind"] == "evidence_conflict"]
        assert item["decision"] == "PENDING"
        assert item["candidates"] == ["1999-01", "1999-12"]
        assert item["chunks"] == [46, 84]

    def test_conflicts_sort_directly_after_unverifiable(self):
        prov = self._prov()
        prov["unverifiable_consumed"] = [
            {"field": "estimation_specification.model_type", "value": "IPCA"}]
        prov["votes"] = [
            {"field": "estimation_specification.n_factors_K",
             "consumed_by_stage2": True, "margin": "1/2", "winner": 5,
             "values": {"r1": 5, "r2": 7}}]
        sheet = build_adjudication_sheet(prov, "t")
        kinds = [e["kind"] for e in sheet["items"]]
        assert kinds.index("unverifiable_consumed") < kinds.index("evidence_conflict")
        assert kinds.index("evidence_conflict") < kinds.index("contested_consumed")

    def test_recorded_decision_survives_a_rebuild(self):
        sheet = build_adjudication_sheet(self._prov(), "t")
        for e in sheet["items"]:
            e["decision"], e["reason"] = "ACCEPT", "source conflict recorded"
        rebuilt = build_adjudication_sheet(self._prov(), "t", existing=sheet)
        [item] = [e for e in rebuilt["items"] if e["kind"] == "evidence_conflict"]
        assert item["decision"] == "ACCEPT"


class TestNullConsumedItems:
    """
    Unanimous nulls on consumed fields reach the human.

    factor_mean_spec is stated in the paper ('lambda is the average factor
    return estimated up to date t'); a unanimous null is invisible to the
    vote, the unverifiable list, and the citation report alike. These pin
    the automated completeness scan: every consumed null becomes a PENDING sheet item.
    """

    def test_null_consumed_becomes_a_pending_item(self):
        prov = {"versions": ["r1"], "null_consumed": [
            {"field": "estimation_specification.factor_mean_spec"}]}
        sheet = build_adjudication_sheet(prov, "t")
        [item] = [e for e in sheet["items"] if e["kind"] == "null_consumed"]
        assert item["decision"] == "PENDING"
        assert item["field"] == "estimation_specification.factor_mean_spec"
        assert "OVERRIDE" in item["note"]

    def test_ordering_after_conflicts_before_unanimous(self):
        prov = {
            "versions": ["r1"],
            "null_consumed": [{"field": "estimation_specification.max_iter"}],
            "evidence_conflicts": [{"field": "data_specification.date_range_start",
                                    "candidates": ["a", "b"], "chunks": [1]}],
            "unanimous_uncited": [{"field": "estimation_specification.n_factors_K",
                                   "value": 5}],
        }
        kinds = [e["kind"] for e in build_adjudication_sheet(prov, "t")["items"]]
        assert kinds.index("evidence_conflict") < kinds.index("null_consumed")
        assert kinds.index("null_consumed") < kinds.index("unanimous_uncited")
