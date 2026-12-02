"""
The consensus provenance log: its exact keys, and its boundary conditions.

Mutation testing left 52 survivors in build_consensus and 27 in
_record_unanimous_uncited. Inspecting them showed two clusters, and they need
different treatment.

CLUSTER ONE, roughly half: the string KEYS of the emitted provenance
dictionaries, mutated to "XXversionsXX" or "VERSIONS". These look like trivial
mutants and are not. consensus_spec.json and its provenance log are consumed
downstream by compare_runs and by the reporting layer, which look keys up by
name. A renamed key does not raise; the consumer reads None and reports nothing,
so the failure is silent and the log appears merely empty. The existing property
tests assert what the consensus VALUES are and never that the log is shaped the
way its readers expect.

CLUSTER TWO, the smaller and more serious half: genuine boundary conditions.
`len(voters) < len(versions)` mutated to `<=`, `len(set(names)) > 1` to `>= 1`,
`support * 2 < len(versions)` to `<=`, `values[0] is None or ...` to `and`, and
`sort_keys=True` to `False`. Each changes which fields are recorded, or which
value wins.

Not every survivor here is worth killing. `Counter(ser).most_common(1)[0]`
mutated to `most_common(2)[0]` is an EQUIVALENT mutant: both index [0] and take
the same element, so no test can distinguish them and none should try. That is
noted rather than chased.
"""

from __future__ import annotations

import json

import pytest

from llm_pipeline.stage1_extraction import consensus
from llm_pipeline.stage1_extraction.schema import CharacteristicDef

from tests.test_consistency import _make_spec


@pytest.fixture
def results(tmp_path, monkeypatch):
    monkeypatch.setattr(consensus, "RESULTS_DIR", tmp_path)
    return tmp_path


def _char(name="Spread", **kw):
    base = dict(representation="continuous", scale="rank / (N+1) - 0.5",
                scale_type="rank_normalized_half", lag_months=1)
    base.update(kw)
    return CharacteristicDef(name=name, **base)


def _write(results_dir, versions, specs):
    for v, s in zip(versions, specs):
        (results_dir / f"strategy_spec_{v}_enforced.json").write_text(
            json.dumps(s, default=str), encoding="utf-8")


def _build(results_dir, tmp_path, specs, versions=None):
    versions = versions or [f"r{i}" for i in range(len(specs))]
    _write(results_dir, versions, specs)
    return consensus.build_consensus(
        versions, None, tmp_path / "consensus_spec.json")


def _provenance(tmp_path):
    p = tmp_path / "consensus_spec_provenance.json"
    assert p.exists(), (
        "no provenance file written next to the consensus spec; the log is the "
        "record of every vote margin and cannot be optional"
    )
    return json.loads(p.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Cluster one: the shape of the log its readers depend on
# ---------------------------------------------------------------------------

#: Top-level keys of the provenance log. Written out rather than derived, so a
#: rename fails here and is fixed deliberately in both producer and consumer.
EXPECTED_TOP_LEVEL = {
    "versions",
    "votes",
    "overrides",
    "name_alignments",
    "minority_characteristics",
    "unanimous_uncited",
    "unverifiable_consumed",
    "evidence_conflicts",   # per-run detector output aggregated here
    "null_consumed",        # consumed fields null in the consensus
    "free_text_source",
}

#: Keys of a single vote entry, when the runs disagreed.
EXPECTED_VOTE_KEYS = {"field", "consumed_by_stage2", "values", "winner", "margin"}


def test_provenance_top_level_keys_are_exactly_as_documented(results, tmp_path):
    """
    A renamed key is silent: the consumer reads None and reports nothing, so
    the log looks empty rather than broken.
    """
    specs = [_make_spec(n_factors_K=k).model_dump() for k in (5, 5, 7)]
    _build(results, tmp_path, specs)
    prov = _provenance(tmp_path)

    assert set(prov) == EXPECTED_TOP_LEVEL, (
        f"provenance keys changed.\n  added: {sorted(set(prov) - EXPECTED_TOP_LEVEL)}"
        f"\n  removed: {sorted(EXPECTED_TOP_LEVEL - set(prov))}\n"
        "Downstream readers look these up by name and get None on a rename, so "
        "a change here must be made in the consumers in the same commit."
    )


def test_vote_entry_keys_are_exactly_as_documented(results, tmp_path):
    specs = [_make_spec(n_factors_K=k).model_dump() for k in (5, 5, 7)]
    _build(results, tmp_path, specs)
    prov = _provenance(tmp_path)

    assert prov["votes"], "a 2-1 disagreement produced no vote entry"
    for entry in prov["votes"]:
        assert set(entry) >= EXPECTED_VOTE_KEYS, (
            f"vote entry missing keys: {sorted(EXPECTED_VOTE_KEYS - set(entry))}"
        )


def test_versions_and_free_text_source_carry_the_run_tags(results, tmp_path):
    """
    Two scalar fields of the log, asserted for content rather than presence.

    `free_text_source` names the run whose free-text fields were taken verbatim.
    A reader cannot audit an unvoted field without knowing where it came from.
    """
    specs = [_make_spec(n_factors_K=5).model_dump() for _ in range(3)]
    versions = ["va", "vb", "vc"]
    _build(results, tmp_path, specs, versions=versions)
    prov = _provenance(tmp_path)

    assert prov["versions"] == versions
    assert prov["free_text_source"] == versions[0], (
        "free_text_source does not name the run the free text was taken from"
    )


def test_vote_records_the_winner_the_margin_and_every_voter(results, tmp_path):
    """
    The contents of a vote entry, which several mutants nulled or renamed.

    A vote entry that records the winner but not the losing values cannot be
    audited: a 2-1 split and a 3-0 agreement would read the same.
    """
    specs = [_make_spec(n_factors_K=k).model_dump() for k in (5, 5, 7)]
    versions = ["va", "vb", "vc"]
    _build(results, tmp_path, specs, versions=versions)
    prov = _provenance(tmp_path)

    k_vote = next(e for e in prov["votes"]
                  if e["field"] == "estimation_specification.n_factors_K")
    assert k_vote["winner"] == 5, "the majority value is not recorded as winner"
    assert k_vote["margin"] == "2/3", (
        f"margin is {k_vote['margin']!r}; a reader cannot tell 2-1 from 3-0 "
        "without it"
    )
    assert set(k_vote["values"]) == set(versions), (
        "not every voting run appears in the recorded values"
    )
    assert sorted(k_vote["values"].values()) == [5, 5, 7]
    assert k_vote["consumed_by_stage2"] is True, (
        "n_factors_K is read by Stage 2; the flag exists so a reader can tell "
        "which disagreements can break code generation"
    )


def test_unanimous_field_produces_no_vote_entry(results, tmp_path):
    """
    The log records disagreements, not agreements.

    If every field were logged the log would be unreadable, and the
    `len(set(ser)) > 1` guard is what keeps it to what matters.
    """
    specs = [_make_spec(n_factors_K=5).model_dump() for _ in range(3)]
    _build(results, tmp_path, specs)
    prov = _provenance(tmp_path)

    fields = {e["field"] for e in prov["votes"]}
    assert "estimation_specification.n_factors_K" not in fields, (
        "a field every run agreed on was logged as a vote"
    )


# ---------------------------------------------------------------------------
# Cluster two: the boundary conditions
# ---------------------------------------------------------------------------

def test_full_electorate_is_not_recorded_as_restricted(results, tmp_path):
    """
    `len(voters) < len(versions)` mutated to `<=` survived.

    Under `<=` every vote would carry restricted_electorate, including votes
    where all runs participated. The key exists to mark the exception, so
    marking every entry destroys its meaning.
    """
    specs = [_make_spec(n_factors_K=k).model_dump() for k in (5, 5, 7)]
    _build(results, tmp_path, specs)
    prov = _provenance(tmp_path)

    section_votes = [e for e in prov["votes"] if "characteristic" not in e["field"]]
    assert section_votes, "no section-level vote to check"
    for entry in section_votes:
        assert "restricted_electorate" not in entry, (
            f"{entry['field']} is marked as having a restricted electorate, but "
            "every run voted on it"
        )


def test_characteristic_found_by_a_minority_restricts_the_electorate(results, tmp_path):
    """
    The other side of the same boundary.

    A run that did not find a characteristic has no opinion on its window,
    rather than an opinion of None. Recording that the electorate was narrowed
    is what lets a reader see the margin is over 1 of 3, not 3 of 3.
    """
    common = [_char("Spread")]
    rare = [_char("Spread"), _char("Rare", lookback_months=12)]
    specs = [
        _make_spec(characteristics=common).model_dump(),
        _make_spec(characteristics=common).model_dump(),
        _make_spec(characteristics=rare).model_dump(),
    ]
    _build(results, tmp_path, specs)
    prov = _provenance(tmp_path)

    assert prov["minority_characteristics"], (
        "a characteristic found by one run of three was not recorded as "
        "minority-supported"
    )
    entry = next(m for m in prov["minority_characteristics"]
                 if m["characteristic"] == "Rare")
    assert entry["support"] == "1/3"
    assert entry["present_in"] == ["r2"]
    assert sorted(entry["absent_from"]) == ["r0", "r1"]


def test_characteristic_missing_from_the_base_run_is_not_dropped(results, tmp_path):
    """
    Membership must not be gated on run one.

    Found by writing this module. The loop iterated run one's characteristic
    list, so a characteristic two of three runs found vanished from the
    canonical specification, with no provenance entry, whenever run one missed
    it. The module's own comment states the opposite intent: dropping silently
    would let "a real characteristic that retrieval reached inconsistently
    vanish without trace".

    The existing property test P5 could not catch this because its generator
    gives every run the SAME characteristic set, so it never exercises
    disagreement about membership.
    """
    common = [_char("Spread")]
    with_rare = [_char("Spread"), _char("Rare", lookback_months=12)]
    specs = [
        _make_spec(characteristics=common).model_dump(),     # base lacks it
        _make_spec(characteristics=with_rare).model_dump(),
        _make_spec(characteristics=with_rare).model_dump(),
    ]
    _build(results, tmp_path, specs)
    spec = json.loads((tmp_path / "consensus_spec.json").read_text())
    names = [c["name"]
             for c in spec["characteristic_specification"]["characteristics"]]

    assert "Rare" in names, (
        "a characteristic found by 2 of 3 runs was dropped from the canonical "
        "specification because run one did not find it"
    )
    prov = _provenance(tmp_path)
    entry = next(m for m in prov["minority_characteristics"]
                 if m["characteristic"] == "Rare")
    assert entry["support"] == "2/3"
    assert entry["absent_from_base_run"] is True, (
        "the case that used to be silent is not marked, so a reader cannot "
        "distinguish it from an ordinary minority characteristic"
    )
    assert entry["minority_supported"] is False, (
        "2 of 3 is a majority; flagging it as minority-supported would "
        "understate its standing"
    )


def test_canonical_characteristics_do_not_depend_on_run_order(results, tmp_path):
    """
    The property the previous implementation violated.

    Listing the same runs in a different order must not change which
    characteristics survive into the canonical specification.
    """
    import itertools

    common = [_char("Spread")]
    with_rare = [_char("Spread"), _char("Rare", lookback_months=12)]
    variants = [common, with_rare, with_rare]

    produced = set()
    for i, perm in enumerate(itertools.permutations(variants)):
        out = tmp_path / f"consensus_{i}.json"
        versions = [f"p{i}_{j}" for j in range(len(perm))]
        _write(results, versions, [_make_spec(characteristics=c).model_dump()
                                   for c in perm])
        consensus.build_consensus(versions, None, out)
        spec = json.loads(out.read_text())
        produced.add(tuple(sorted(
            c["name"]
            for c in spec["characteristic_specification"]["characteristics"])))

    assert len(produced) == 1, (
        f"the canonical characteristic set depends on run ordering: {produced}"
    )


def test_minority_threshold_is_strict(results, tmp_path):
    """
    `support * 2 < len(versions)` mutated to `<=` survived.

    With four runs, support of exactly two is half, not a minority. Under `<=`
    an evenly split characteristic would be reported as minority-supported,
    which understates the disagreement: a 2-2 split is a tie needing
    adjudication, not a fringe entry.
    """
    common = [_char("Spread")]
    both = [_char("Spread"), _char("Half", lookback_months=6)]
    specs = [
        _make_spec(characteristics=both).model_dump(),
        _make_spec(characteristics=both).model_dump(),
        _make_spec(characteristics=common).model_dump(),
        _make_spec(characteristics=common).model_dump(),
    ]
    _build(results, tmp_path, specs)
    prov = _provenance(tmp_path)

    half = [m for m in prov["minority_characteristics"]
            if "Half" in json.dumps(m)]
    for entry in half:
        assert entry.get("minority_supported") is False, (
            "a characteristic supported by exactly half the runs is reported as "
            "minority-supported; two of four is a tie, not a minority"
        )


def test_vote_is_insensitive_to_dictionary_key_order(results, tmp_path):
    """
    `json.dumps(v, sort_keys=True)` mutated to `sort_keys=False` survived.

    Votes are counted over serialised values. Without sorted keys, two runs
    holding the SAME mapping with different insertion order serialise to
    different strings and their votes are split, so a unanimous field can be
    recorded as a three-way disagreement.

    hyperparameters is the field this bites: a free-form mapping whose key
    order follows whatever the model emitted.
    """
    hp_a = {"alpha": 0.1, "beta": 0.2}
    hp_b = {"beta": 0.2, "alpha": 0.1}          # same mapping, other order
    specs = []
    for hp in (hp_a, hp_b, hp_a):
        s = _make_spec().model_dump()
        s["estimation_specification"]["hyperparameters"] = hp
        specs.append(s)
    _build(results, tmp_path, specs)
    prov = _provenance(tmp_path)

    hp_votes = [e for e in prov["votes"]
                if e["field"] == "estimation_specification.hyperparameters"]
    assert not hp_votes, (
        "three runs holding the same mapping were recorded as disagreeing; the "
        "vote is being taken over key ORDER rather than over content"
    )


class TestUnanimousUncited:
    """
    `_record_unanimous_uncited`: a field every run agreed on and none cited.

    Unanimity alone is ambiguous, so the absence of any citation across all runs
    is what separates reliable extraction from a systematic shared error.
    """

    def _assessment(self, results_dir, version, path, quality):
        (results_dir / f"extraction_result_{version}.json").write_text(
            json.dumps({"field_assessment": {
                path: {"evidence_status": "NOT_CITED", "source_quality": quality}
            }}), encoding="utf-8")

    def test_unanimous_and_uncited_is_flagged(self, results, tmp_path):
        path = "estimation_specification.n_factors_K"
        specs = [_make_spec(n_factors_K=5).model_dump() for _ in range(3)]
        versions = ["va", "vb", "vc"]
        for v in versions:
            self._assessment(results, v, path, 0)
        _build(results, tmp_path, specs, versions=versions)
        prov = _provenance(tmp_path)

        flagged = [e for e in prov["unanimous_uncited"] if e["field"] == path]
        assert flagged, "a unanimous, uncited consumed field was not flagged"
        entry = flagged[0]
        assert entry["value"] == 5, "the flag does not carry the agreed value"
        assert entry["consumed_by_stage2"] is True
        assert set(entry["evidence_status"]) == set(versions), (
            "the per-run evidence status is not recorded, so a reader cannot "
            "see whether the absence was uniform"
        )
        assert entry["note"], "no note explaining what the flag means"

    def test_a_cited_field_is_not_flagged(self, results, tmp_path):
        """
        The guard: source_quality above INFERENCE means a chunk supported it.

        Without this, the flag would fire on every unanimous field and carry no
        information.
        """
        path = "estimation_specification.n_factors_K"
        specs = [_make_spec(n_factors_K=5).model_dump() for _ in range(3)]
        versions = ["va", "vb", "vc"]
        for v in versions:
            self._assessment(results, v, path, 2)   # cited
        _build(results, tmp_path, specs, versions=versions)
        prov = _provenance(tmp_path)

        assert not [e for e in prov["unanimous_uncited"] if e["field"] == path], (
            "a field cited in every run was flagged as uncited"
        )

    def test_a_disagreed_field_is_not_flagged(self, results, tmp_path):
        """
        `values[0] is None or any(...)` mutated to `and` survived.

        Under `and` the skip requires BOTH a null first value and disagreement,
        so a non-null field the runs disagree about would fall through and be
        flagged as unanimous. Disagreement is consensus's business, not this
        function's.
        """
        path = "estimation_specification.n_factors_K"
        specs = [_make_spec(n_factors_K=k).model_dump() for k in (5, 5, 7)]
        versions = ["va", "vb", "vc"]
        for v in versions:
            self._assessment(results, v, path, 0)
        _build(results, tmp_path, specs, versions=versions)
        prov = _provenance(tmp_path)

        assert not [e for e in prov["unanimous_uncited"] if e["field"] == path], (
            "a field the runs disagreed on was flagged as agreed by every run"
        )

    def test_absent_extraction_results_record_unavailable_not_empty(
            self, results, tmp_path):
        """
        None and [] mean different things here.

        [] asserts the check ran and found nothing. None says it could not run.
        Collapsing them would let a missing artefact read as a clean result.
        """
        specs = [_make_spec(n_factors_K=5).model_dump() for _ in range(3)]
        _build(results, tmp_path, specs)          # no extraction_result files
        prov = _provenance(tmp_path)

        assert prov["unanimous_uncited"] is None, (
            "with no extraction results available the field must be None "
            "(unavailable), not [] (checked and clean)"
        )


def test_equivalent_mutant_is_recorded_not_chased():
    """
    Not a behavioural test. A note in executable form.

    `Counter(ser).most_common(1)[0]` mutated to `most_common(2)[0]` survives and
    always will: both expressions index [0] of a list ordered by count, so they
    return the same element whenever the list is non-empty. It is an equivalent
    mutant. Recording it here stops it being re-triaged on every future run, and
    keeps the surviving-mutant count honest: it is not a gap.
    """
    from collections import Counter

    counted = Counter(["a", "a", "b"])
    assert counted.most_common(1)[0] == counted.most_common(2)[0]
