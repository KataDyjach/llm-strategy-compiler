"""
Coverage guards for the consensus vote.

consensus_spec.json is the artifact Stage 2 reads (contract section 1), so a
field the vote skips is not merely unmeasured: it is carried verbatim from one
run, with no majority behind it and no entry in the provenance log.  That is a
data defect, not a reporting one.

A fixed list of characteristic sub-fields would do exactly this whenever the
schema grows (scale, derived_from, transformation and formula, three of them in
the contract's consumed set).

These tests fail if a schema addition is neither voted on nor deliberately
excluded.

Run with: pytest tests/test_consensus_coverage.py -v
"""

from __future__ import annotations

import json

import pytest

from llm_pipeline.stage1_extraction import consensus
from llm_pipeline.stage1_extraction.schema import CharacteristicDef, StrategySpec

from test_consistency import _make_spec


@pytest.fixture
def results_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(consensus, "RESULTS_DIR", tmp_path)
    return tmp_path


def _write_family(results, versions, specs):
    for v, s in zip(versions, specs):
        (results / f"strategy_spec_{v}_enforced.json").write_text(
            json.dumps(s, default=str), encoding="utf-8")


def _char(name="Spread", **kw):
    base = dict(representation="continuous", scale="rank / (N+1) - 0.5",
                scale_type="rank_normalized_half", lag_months=1)
    base.update(kw)
    return CharacteristicDef(name=name, **base)


class TestCharacteristicVoteCoverage:

    def test_every_characteristic_field_is_voted_or_excluded(self):
        """
        A schema addition must either be voted on or appear in _CHAR_NO_VOTE
        with a reason.  It must not fall through, as three consumed fields did.
        """
        # Voting iterates the characteristic's own keys, so a field escapes
        # only by being named in _CHAR_NO_VOTE.  Assert the exclusion set names
        # nothing outside the schema, which would be a stale entry.
        stale = consensus._CHAR_NO_VOTE - set(CharacteristicDef.model_fields)
        assert stale == set(), f"_CHAR_NO_VOTE names non-schema fields: {stale}"
        # Nothing consumed by Stage 2 may be excluded.
        from llm_pipeline.stage1_extraction.compare_runs import _CONSUMED_CHAR_LEAVES
        overlap = _CONSUMED_CHAR_LEAVES & consensus._CHAR_NO_VOTE
        assert overlap == {"name"}, (
            f"consumed characteristic fields excluded from voting: {overlap - {'name'}}"
        )

    def test_v36_fields_are_voted_on(self, results_dir, tmp_path, capsys):
        """
        derived_from, transformation and formula are in the contract's consumed
        set, so they must be voted on, not carried from run one.
        """
        specs = []
        for transformation in ("log", "log", "sqrt"):   # 2-1 majority for "log"
            s = _make_spec(characteristics=[
                _char(derived_from=["A", "B"], transformation=transformation,
                      formula="A/B")
            ]).model_dump()
            specs.append(s)
        versions = ["r1", "r2", "r3"]
        _write_family(results_dir, versions, specs)

        out = tmp_path / "consensus_spec.json"
        result = consensus.build_consensus(versions, None, out)
        char = result["characteristic_specification"]["characteristics"][0]
        assert char["transformation"] == "log", "majority not applied"

        prov = json.loads((tmp_path / "consensus_spec_provenance.json")
                          .read_text(encoding="utf-8"))
        voted = {v["field"] for v in prov["votes"]}
        assert any("transformation" in f for f in voted), (
            "transformation was not recorded as a contested vote"
        )

    def test_scale_expression_is_voted_on(self, results_dir, tmp_path, capsys):
        """
        scale carries the standardisation expression; scale_type carries only
        its category.  Two runs can agree on the type and differ on the
        expression, so voting on the type alone is insufficient.
        """
        specs = [
            _make_spec(characteristics=[_char(scale="rank / (N+1) - 0.5")]).model_dump(),
            _make_spec(characteristics=[_char(scale="rank / (N+1) - 0.5")]).model_dump(),
            _make_spec(characteristics=[_char(scale="rank / N - 0.5")]).model_dump(),
        ]
        versions = ["r1", "r2", "r3"]
        _write_family(results_dir, versions, specs)
        result = consensus.build_consensus(versions, None,
                                           tmp_path / "consensus_spec.json")
        char = result["characteristic_specification"]["characteristics"][0]
        assert char["scale"] == "rank / (N+1) - 0.5"


class TestSectionVoteCoverage:

    def test_sections_are_derived_not_listed(self, results_dir, tmp_path, capsys):
        """
        Every dict-valued section must be voted on.  A hardcoded section list
        would silently skip a section added to the schema.
        """
        specs = [_make_spec(n_factors_K=k).model_dump() for k in (5, 5, 7)]
        versions = ["r1", "r2", "r3"]
        _write_family(results_dir, versions, specs)
        result = consensus.build_consensus(versions, None,
                                           tmp_path / "consensus_spec.json")
        assert result["estimation_specification"]["n_factors_K"] == 5

    def test_all_specification_sections_present_in_output(self, results_dir,
                                                          tmp_path, capsys):
        specs = [_make_spec().model_dump() for _ in range(3)]
        versions = ["r1", "r2", "r3"]
        _write_family(results_dir, versions, specs)
        result = consensus.build_consensus(versions, None,
                                           tmp_path / "consensus_spec.json")
        for section in StrategySpec.model_fields:
            if section.endswith("_specification"):
                assert section in result, section


class TestProvenanceRecordsContestedFields:

    def test_contested_field_is_logged_with_its_margin(self, results_dir,
                                                       tmp_path, capsys):
        specs = [_make_spec(n_factors_K=k).model_dump() for k in (5, 5, 7)]
        versions = ["r1", "r2", "r3"]
        _write_family(results_dir, versions, specs)
        consensus.build_consensus(versions, None, tmp_path / "consensus_spec.json")
        prov = json.loads((tmp_path / "consensus_spec_provenance.json")
                          .read_text(encoding="utf-8"))
        assert prov["votes"], "no contested vote recorded"
        assert any("n_factors_K" in v.get("field", "") for v in prov["votes"])


# ===========================================================================
# name alignment, minority characteristics, vote annotations
# ===========================================================================

class TestCharacteristicNameAlignment:
    """
    Grouping by raw name split one characteristic into two when runs spelled it
    differently, so an entry every run found looked minority-supported and the
    canonical spec depended on which run was listed first.
    """

    @pytest.mark.parametrize("a,b", [
        ("Mom. 6m", "Mom 6m"),
        ("Mom 6m log(Spread)", "Mom 6m log Spread"),
        ("SPREAD", "spread"),
    ])
    def test_cosmetic_variants_group_together(self, a, b):
        assert consensus._normalise_char_name(a) == consensus._normalise_char_name(b)

    @pytest.mark.parametrize("a,b", [
        ("Spread/Duration", "Spread-Duration"),
        ("Momentum", "Return momentum"),
    ])
    def test_meaningful_differences_stay_separate(self, a, b):
        assert consensus._normalise_char_name(a) != consensus._normalise_char_name(b)

    def test_rename_no_longer_looks_like_minority_support(self, results_dir,
                                                          tmp_path, capsys):
        specs = [
            _make_spec(characteristics=[_char("Mom. 6m", lookback_months=6)]).model_dump(),
            _make_spec(characteristics=[_char("Mom 6m", lookback_months=6)]).model_dump(),
            _make_spec(characteristics=[_char("MOM 6M", lookback_months=6)]).model_dump(),
        ]
        versions = ["r1", "r2", "r3"]
        _write_family(results_dir, versions, specs)
        consensus.build_consensus(versions, None, tmp_path / "consensus_spec.json")
        prov = json.loads((tmp_path / "consensus_spec_provenance.json")
                          .read_text(encoding="utf-8"))
        assert prov["minority_characteristics"] == []

    def test_alignments_are_reported_for_confirmation(self, results_dir,
                                                      tmp_path, capsys):
        specs = [
            _make_spec(characteristics=[_char("Mom. 6m")]).model_dump(),
            _make_spec(characteristics=[_char("Mom 6m")]).model_dump(),
            _make_spec(characteristics=[_char("Mom 6m")]).model_dump(),
        ]
        versions = ["r1", "r2", "r3"]
        _write_family(results_dir, versions, specs)
        consensus.build_consensus(versions, None, tmp_path / "consensus_spec.json")
        prov = json.loads((tmp_path / "consensus_spec_provenance.json")
                          .read_text(encoding="utf-8"))
        assert len(prov["name_alignments"]) == 1


class TestMinorityCharacteristics:

    def test_minority_entry_is_flagged_not_silently_kept(self, results_dir,
                                                         tmp_path, capsys):
        """
        A characteristic found by fewer than half the runs is retained, because
        dropping it silently would lose a real signal that retrieval reached
        inconsistently, but it is recorded so a human resolves it.
        """
        specs = [
            _make_spec(characteristics=[_char("Spread"), _char("Rare signal")]).model_dump(),
            _make_spec(characteristics=[_char("Spread")]).model_dump(),
            _make_spec(characteristics=[_char("Spread")]).model_dump(),
        ]
        versions = ["r1", "r2", "r3"]
        _write_family(results_dir, versions, specs)
        consensus.build_consensus(versions, None, tmp_path / "consensus_spec.json")
        prov = json.loads((tmp_path / "consensus_spec_provenance.json")
                          .read_text(encoding="utf-8"))
        entries = {e["characteristic"]: e for e in prov["minority_characteristics"]}
        assert "Rare signal" in entries
        assert entries["Rare signal"]["support"] == "1/3"
        assert entries["Rare signal"]["minority_supported"] is True

    def test_minority_is_announced_on_the_console(self, results_dir, tmp_path,
                                                  capsys):
        specs = [
            _make_spec(characteristics=[_char("Spread"), _char("Rare signal")]).model_dump(),
            _make_spec(characteristics=[_char("Spread")]).model_dump(),
            _make_spec(characteristics=[_char("Spread")]).model_dump(),
        ]
        versions = ["r1", "r2", "r3"]
        _write_family(results_dir, versions, specs)
        consensus.build_consensus(versions, None, tmp_path / "consensus_spec.json")
        assert "[MINORITY]" in capsys.readouterr().out

    def test_present_and_absent_runs_are_named(self, results_dir, tmp_path, capsys):
        specs = [
            _make_spec(characteristics=[_char("Spread"), _char("Rare signal")]).model_dump(),
            _make_spec(characteristics=[_char("Spread")]).model_dump(),
            _make_spec(characteristics=[_char("Spread")]).model_dump(),
        ]
        versions = ["r1", "r2", "r3"]
        _write_family(results_dir, versions, specs)
        consensus.build_consensus(versions, None, tmp_path / "consensus_spec.json")
        prov = json.loads((tmp_path / "consensus_spec_provenance.json")
                          .read_text(encoding="utf-8"))
        e = [x for x in prov["minority_characteristics"]
             if x["characteristic"] == "Rare signal"][0]
        assert e["present_in"] == ["r1"]
        assert e["absent_from"] == ["r2", "r3"]


class TestVoteAnnotations:

    def test_contested_vote_records_consumption(self, results_dir, tmp_path, capsys):
        specs = [_make_spec(n_factors_K=k).model_dump() for k in (5, 5, 7)]
        versions = ["r1", "r2", "r3"]
        _write_family(results_dir, versions, specs)
        consensus.build_consensus(versions, None, tmp_path / "consensus_spec.json")
        prov = json.loads((tmp_path / "consensus_spec_provenance.json")
                          .read_text(encoding="utf-8"))
        v = [x for x in prov["votes"] if "n_factors_K" in x.get("field", "")][0]
        assert v["consumed_by_stage2"] is True
        assert v["margin"] == "2/3"

    def test_unconsumed_field_marked_as_such(self):
        assert consensus._is_consumed("evaluation_specification.oos_start_date") is False
        assert consensus._is_consumed("portfolio_construction_specification.weighting") is True

    def test_characteristic_leaf_consumption(self):
        assert consensus._is_consumed("characteristic[Mom 6m].derived_from") is True
        assert consensus._is_consumed("characteristic[Mom 6m].encoding_notes") is False


class TestEnforcedFallback:
    """
    Consensus must vote over ENFORCED specs, or hallucinations vote.  The raw
    fallback is a convenience for incomplete run sets and must be impossible to
    miss when it fires.
    """

    def test_fallback_warns_when_enforced_spec_is_absent(self, results_dir,
                                                          tmp_path, capsys):
        spec = _make_spec().model_dump()
        for v in ("r1", "r2", "r3"):
            (results_dir / f"strategy_spec_{v}.json").write_text(
                json.dumps(spec, default=str), encoding="utf-8")
        consensus.build_consensus(["r1", "r2", "r3"], None,
                                  tmp_path / "consensus_spec.json")
        out = capsys.readouterr().out
        assert out.count("no enforced spec") == 3, (
            "the raw fallback must warn once per affected run"
        )

    def test_no_warning_when_enforced_specs_exist(self, results_dir, tmp_path,
                                                   capsys):
        spec = _make_spec().model_dump()
        _write_family(results_dir, ["r1", "r2", "r3"], [spec, spec, spec])
        consensus.build_consensus(["r1", "r2", "r3"], None,
                                  tmp_path / "consensus_spec.json")
        assert "no enforced spec" not in capsys.readouterr().out


class TestUnanimousUncited:

    def _assessment(self, path, quality):
        return {path: {"evidence_status": "FOUND", "source_quality": quality,
                       "confidence": "LOW"}}

    def test_unavailable_is_not_recorded_as_none_found(self, results_dir,
                                                        tmp_path, capsys):
        spec = _make_spec().model_dump()
        _write_family(results_dir, ["r1", "r2", "r3"], [spec, spec, spec])
        consensus.build_consensus(["r1", "r2", "r3"], None,
                                  tmp_path / "consensus_spec.json")
        prov = json.loads((tmp_path / "consensus_spec_provenance.json")
                          .read_text(encoding="utf-8"))
        assert prov["unanimous_uncited"] is None, (
            "absent assessments must report unavailable, not an empty result"
        )

    def test_unanimous_uncited_consumed_field_is_flagged(self, results_dir,
                                                          tmp_path, capsys):
        spec = _make_spec().model_dump()
        versions = ["r1", "r2", "r3"]
        _write_family(results_dir, versions, [spec, spec, spec])
        # source_quality 0 == INFERENCE: no cited chunk supported the value.
        for v in versions:
            (results_dir / f"extraction_result_{v}.json").write_text(
                json.dumps({"field_assessment": self._assessment(
                    "portfolio_construction_specification.weighting", 0)}),
                encoding="utf-8")
        consensus.build_consensus(versions, None, tmp_path / "consensus_spec.json")
        prov = json.loads((tmp_path / "consensus_spec_provenance.json")
                          .read_text(encoding="utf-8"))
        flagged = {e["field"] for e in prov["unanimous_uncited"]}
        assert "portfolio_construction_specification.weighting" in flagged

    def test_cited_field_is_not_flagged(self, results_dir, tmp_path, capsys):
        spec = _make_spec().model_dump()
        versions = ["r1", "r2", "r3"]
        _write_family(results_dir, versions, [spec, spec, spec])
        for v in versions:
            (results_dir / f"extraction_result_{v}.json").write_text(
                json.dumps({"field_assessment": self._assessment(
                    "portfolio_construction_specification.weighting", 4)}),  # TABLE
                encoding="utf-8")
        consensus.build_consensus(versions, None, tmp_path / "consensus_spec.json")
        prov = json.loads((tmp_path / "consensus_spec_provenance.json")
                          .read_text(encoding="utf-8"))
        flagged = {e["field"] for e in prov["unanimous_uncited"]}
        assert "portfolio_construction_specification.weighting" not in flagged
