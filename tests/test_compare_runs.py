"""
Unit tests for compare_runs.py.

compare_runs is an instrument, not a pipeline stage: its output goes into the
evaluation chapter rather than into Stage 2.  A defect here therefore does not
crash anything, it puts a wrong number in a results table, which is why these
tests assert on the arithmetic and on the treatment of absence rather than on
whether a function runs.

Run with: pytest tests/test_compare_runs.py -v
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from llm_pipeline.stage1_extraction import compare_runs as cr
from llm_pipeline.stage1_extraction.schema import CharacteristicDef

from test_consistency import _make_spec


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _spec_dict(*, chars=None, **kw) -> dict:
    return _make_spec(characteristics=chars, **kw).model_dump()


def _char(name: str, **kw) -> CharacteristicDef:
    base = dict(representation="continuous", scale="rank / (N+1) - 0.5",
                lag_months=1)
    base.update(kw)
    return CharacteristicDef(name=name, **base)


@pytest.fixture
def results_dir(tmp_path, monkeypatch) -> Path:
    """Redirect compare_runs at a temporary results directory."""
    monkeypatch.setattr(cr, "RESULTS_DIR", tmp_path)
    return tmp_path


def _write_run(results: Path, version: str, spec: dict, *,
               enforced_spec: dict | None = None,
               assessment: dict | None = None,
               config: dict | None = None,
               metadata: dict | None = None) -> None:
    (results / f"strategy_spec_{version}.json").write_text(
        json.dumps(spec, default=str), encoding="utf-8")
    if enforced_spec is not None:
        (results / f"strategy_spec_{version}_enforced.json").write_text(
            json.dumps(enforced_spec, default=str), encoding="utf-8")
    if assessment is not None:
        (results / f"extraction_result_{version}.json").write_text(
            json.dumps({"field_assessment": assessment}, default=str),
            encoding="utf-8")
    if config is not None:
        (results / f"config_{version}.json").write_text(
            json.dumps(config, default=str), encoding="utf-8")
    if metadata is not None:
        (results / f"run_metadata_{version}.json").write_text(
            json.dumps(metadata, default=str), encoding="utf-8")


def _config(pdf="kpp_combined.pdf", parse="abc123", model="claude-sonnet-4-6") -> dict:
    return {
        "pdf": pdf, "model": model,
        "retrieval_mode": "hybrid", "retrieval_top_k": 8,
        "environment": {
            "chunks_cache_sha256": parse,
            "chunks_cache_version": "v2",
            "git_commit": "deadbeef",
        },
    }


# ---------------------------------------------------------------------------
# 1. Generic characteristic flatten
# ---------------------------------------------------------------------------

class TestCharacteristicFlatten:

    def test_every_characteristic_field_is_compared_or_excluded(self):
        """
        Guard against the whitelist defect recurring.

        A schema addition must either appear in the flattened output or be
        listed in _CHAR_EXCLUDED with a reason.  It must not fall through
        silently, as scale, derived_from, transformation and formula did when
        v36 added them: three of those four are in the contract's consumed set,
        so fields Stage 2 reads were absent from the stability measurement.
        """
        spec = _spec_dict(chars=[_char("A", lookback_months=6)])
        flat = cr._flatten_spec(spec)
        compared = {k.split("].", 1)[1] for k in flat if k.startswith("characteristic[")}
        for field in CharacteristicDef.model_fields:
            assert field in compared or field in cr._CHAR_EXCLUDED, (
                f"{field!r} is neither compared nor deliberately excluded"
            )

    def test_v36_additions_are_compared(self):
        spec = _spec_dict(chars=[_char("A", derived_from=["B", "C"],
                                       transformation="log", formula="B/C")])
        flat = cr._flatten_spec(spec)
        for leaf in ("derived_from", "transformation", "formula", "scale"):
            assert any(k.endswith(f"].{leaf}") for k in flat), leaf

    def test_excluded_fields_absent(self):
        spec = _spec_dict(chars=[_char("A", encoding_notes="prose")])
        flat = cr._flatten_spec(spec)
        for leaf in cr._CHAR_EXCLUDED - {"name"}:
            assert not any(k.endswith(f"].{leaf}") for k in flat), leaf

    def test_sections_iterate_generically(self):
        spec = _spec_dict()
        flat = cr._flatten_spec(spec)
        assert "estimation_specification.n_factors_K" in flat
        assert "portfolio_construction_specification.weighting" in flat


# ---------------------------------------------------------------------------
# 2. Denominator: agreement_rate versus agreement_rate_inclusive
# ---------------------------------------------------------------------------

class TestAgreementDenominator:

    def _family(self, results, *, rename_in_last=False):
        base = [_char("Spread"), _char("Mom 6m", lookback_months=6, lag_months=2)]
        for v in ("r1", "r2", "r3"):
            chars = list(base)
            if rename_in_last and v == "r3":
                chars[1] = _char("Momentum six month", lookback_months=6, lag_months=2)
            _write_run(results, v, _spec_dict(chars=chars), config=_config())
        return ["r1", "r2", "r3"]

    def test_clean_family_rates_agree(self, results_dir, capsys):
        versions = self._family(results_dir)
        r = cr.stability(versions)
        assert r["n_missing_somewhere"] == 0
        assert r["agreement_rate"] == r["agreement_rate_inclusive"] == 1.0
        assert r["structural_gap_pp"] == 0.0

    def test_missing_fields_enter_inclusive_denominator(self, results_dir, capsys):
        """
        A field present in some runs and absent from others is the strongest
        evidence of instability available.  Excluding it from the denominator
        means the metric discards its own worst cases, so the worse a family
        behaves structurally the higher its reported rate.
        """
        versions = self._family(results_dir, rename_in_last=True)
        r = cr.stability(versions)
        assert r["n_missing_somewhere"] > 0
        assert r["agreement_rate"] > r["agreement_rate_inclusive"]
        assert r["structural_gap_pp"] > 0

    def test_inclusive_denominator_counts_every_field_seen(self, results_dir, capsys):
        versions = self._family(results_dir, rename_in_last=True)
        r = cr.stability(versions)
        assert r["n_fields_total"] == (
            r["n_stable"] + r["n_unstable"] + r["n_missing_somewhere"]
        )
        assert r["n_fields_scored"] == r["n_stable"] + r["n_unstable"]

    def test_both_rates_present_in_output(self, results_dir, capsys):
        versions = self._family(results_dir)
        r = cr.stability(versions)
        assert "agreement_rate" in r and "agreement_rate_inclusive" in r


# ---------------------------------------------------------------------------
# 3. Family identity
# ---------------------------------------------------------------------------

class TestFamilyIdentity:

    def test_matching_family_verified(self, results_dir):
        for v in ("r1", "r2"):
            _write_run(results_dir, v, _spec_dict(), config=_config())
        ident = cr.family_identity(["r1", "r2"])
        assert ident["family_verified"] is True
        assert ident["n_distinct_parses"] == 1

    def test_different_pdf_flagged(self, results_dir):
        _write_run(results_dir, "r1", _spec_dict(), config=_config(pdf="kpp_combined.pdf"))
        _write_run(results_dir, "r2", _spec_dict(),
                   config=_config(pdf="kelly_palhares_pruitt_2023.pdf"))
        ident = cr.family_identity(["r1", "r2"])
        assert ident["family_verified"] is False
        assert "pdf" in ident["divergent_settings"]

    def test_different_chunk_parse_flagged(self, results_dir):
        # The observed failure: the main paper alone (207 chunks) used in place
        # of the paper plus appendix (275).  Distinguishable only by hash.
        _write_run(results_dir, "r1", _spec_dict(), config=_config(parse="hash_275"))
        _write_run(results_dir, "r2", _spec_dict(), config=_config(parse="hash_207"))
        ident = cr.family_identity(["r1", "r2"])
        assert ident["family_verified"] is False
        assert ident["n_distinct_parses"] == 2

    def test_different_model_flagged(self, results_dir):
        _write_run(results_dir, "r1", _spec_dict(), config=_config(model="a"))
        _write_run(results_dir, "r2", _spec_dict(), config=_config(model="b"))
        assert "model" in cr.family_identity(["r1", "r2"])["divergent_settings"]

    def test_missing_config_is_unverifiable_not_verified(self, results_dir):
        # Absence must not read as a pass.
        _write_run(results_dir, "r1", _spec_dict(), config=_config())
        _write_run(results_dir, "r2", _spec_dict())  # no config
        ident = cr.family_identity(["r1", "r2"])
        assert ident["parse_verifiable"] is False

    def test_even_family_size_flagged(self, results_dir):
        for v in ("r1", "r2"):
            _write_run(results_dir, v, _spec_dict(), config=_config())
        assert cr.family_identity(["r1", "r2"])["family_size_odd"] is False
        assert cr.family_identity(["r1", "r2", "r3"])["family_size_odd"] is True


# ---------------------------------------------------------------------------
# 4. Document metadata excluded from scoring
# ---------------------------------------------------------------------------

class TestMetadataExclusion:

    def test_title_punctuation_does_not_affect_agreement(self, results_dir, capsys):
        a = _spec_dict(); a["source_paper"] = "Kelly, Palhares & Pruitt (2023)"
        b = _spec_dict(); b["source_paper"] = "Kelly, Palhares and Pruitt, 2023"
        c = _spec_dict(); c["source_paper"] = "KPP 2023"
        for v, s in (("r1", a), ("r2", b), ("r3", c)):
            _write_run(results_dir, v, s, config=_config())
        r = cr.stability(["r1", "r2", "r3"])
        assert r["agreement_rate"] == 1.0
        assert "source_paper" in r["excluded_fields"]


# ---------------------------------------------------------------------------
# 5. Per-section aggregation
# ---------------------------------------------------------------------------

class TestSectionTable:

    def test_section_of_paths(self):
        assert cr._section_of("estimation_specification.n_factors_K") == \
            "estimation_specification"
        assert cr._section_of("characteristic[Mom 6m].lag_months") == "characteristics"

    def test_counts_sum_to_field_total(self, results_dir, capsys):
        for v in ("r1", "r2", "r3"):
            _write_run(results_dir, v, _spec_dict(), config=_config())
        r = cr.stability(["r1", "r2", "r3"])
        total = sum(sum(row.values()) for row in r["by_section"].values())
        assert total == r["n_fields_total"]

    def test_diff_also_has_section_table(self, results_dir, capsys):
        _write_run(results_dir, "r1", _spec_dict(), config=_config())
        _write_run(results_dir, "r2", _spec_dict(n_factors_K=6), config=_config())
        r = cr.compare("r1", "r2")
        assert "by_section" in r
        assert r["by_section"]["estimation_specification"]["unstable"] == 1


# ---------------------------------------------------------------------------
# 6. consumed_by_stage2
# ---------------------------------------------------------------------------

class TestConsumedFlag:

    def test_section_field_consumed(self):
        assert cr._is_consumed("portfolio_construction_specification.weighting")

    def test_auxiliary_field_not_consumed(self):
        assert not cr._is_consumed("evaluation_specification.oos_start_date")

    def test_characteristic_leaf_consumed(self):
        assert cr._is_consumed("characteristic[Mom 6m].lag_months")
        assert cr._is_consumed("characteristic[Mom 6m].derived_from")

    def test_characteristic_prose_not_consumed(self):
        assert not cr._is_consumed("characteristic[Mom 6m].encoding_notes")

    def test_changed_entries_carry_flag(self, results_dir, capsys):
        _write_run(results_dir, "r1", _spec_dict(), config=_config())
        _write_run(results_dir, "r2", _spec_dict(n_factors_K=6), config=_config())
        r = cr.compare("r1", "r2")
        assert all("consumed_by_stage2" in c for c in r["changed"])
        assert r["n_changed_consumed"] == 1

    def test_no_graded_impact_label(self, results_dir, capsys):
        # Criticality is binary and defined by consumption.  A three-level
        # taxonomy would have an undefined middle tier assigned by judgement.
        _write_run(results_dir, "r1", _spec_dict(), config=_config())
        _write_run(results_dir, "r2", _spec_dict(n_factors_K=6), config=_config())
        r = cr.compare("r1", "r2")
        blob = json.dumps(r)
        assert "MEDIUM_IMPACT" not in blob and "impact_level" not in blob


# ---------------------------------------------------------------------------
# 7. Characteristic name alignment
# ---------------------------------------------------------------------------

class TestNameNormalisation:

    @pytest.mark.parametrize("a,b", [
        ("Mom. 6m", "Mom 6m"),
        ("Mom 6m log(Spread)", "Mom 6m log Spread"),
        ("SPREAD", "spread"),
        ("Mom  6m", "Mom 6m"),
    ])
    def test_cosmetic_differences_align(self, a, b):
        assert cr._normalise_char_name(a) == cr._normalise_char_name(b)

    @pytest.mark.parametrize("a,b", [
        ("Spread/Duration", "Spread-Duration"),   # ratio vs difference
        ("Spread*Duration", "Spread/Duration"),   # product vs ratio
        ("Momentum", "Return momentum"),          # genuinely different names
    ])
    def test_meaningful_differences_do_not_align(self, a, b):
        # A false match is worse than a false non-match: a non-match surfaces
        # as an unmatched name a reader can inspect, a match disappears into
        # the agreement count.
        assert cr._normalise_char_name(a) != cr._normalise_char_name(b)

    def test_rename_no_longer_creates_missing_fields(self, results_dir, capsys):
        for v, name in (("r1", "Mom. 6m"), ("r2", "Mom 6m"), ("r3", "MOM 6M")):
            _write_run(results_dir, v,
                       _spec_dict(chars=[_char(name, lookback_months=6, lag_months=2)]),
                       config=_config())
        r = cr.stability(["r1", "r2", "r3"])
        assert r["n_missing_somewhere"] == 0
        assert r["agreement_rate_inclusive"] == 1.0

    def test_alignments_are_reported_not_silent(self, results_dir, capsys):
        for v, name in (("r1", "Mom. 6m"), ("r2", "Mom 6m"), ("r3", "Mom 6m")):
            _write_run(results_dir, v,
                       _spec_dict(chars=[_char(name, lookback_months=6, lag_months=2)]),
                       config=_config())
        r = cr.stability(["r1", "r2", "r3"])
        assert len(r["characteristic_names_aligned"]) == 1

    def test_unmatched_names_reported(self, results_dir, capsys):
        for v, name in (("r1", "Momentum"), ("r2", "Momentum"),
                        ("r3", "Return momentum")):
            _write_run(results_dir, v,
                       _spec_dict(chars=[_char(name, lookback_months=6, lag_months=2)]),
                       config=_config())
        r = cr.stability(["r1", "r2", "r3"])
        assert len(r["characteristic_names_unmatched"]) == 2


# ---------------------------------------------------------------------------
# 8. Enforced specifications
# ---------------------------------------------------------------------------

class TestEnforcedMode:

    def test_enforced_spec_is_loadable(self, results_dir, capsys):
        raw = _spec_dict(n_factors_K=5)
        enf = _spec_dict(n_factors_K=None)
        for v in ("r1", "r2", "r3"):
            _write_run(results_dir, v, raw, enforced_spec=enf, config=_config())
        r = cr.stability(["r1", "r2", "r3"], enforced=True)
        assert r["enforced"] is True

    def test_enforcement_can_raise_agreement(self, results_dir, capsys):
        """
        Nulling a field in two runs makes those runs AGREE, so enforcement
        mechanically raises the rate.  That is why quoting only the enforced
        figure means quoting one the correction layer produced, and why both
        must be reported.
        """
        enf = _spec_dict(n_factors_K=None)
        for v, k in (("r1", 5), ("r2", 6), ("r3", 7)):
            _write_run(results_dir, v, _spec_dict(n_factors_K=k),
                       enforced_spec=enf, config=_config())
        raw = cr.stability(["r1", "r2", "r3"])
        enforced = cr.stability(["r1", "r2", "r3"], enforced=True)
        assert enforced["agreement_rate"] > raw["agreement_rate"]

    def test_missing_enforced_file_exits(self, results_dir, capsys):
        _write_run(results_dir, "r1", _spec_dict(), config=_config())
        _write_run(results_dir, "r2", _spec_dict(), config=_config())
        with pytest.raises(SystemExit):
            cr.compare("r1", "r2", enforced=True)


# ---------------------------------------------------------------------------
# 9. Confidence drift
# ---------------------------------------------------------------------------

class TestConfidenceDrift:

    def _assessment(self, confidence, status="FOUND"):
        return {"estimation_specification.n_factors_K":
                {"confidence": confidence, "evidence_status": status}}

    def test_value_stable_confidence_changed_is_surfaced(self, results_dir, capsys):
        spec = _spec_dict()
        _write_run(results_dir, "r1", spec, assessment=self._assessment("HIGH"),
                   config=_config())
        _write_run(results_dir, "r2", spec, assessment=self._assessment("LOW"),
                   config=_config())
        r = cr.compare("r1", "r2")
        assert r["n_confidence_drift"] == 1
        assert r["confidence_drift"][0]["direction"] == "degraded"

    def test_direction_improved(self, results_dir, capsys):
        spec = _spec_dict()
        _write_run(results_dir, "r1", spec, assessment=self._assessment("LOW"),
                   config=_config())
        _write_run(results_dir, "r2", spec, assessment=self._assessment("HIGH"),
                   config=_config())
        r = cr.compare("r1", "r2")
        assert r["confidence_drift"][0]["direction"] == "improved"

    def test_status_drift_also_detected(self, results_dir, capsys):
        spec = _spec_dict()
        _write_run(results_dir, "r1", spec,
                   assessment=self._assessment("HIGH", "FOUND"), config=_config())
        _write_run(results_dir, "r2", spec,
                   assessment=self._assessment("HIGH", "NOT_STATED"), config=_config())
        r = cr.compare("r1", "r2")
        assert r["n_confidence_drift"] == 1

    def test_no_drift_when_unchanged(self, results_dir, capsys):
        spec = _spec_dict()
        for v in ("r1", "r2"):
            _write_run(results_dir, v, spec, assessment=self._assessment("HIGH"),
                       config=_config())
        assert cr.compare("r1", "r2")["n_confidence_drift"] == 0

    def test_absent_assessment_reported_as_unavailable(self, results_dir, capsys):
        # Unavailable is not unchanged.
        spec = _spec_dict()
        _write_run(results_dir, "r1", spec, config=_config())
        _write_run(results_dir, "r2", spec, config=_config())
        r = cr.compare("r1", "r2")
        assert r["assessments_available"] is False
        assert "unavailable" in capsys.readouterr().out.lower()


# ---------------------------------------------------------------------------
# 10. Partial run metadata
# ---------------------------------------------------------------------------

class TestPartialMetadata:

    def test_one_missing_file_does_not_suppress_the_block(self, results_dir, capsys):
        spec = _spec_dict()
        _write_run(results_dir, "r1", spec, config=_config(),
                   metadata={"total_tokens": 1000})
        _write_run(results_dir, "r2", spec, config=_config())  # no metadata
        cr.compare("r1", "r2")
        out = capsys.readouterr().out
        assert "RUN METADATA" in out
        assert "unavailable for: r2" in out

    def test_no_metadata_at_all_says_so(self, results_dir, capsys):
        spec = _spec_dict()
        for v in ("r1", "r2"):
            _write_run(results_dir, v, spec, config=_config())
        cr.compare("r1", "r2")
        assert "none available for any run" in capsys.readouterr().out
