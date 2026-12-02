"""Stage two, levels L2 to L5: the contracts chain (each level's output files are the next level's inputs), the L5
dependency order, the substitution of generated upstream columns, grading of identical and perturbed outputs, feedback without
bond identifiers, the best-attempt score, make_level_inputs on a synthetic world, the oracle's dumps, and every L1 target against what the oracle ranks, when the data are on disk."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from llm_pipeline.stage2_codegen import levels as lv  # noqa: E402
from llm_pipeline.stage2_codegen.contract import L1, contract_for  # noqa: E402


def test_contracts_chain():
    assert len(lv.CHAR_COLS) == 29 == len(set(lv.CHAR_COLS))
    for o in ("oracle_1", "oracle_2"):
        assert lv.CONTRACT["L3"]["inputs"][o] == lv.OUTPUT_FILES["L2"]
        # L4 also reads the prepared panel that L2 writes
        assert set(lv.CONTRACT["L4"]["inputs"][o]) <= set(lv.OUTPUT_FILES["L3"]) | set(lv.OUTPUT_FILES["L2"])
        assert "tangency_net_19bp_scaled_weights" in lv.L4_SERIES
        for f in lv.CHAIN_SUBST[o]:
            assert any(f in con[3] for con in contract_for(o).values()), f


@pytest.mark.parametrize("oracle", ["oracle_1", "oracle_2"])
def test_chain_order_runs_sources_first(oracle):
    order = lv.chain_order(oracle, sorted(contract_for(oracle)))
    assert sorted(order) == sorted(contract_for(oracle))
    pos = {r: i for i, r in enumerate(order)}
    for row, con in contract_for(oracle).items():
        for f in con[3]:
            for src in lv.CHAIN_SUBST[oracle].get(f, {}).values():
                s = int(str(src).split(":")[-1])
                if s != row:
                    assert pos[s] < pos[row], (row, f, s)


def _panel(n_bonds=40, months=30, seed=0):
    rng = np.random.default_rng(seed)
    d = pd.date_range("2010-01-31", periods=months, freq="ME")
    c = [f"{i:06d}AB{i % 10}" for i in range(n_bonds)]
    k = pd.MultiIndex.from_product([c, d], names=["cusip", "date"]).to_frame(index=False)
    return k, rng


def test_grading_identity_and_perturbed_and_feedback(tmp_path):
    from llm_pipeline.stage2_codegen.run_levels import compare_level, feedback
    k, rng = _panel()
    prep = k.copy()
    for c in lv.L2_GRADED:
        prep[c] = rng.normal(size=len(k))
    tg, out = tmp_path / "tg", tmp_path / "out"
    tg.mkdir(), out.mkdir()
    prep.to_parquet(tg / "prepared_panel.parquet")
    prep.to_parquet(out / "prepared_panel.parquet")
    g = compare_level("L2", out, tg)
    assert g["outcome"] == "equivalent" and g["share_within_tolerance"] == 1.0
    bad = prep.copy()
    bad.loc[: len(bad) // 2, "bp"] += 1.0
    bad.to_parquet(out / "prepared_panel.parquet")
    g = compare_level("L2", out, tg)
    fb = feedback(g)
    assert g["outcome"] == "ran_but_wrong" and "bp" in fb
    assert not any(c in fb for c in prep["cusip"].unique())
    mon = pd.DataFrame({"month": pd.date_range("2010-01-31", periods=24, freq="ME")})
    for c in lv.L4_SERIES:
        mon[c] = rng.normal(0.01, 0.02, len(mon))
    mon.to_csv(tg / "monthly.csv", index=False)
    mon.to_csv(out / "monthly.csv", index=False)
    sm = pd.DataFrame([{"portfolio": p, "gamma": g / 10, "gross_sharpe": 1.0, "net_sharpe": 0.5, "turnover": 0.6}
                       for p in ("spread", "tangency") for g in range(10)])      # KPP Table VIII
    sm.to_csv(tg / "smoothing.csv", index=False)
    sm.to_csv(out / "smoothing.csv", index=False)
    # This historical fixture tests monthly/smoothing grading. Full weights-v1
    # integration is covered by test_portfolio_weights_2026_11_04.py.
    assert compare_level("L4", out, tg, legacy_l4=True)["outcome"] == "equivalent"
    sm.assign(net_sharpe=0.6).to_csv(out / "smoothing.csv", index=False)
    assert compare_level("L4", out, tg, legacy_l4=True)["outcome"] == "ran_but_wrong"
    sm.to_csv(out / "smoothing.csv", index=False)
    mon.assign(ls_gross=mon["ls_gross"] + 0.001).to_csv(out / "monthly.csv", index=False)
    assert compare_level("L4", out, tg, legacy_l4=True)["outcome"] == "ran_but_wrong"
    (out / "monthly.csv").unlink()
    assert compare_level("L4", out, tg, legacy_l4=True)["outcome"] == "crashed"


def test_substituted_file_and_ncdf(tmp_path, monkeypatch):
    from scipy.stats import norm
    from llm_pipeline.stage2_codegen import grader_l1, run_levels
    k, rng = _panel(10, 6)
    orig = k.assign(d2d=rng.normal(size=len(k)), pd_naive=0.0)
    (tmp_path / "in").mkdir()
    orig.to_parquet(tmp_path / "in" / "oracle_d2d.parquet")
    gen = k.iloc[:-3].assign(value=rng.normal(size=len(k) - 3))
    gen.to_parquet(tmp_path / "gen.parquet")
    monkeypatch.setattr(grader_l1, "IN", tmp_path / "in")
    p = run_levels.substituted_file("oracle_1", "oracle_d2d.parquet", {23: tmp_path / "gen.parquet"}, tmp_path / "s" / "x.parquet")
    s = pd.read_parquet(p)
    assert len(s) == len(orig) and s["d2d"].isna().sum() == 3
    ok = s["d2d"].notna()
    assert np.allclose(s.loc[ok, "pd_naive"], norm.cdf(-s.loc[ok, "d2d"]))
    assert np.allclose(s.loc[ok, "d2d"].to_numpy(), gen["value"].to_numpy())


def test_run_score_best_attempt(tmp_path):
    from llm_pipeline.stage2_codegen.run_l1 import run_score
    grades = [{"outcome": "ran_but_wrong", "share_within_tolerance": 0.994, "passes_at_99": True},
              {"outcome": "crashed"},
              {"outcome": "ran_but_wrong", "share_within_tolerance": 0.97}]
    for i, g in enumerate(grades):
        (tmp_path / f"attempt{i}").mkdir()
        (tmp_path / f"attempt{i}" / "grade.json").write_text(json.dumps(g))
    s = run_score(tmp_path)
    assert s["best_attempt"] == 0 and s["passes_at_99"] and not s["passes_at_999"]
    assert s["cumulative_pass"] == {"0": False, "1": False, "2": False}
    (tmp_path / "attempt3").mkdir()
    (tmp_path / "attempt3" / "grade.json").write_text(json.dumps({"outcome": "equivalent", "share_within_tolerance": 0.9995}))
    s = run_score(tmp_path)
    assert s["best_attempt"] == 3 and s["passes_at_999"] and s["first_passing_attempt"] == 3 and s["cumulative_pass"]["3"]


def test_make_level_inputs_on_a_synthetic_world(tmp_path, monkeypatch):
    from llm_pipeline.stage2_codegen import make_level_inputs as mk
    from llm_pipeline.stage2_codegen import portfolio_weights as pw
    # Plumbing fixture intentionally has unrelated random targets, not a fitted
    # financial model. Reconciliation is tested with a coherent world separately.
    built_weights = []
    monkeypatch.setattr(pw, "build_reference", lambda folder, out: built_weights.append((folder, out)))
    k, rng = _panel(30, 40)
    data = tmp_path / "data"
    (data / "stage2_l1" / "inputs").mkdir(parents=True)
    (data / "stage2_l1" / "targets").mkdir(parents=True)
    (data / "FISD_Mergent").mkdir()
    (tmp_path / "results").mkdir()
    base = k.assign(country="USA", ret_vw=rng.normal(0, .02, len(k)), tret=0.001, md_dur=5.0, cs=0.02, ret_type="x")
    base.to_parquet(data / "main_panel_2025.parquet")
    # the formation-month hedge and the ICE lock-out inputs that make_level_inputs reads (Oracle 1)
    k.assign(tret_f=0.0011).to_parquet(data / "tret_formation.parquet")
    pd.DataFrame({"cusip": k["cusip"], "fdate": k["date"], "lockout": k["date"] - pd.Timedelta(days=5), "comp_lo": 8.0,
                  "amt_lo": 500_000.0, "in_default_lo": False}).to_parquet(data / "ice_universe_inputs.parquet")
    for row, (_n, _f, col, _i) in L1.items():
        k.assign(value=rng.normal(size=len(k))).to_parquet(data / "stage2_l1" / "targets" / f"row{row:02d}_{col}.parquet")
    k.assign(oas=0.02, spread_dur=0.1).to_parquet(data / "stage2_l1" / "inputs" / "oracle_oas.parquet")
    pd.DataFrame({"cusip": k["cusip"].unique(), "coupon_type": "F"}).to_parquet(data / "fisd_chars.parquet")
    pd.DataFrame({"complete_cusip": k["cusip"].unique(), "offering_date": "2005-01-01", "maturity": "2030-01-01",
                  "private_placement": "N", "rule_144a": "N"}).to_parquet(data / "FISD_Mergent" / "fisd_mergedissue.parquet")
    stem = tmp_path / "results" / "reference_run_full"
    prep = k[k["date"] >= "2010-02-28"].copy()
    for c in lv.CHAR_COLS + lv.RETURN_COLS:
        prep[c] = rng.normal(size=len(prep))
    prep.assign(t_idx=0, e_idx=0).to_parquet(f"{stem}_prepared_panel.parquet")
    prep[["cusip", "date", *lv.CHAR_COLS]].to_parquet(f"{stem}_prepared_unranked.parquet")
    oos = prep[prep["date"] >= "2012-01-31"][["cusip", "date"]].assign(actual=0.1, predicted=0.2, expected=0.3, r_exc=0.01,
                                                                       scale_den=1.0, month="x")
    oos[["cusip", "date", "actual", "predicted"]].rename(columns={"predicted": "fitted"}).to_parquet(f"{stem}_oos_fit.parquet")
    oos.to_parquet(f"{stem}_oos_predictions.parquet")
    pd.DataFrame({"refit_month": "2012-01", "instrument": lv.CHAR_COLS + ["const"], "factor": 1, "gamma": 0.1}).to_parquet(
        f"{stem}_oos_gammas.parquet")
    months = sorted(oos["date"].unique())
    pd.DataFrame({"": months, "f1": 0.01}).to_csv(f"{stem}_factors_oos.csv", index=False)
    pd.DataFrame({"date": "2012-01", "position": [0, 1], "f1": [0.01, 0.02]}).to_parquet(f"{stem}_oos_train_factors.parquet")
    pd.DataFrame({"month": months, **{c: 0.01 for c in lv.L4_SERIES}, "ls_net_19bp": 0.0}).to_csv(f"{stem}_monthly.csv", index=False)
    # the oracle's whole-sample Gamma and factors, and the smoothing grids in the results json
    pd.DataFrame({"f1": 0.1}, index=lv.CHAR_COLS + ["const"]).to_csv(f"{stem}_gamma_in_sample.csv")
    pd.DataFrame({"f1": 0.01}, index=pd.Index(sorted(prep["date"].unique())).strftime("%Y-%m-%d")).to_csv(f"{stem}_factors_in_sample.csv")
    sw = {f"{g / 10:.1f}": {"gross_sharpe": 1.0, "net_sharpe_scaled_weights": 0.5, "turnover_kpp_scaled_weights": 0.6} for g in range(10)}
    Path(f"{stem}.json").write_text(json.dumps({"gamma_sweep": sw, "tangency_gamma_sweep": sw}))
    monkeypatch.setattr(mk, "ROOT", tmp_path)
    monkeypatch.setattr(mk, "DATA", data)
    monkeypatch.setattr(mk, "L1_IN", data / "stage2_l1" / "inputs")
    monkeypatch.setattr(mk, "L1_TG", {"oracle_1": data / "stage2_l1" / "targets"})
    monkeypatch.setattr(mk, "level_dir", lambda o, lvl: data / "stage2_levels" / o / lvl)

    class Done:
        returncode, stdout = 0, "rows below 99.9 percent: none"
    monkeypatch.setattr(mk.subprocess, "run", lambda *a, **kw: Done())
    mk.build("oracle_1")
    assert len(built_weights) == 1
    schema = json.loads((data / "stage2_levels" / "oracle_1" / "schema.json").read_text())
    assert sorted(schema["L2"]) == sorted(lv.CONTRACT["L2"]["inputs"]["oracle_1"])
    assert list(schema["L2"]["chars.parquet"]["columns"])[2:] == lv.CHAR_COLS
    assert set(schema["L2"]["ice_universe.parquet"]["columns"]) == {"cusip", "date", "lockout_date", "composite_rating",
                                                                    "amount_outstanding", "in_default"}
    assert pd.read_parquet(data / "stage2_levels" / "oracle_1" / "L2" / "inputs" / "base.parquet")["tret"].eq(0.0011).all()
    assert "fitted" in schema["L4"]["oos_predictions.parquet"]["columns"]
    assert "fitted" not in schema["L3"]["prepared_panel.parquet"]["columns"]
    t4 = pd.read_csv(data / "stage2_levels" / "oracle_1" / "L4" / "targets" / "monthly.csv")
    assert list(t4.columns) == ["month", *lv.L4_SERIES]


def test_pipeline_writes_the_level_dumps():
    src = (ROOT / "reference_pipeline" / "pipeline.py").read_text()
    for name in ("_prepared_panel.parquet", "_prepared_unranked.parquet", "_oos_predictions.parquet", "_oos_gammas.parquet",
                 "_oos_train_factors.parquet", "_oos_fit.parquet"):
        assert name in src, name


@pytest.mark.parametrize("oracle,prepared", [
    ("oracle_1", "results/reference_run_full_prepared_panel.parquet")])   # Oracle 2 dropped from the study
def test_every_l1_target_is_what_the_oracle_ranks(oracle, prepared):
    """Every L1 target, lagged, equals by value what the oracle's primary ranks. Needs chain J's
    dumps; skipped where they are not on disk."""
    unranked = ROOT / prepared.replace("_prepared_panel.parquet", "_prepared_unranked.parquet")
    tg = ROOT / "data" / "stage2_l1" / ("targets" if oracle == "oracle_1" else "targets_o2")
    if not (unranked.exists() and tg.exists()):
        pytest.skip("chain J's dumps or the L1 targets are not on disk")
    r = subprocess.run([sys.executable, str(ROOT / "tools" / "check_l1_targets_vs_prepared_2026_10_22.py"), "--oracle", oracle,
                        "--prepared", prepared, "--exact"], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0 and "below 99.9 percent: none" in r.stdout, r.stdout[-2000:]


def test_l3_grades_the_expected_return_per_bond():
    """grade_l3 fails a module whose expected returns differ even when its
    fitted values match."""
    from llm_pipeline.stage2_codegen import grader_levels as gl
    k, rng = _panel(40, 12)
    o = k.assign(actual=rng.normal(size=len(k)), fitted=rng.normal(size=len(k)), expected=rng.normal(size=len(k)))
    assert gl.grade_l3(o.copy(), o)["outcome"] == "equivalent"
    bad = o.assign(expected=o["expected"] + 1.0)
    g = gl.grade_l3(bad, o)
    assert g["outcome"] == "ran_but_wrong" and g["expected_share_matching"] == 0.0


def test_pilotreuse_resume_only_under_the_same_settings(tmp_path):
    """A stored attempt made under other settings, or with none recorded, stops the runner."""
    from types import SimpleNamespace
    from llm_pipeline.stage2_codegen import run_l1
    now = run_l1.settings(SimpleNamespace(max_repairs=3, temperature=None, source="ledger"))
    run_l1.check_resume({"settings": dict(now)}, now, tmp_path)
    nm = run_l1.settings(SimpleNamespace(max_repairs=3, temperature=None, source="name_only"))
    assert nm["served_visible_sha256"] is None and now["served_visible_sha256"]     # name only does not read the specification
    for rec in ({}, {"settings": {**now, "max_tool_rounds": 6}}):
        with pytest.raises(SystemExit, match="PILOTREUSE"):
            run_l1.check_resume(rec, now, tmp_path)
