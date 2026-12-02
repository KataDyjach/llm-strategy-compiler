"""One planted error per grading gap found by an independent review, each of which the graders must reject. Every test first shows the valid control passes, then that the corrupted output fails (or is a controlled failure)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from llm_pipeline.stage2_codegen import grader_l1, grader_levels as gl, run_levels, truncation_check as tc  # noqa: E402
from llm_pipeline.stage2_codegen.levels import L4_SERIES, OUTPUT_FILES  # noqa: E402

MONTHS = pd.to_datetime(["2010-01-31", "2010-02-28", "2010-03-31"])
BONDS = ["A", "B", "C"]
rng = np.random.default_rng(7)


def _oos():
    rows = [(b, d) for d in MONTHS for b in BONDS]
    df = pd.DataFrame(rows, columns=["cusip", "date"])
    df["actual"] = rng.normal(size=len(df)); df["fitted"] = df["actual"] * 0.5; df["expected"] = df["fitted"] * 0.9
    df["r_exc"] = df["actual"] * 0.3; df["scale_den"] = 0.3
    return df


def _gammas(Q=None):
    K, inst = 2, ["x1", "x2", "const"]
    rows = []
    for d in MONTHS:
        G = np.arange(1, 7, dtype=float).reshape(3, 2) / 10 + d.month        # 3 instruments x 2 factors, differs by refit
        if Q is not None:
            G = G @ Q
        for i, name in enumerate(inst):
            for k in range(K):
                rows.append((d.strftime("%Y-%m"), name, k + 1, G[i, k]))
    return pd.DataFrame(rows, columns=["refit_month", "instrument", "factor", "gamma"])


def _factors(Q=None):
    f = pd.DataFrame({"date": MONTHS, "f1": [0.01, 0.02, -0.01], "f2": [0.03, -0.02, 0.005]})
    tr = pd.DataFrame([(d, p, 0.001 * (p + 1) + d.month / 100, -0.002 * p) for d in MONTHS for p in range(3)],
                      columns=["date", "position", "f1", "f2"])
    if Q is not None:                                      # ours Gamma = ref Gamma Q  =>  f_ours = Q^T f_ref
        for df in (f, tr):
            df[["f1", "f2"]] = df[["f1", "f2"]].to_numpy() @ Q
    return f, tr


ROT = np.array([[0.0, 1.0], [-1.0, 0.0]])                   # an orthogonal rotation
Q_BAD = np.array([[1.0, 0.0], [0.0, -1.0]])                 # a sign flip applied to the factors only (not to Gamma): inconsistent


def _grade_l3(ours=None, gammas=None, factors=None, train=None, in_sample=None, in_gam=None):
    ref = _oos(); gref = _gammas(); fref, tref = _factors()
    isg = pd.DataFrame({"instrument": ["x1", "x2", "const"], "factor": [1, 1, 1], "gamma": [0.1, 0.2, 0.3]})
    return gl.grade_l3(ref if ours is None else ours, ref, gref if gammas is None else gammas, gref, prepared=ref[["cusip", "date", "r_exc", "scale_den"]],
                       in_sample=ref[["cusip", "date", "actual", "fitted"]] if in_sample is None else in_sample, in_sample_ref=ref[["cusip", "date", "actual", "fitted"]],   # actual is compared too
                       in_sample_gammas=isg if in_gam is None else in_gam, in_sample_gammas_ref=isg,
                       factors=fref if factors is None else factors, factors_ref=fref, train=tref if train is None else train, train_ref=tref)


def test_l3_control_passes_and_consistent_rotation_passes():
    g = _grade_l3()
    assert g["outcome"] == "equivalent", g["failed"]
    fq, tq = _factors(ROT)
    g = _grade_l3(gammas=_gammas(ROT), factors=fq, train=tq)
    assert g["outcome"] == "equivalent", g["failed"]


def test_l3_duplicate_and_extra_prediction_rows_fail():
    ref = _oos()
    g = _grade_l3(ours=pd.concat([ref, ref]))
    assert g["outcome"] == "ran_but_wrong" and any("duplicated" in s for s in g["structural"]), g["failed"]
    extra = pd.concat([ref, ref.iloc[:1].assign(cusip="ZZZ")])
    g = _grade_l3(ours=extra)
    assert any("1 extra" in s for s in g["structural"]), g["failed"]


def test_l3_copied_fields_are_checked():
    ref = _oos()
    g = _grade_l3(ours=ref.assign(actual=999.0, r_exc=999.0, scale_den=999.0))
    assert {s.split(":")[0] for s in g["failed"] if s.startswith("copied field")} == {"copied field actual", "copied field r_exc", "copied field scale_den"}
    g = _grade_l3(ours=ref.drop(columns=["r_exc"]))
    assert "copied field r_exc missing" in g["failed"]


def test_l3_factor_files_must_match_the_reference_up_to_the_gamma_rotation():
    fbad, tbad = _factors(Q_BAD)
    g = _grade_l3(factors=fbad, train=tbad)
    assert g["outcome"] == "ran_but_wrong" and any(s.startswith("factors: largest relative distance") for s in g["failed"]), g["failed"]
    f999 = _factors()[0].assign(f1=999.0)
    g = _grade_l3(factors=f999)
    assert any(s.startswith("factors:") for s in g["failed"])
    fdup = pd.concat([_factors()[0]] * 2)
    g = _grade_l3(factors=fdup)
    assert any("factors_oos" in s and "duplicated" in s for s in g["structural"]), g["failed"]


def test_l3_auxiliary_tables_reject_duplicates_and_missing_columns():
    ref = _oos()
    g = _grade_l3(in_sample=pd.concat([ref[["cusip", "date", "fitted"]]] * 2))
    assert any("in_sample_fit" in s and "duplicated" in s for s in g["structural"]), g["failed"]
    isg = pd.DataFrame({"instrument": ["x1", "x2", "const", "x1"], "factor": [1, 1, 1, 1], "gamma": [0.1, 0.2, 0.3, 0.1]})
    g = _grade_l3(in_gam=isg)
    assert any("in_sample_gammas" in s and "duplicated" in s for s in g["structural"]), g["failed"]
    g = _grade_l3(gammas=pd.concat([_gammas()] * 2))
    assert any("gammas" in s and "duplicated" in s for s in g["structural"]), g["failed"]


def _monthly():
    m = pd.DataFrame({"month": pd.date_range("2010-01-31", periods=6, freq="ME")})
    for i, c in enumerate(L4_SERIES):
        m[c] = np.linspace(0.01, 0.06, 6) * (i + 1)
    m.loc[5, ["ls_net_19bp_scaled_weights", "ls_turnover_raw_scaled_weights", "tangency_net_19bp_scaled_weights"]] = np.nan
    return m


def _smoothing():
    return pd.DataFrame([(p, g / 10, 1.0 + g / 10, 0.9, 0.5) for p in ("spread", "tangency") for g in range(10)],
                        columns=["portfolio", "gamma", "gross_sharpe", "net_sharpe", "turnover"])


def test_l4_control_passes_and_month_structure_is_checked():
    ref, sm = _monthly(), _smoothing()
    assert gl.grade_l4(ref, ref, sm, sm)["outcome"] == "equivalent"
    g = gl.grade_l4(pd.concat([ref, ref]), ref, sm, sm)
    assert any("duplicated" in s for s in g["structural"])
    extra = pd.concat([ref, ref.iloc[-1:].assign(month=pd.Timestamp("2010-07-31"))])
    g = gl.grade_l4(extra, ref, sm, sm)
    assert any("1 extra" in s for s in g["structural"])


def test_l4_turnover_is_compared_month_by_month_not_only_by_its_mean():
    ref, sm = _monthly(), _smoothing()
    rev = ref.copy(); rev.loc[:4, "ls_turnover_raw_scaled_weights"] = ref.loc[:4, "ls_turnover_raw_scaled_weights"].to_numpy()[::-1]
    g = gl.grade_l4(rev, ref, sm, sm)
    assert g["outcome"] == "ran_but_wrong" and any(s.startswith("series ls_turnover_raw_scaled_weights") for s in g["failed"]), g["failed"]
    assert not any(s.startswith("mean_turnover") for s in g["failed"])      # the mean is unchanged: only the monthly check catches it
    assert "ls_turnover_raw_scaled_weights" in L4_SERIES and gl.L4_SERIES is L4_SERIES   # one list


def test_l4_smoothing_grid_rejects_duplicate_and_extra_rows():
    ref, sm = _monthly(), _smoothing()
    g = gl.grade_l4(ref, ref, pd.concat([sm, sm]), sm)
    assert any("smoothing.csv" in s and "duplicated" in s for s in g["structural"])
    g = gl.grade_l4(ref, ref, pd.concat([sm, sm.iloc[:1].assign(gamma=1.5)]), sm)
    assert any("smoothing.csv" in s and "1 extra" in s for s in g["structural"])


def test_l5_structure_fails_before_the_band():
    ref = _monthly()
    stats = gl.l5_statistics(ref, None)
    band = {"band": {k: {"low": v - 1, "high": v + 1} for k, v in stats.items()}}
    assert gl.grade_l5(ref, ref, None, band)["outcome"] == "equivalent"
    shifted = ref.copy(); shifted["month"] = shifted["month"] + pd.offsets.MonthEnd(1)       # same statistics, wrong months
    g = gl.grade_l5(shifted, ref, None, band)
    assert g["outcome"] == "ran_but_wrong" and g["graded_on"] == "structure", g


def test_compare_level_turns_a_malformed_l3_output_into_a_controlled_failure(tmp_path):
    out, tg = tmp_path / "output", tmp_path / "L3" / "targets"
    out.mkdir(); tg.mkdir(parents=True)
    ref = _oos()
    for f in OUTPUT_FILES["L3"]:
        ref.to_parquet(out / f, index=False)
    _gammas().drop(columns=["factor"]).to_parquet(out / "gammas.parquet", index=False)      # a column a grader must not read first
    g = run_levels.compare_level("L3", out, tg)
    assert g["outcome"] == "crashed" and g["check"] == "output columns" and "factor" in g["message"]
    (out / "gammas.parquet").unlink()                                                         # a missing file: controlled too
    g = run_levels.compare_level("L3", out, tg)
    assert g["outcome"] == "crashed" and g["check"] in ("output", "grading")


def test_l1_unknown_bonds_and_unknown_months_inside_the_window_fail(tmp_path):
    keys = pd.DataFrame({"cusip": ["A", "A", "B"], "date": pd.to_datetime(["2010-01-31", "2010-02-28", "2010-01-31"])})
    saved = (list(grader_l1._PANEL_KEYS), list(grader_l1._PANEL_CUSIPS))
    grader_l1._PANEL_KEYS[:] = [keys]; grader_l1._PANEL_CUSIPS[:] = [{"A", "B"}]
    try:
        tgt = keys.assign(value=[1.0, 2.0, 3.0]); tgt.to_parquet(tmp_path / "t.parquet", index=False)
        tgt.to_parquet(tmp_path / "ok.parquet", index=False)
        assert grader_l1.compare(tmp_path / "ok.parquet", tmp_path / "t.parquet")["outcome"] == "equivalent"
        pd.concat([tgt, pd.DataFrame({"cusip": ["ZZZ"], "date": [keys["date"][0]], "value": [9.0]})]).to_parquet(tmp_path / "bad1.parquet", index=False)
        g = grader_l1.compare(tmp_path / "bad1.parquet", tmp_path / "t.parquet")
        assert g["outcome"] == "ran_but_wrong" and g["check"] == "unknown keys" and "bonds the panel never holds" in g["message"]
        pd.concat([tgt, pd.DataFrame({"cusip": ["B"], "date": [pd.Timestamp("2010-02-28")], "value": [9.0]})]).to_parquet(tmp_path / "bad2.parquet", index=False)
        g = grader_l1.compare(tmp_path / "bad2.parquet", tmp_path / "t.parquet")
        assert g["check"] == "unknown keys" and "inside the window" in g["message"]
        pd.concat([tgt, pd.DataFrame({"cusip": ["B"], "date": [pd.Timestamp("1999-01-31")], "value": [9.0]})]).to_parquet(tmp_path / "hist.parquet", index=False)
        assert grader_l1.compare(tmp_path / "hist.parquet", tmp_path / "t.parquet")["outcome"] == "equivalent"   # outside the window: ignored
    finally:
        grader_l1._PANEL_KEYS[:], grader_l1._PANEL_CUSIPS[:] = saved


def test_truncation_counts_rows_present_on_one_side_only_and_caches_by_source_hash(tmp_path):
    full = pd.DataFrame({"cusip": ["A", "B"], "date": pd.to_datetime(["2010-01-31"] * 2), "value": [1.0, np.nan]})
    full.to_parquet(tmp_path / "full.parquet", index=False)
    full.iloc[:1].to_parquet(tmp_path / "cut.parquet", index=False)                     # the null-valued row deleted
    assert tc.compare_upto(tmp_path / "full.parquet", tmp_path / "cut.parquet", "2010-01-31")["differ_up_to_cut"] == 1
    assert set(tc.L4_SERIES) == set(L4_SERIES) and "tangency_net_19bp_scaled_weights" in tc.NET_SERIES
    assert tc.L4_TIMECOL["gammas.parquet"] == "refit_month"
    src, d = tmp_path / "src", tmp_path / "cut"
    src.mkdir(); d.mkdir()
    (src / "x.parquet").write_bytes(b"one")
    assert tc._cache_fresh(d, ["x.parquet"], src) is False
    (d / "x.parquet").write_bytes(b"cut")
    assert tc._cache_fresh(d, ["x.parquet"], src) is True                                  # same source: reused
    (src / "x.parquet").write_bytes(b"two")
    assert tc._cache_fresh(d, ["x.parquet"], src) is False and not (d / "x.parquet").exists()   # source changed: rebuilt
    assert json.loads((d / "sources.json").read_text())["x.parquet"] == tc._sha(src / "x.parquet")


def test_l3_non_finite_factors_fail_and_a_non_finite_reference_is_a_benchmark_fault():
    # NaN factor files must fail (max(0.0, nan) stays 0.0)
    fnan = _factors()[0].assign(f1=np.nan, f2=np.nan)
    g = _grade_l3(factors=fnan)
    assert g["outcome"] == "ran_but_wrong" and any("non-finite values" in s for s in g["failed"]), g["failed"]
    finf = _factors()[0]; finf.loc[0, "f2"] = np.inf
    g = _grade_l3(factors=finf)
    assert any("non-finite values" in s for s in g["failed"])
    fref_bad = _factors()[0].assign(f1=np.nan)
    ref = _oos(); gref = _gammas(); fref, tref = _factors()
    g = gl.grade_l3(ref, ref, gref, gref, factors=fref, factors_ref=fref_bad, train=tref, train_ref=tref)
    assert g["outcome"] == "benchmark_fault" and any("BENCHMARK FAULT" in s for s in g["failed"]), g   # not the program's failure


def test_reference_faults_are_typed_and_malformed_references_count_as_faults(tmp_path):
    # a missing, unreadable or malformed reference file is a benchmark fault, never the program's failure
    out, tg = tmp_path / "output", tmp_path / "L4" / "targets"
    out.mkdir(); tg.mkdir(parents=True)
    m, sm = _monthly(), _smoothing()
    m.to_csv(out / "monthly.csv", index=False); sm.to_csv(out / "smoothing.csv", index=False)
    g = run_levels.compare_level("L4", out, tg)                                   # no reference at all
    assert g["outcome"] == "benchmark_fault" and g["check"] == "reference", g
    m.drop(columns=["ls_gross"]).to_csv(tg / "monthly.csv", index=False); sm.to_csv(tg / "smoothing.csv", index=False)
    g = run_levels.compare_level("L4", out, tg)                                   # readable but without a required column
    assert g["outcome"] == "benchmark_fault" and "lacks columns" in g["message"], g
    m.to_csv(tg / "monthly.csv", index=False)
    assert run_levels.compare_level("L4", out, tg)["outcome"] == "equivalent"      # the valid control
    assert set(run_levels.GEN_KEYS) & {"grader_code_sha256", "targets_sha256", "level_targets_sha256"} == set() and "gen_code_sha256" in run_levels.GEN_KEYS
