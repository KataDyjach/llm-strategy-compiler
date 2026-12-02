"""tools/substitution_runner_2026_10_25.py, the single-level substitution runner of stage two: it isolates each level's effect
on the final performance metrics.

The key test is the identity check: substituting the ORACLE's own output at a level must reproduce the oracle's own headline
statistics (and its smoothing sweep) within 1e-10. The oracle here is pipeline.main on the synthetic panel of
tests/test_audit_2026_10_06_lookahead_canary.py, run as tests/test_matlab_align_2026_10_24.py runs it (monkeypatched module
settings, annual refit), with --dump-oos and --dump-prepared, so its saved outputs are the level answers. Also checked: a
perturbed column moves the statistics and the difference is substituted minus oracle; the runner writes only a new folder under
results/stage2/substitution/ and leaves every oracle file unchanged; the in-process patch is undone; inputs that the oracle's
code cannot take are refused; the L1 run selection. About 2 minutes (eight runs of main on the synthetic panel).
"""
import hashlib
import json
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "tools"))

pytest.importorskip("ipca")
pytestmark = pytest.mark.slow
import reference_pipeline.pipeline as P                       # noqa: E402
from reference_pipeline import kpp_metrics                    # noqa: E402
from reference_pipeline import utils as U                     # noqa: E402
import substitution_runner_2026_10_25 as R                    # noqa: E402
import test_audit_2026_10_06_lookahead_canary as C            # noqa: E402

KW = dict(fast=True, window="full", universe="all")


def _settings(root, path):
    return dict(DATA_PATH=path, PROJECT_ROOT=root, CHARS=list(C.CHARS), CHAR_LAGS={c: 1 for c in C.CHARS}, CHAR_FILES={},
                BASE_PANEL_CHARS=list(C.CHARS) + ["spread_dur", "oas"], K=2, N_INIT=36, RUN_BOOTSTRAP=False)


@pytest.fixture(scope="module")
def synth(tmp_path_factory):
    root = tmp_path_factory.mktemp("synth")
    df, _ = C.raw_panel(seed=7)
    r = C.ipca_returns(df, z_lag=1, seed=3)
    path = C.write_panel(df, r, root)
    st = _settings(root, path)
    with pytest.MonkeyPatch.context() as mp:
        for k, v in st.items():
            mp.setattr(P, k, v)
        P.main(dump_oos=True, dump_prepared=True, **KW)
    js = [j for j in sorted((root / "results").glob("reference_run_fast*.json"))]
    assert len(js) == 1, js
    stem = js[0].with_suffix("")
    ans = root / "l1_answers"
    ans.mkdir()
    for c in C.CHARS:
        df[["cusip", "date", c]].rename(columns={c: "value"}).to_parquet(ans / f"{c}.parquet", index=False)
    oracle = R.Oracle("synthetic", stem, dict(KW), {c: ans / f"{c}.parquet" for c in C.CHARS}, None, None)
    return types.SimpleNamespace(root=root, settings=st, oracle=oracle, raw=df, js=json.loads(js[0].read_text()))


@pytest.fixture
def env(synth, monkeypatch):
    for k, v in synth.settings.items():
        monkeypatch.setattr(P, k, v)
    return synth


def _hashes(root):
    return {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in (root / "results").glob("*") if p.is_file()}


def _assert_identity(s, exact=True):
    ic = s["identity_check"]
    assert ic["passes"], ic["failures"]
    assert ic["statistics_compared"] >= 9 + (60 if "smoothing_sweep" in s else 0)
    if exact:
        assert ic["max_abs_difference"] == 0.0


# ------------------------------------------------------------------------------------------------- the patch itself
def test_hook_anchors_occur_once_and_patch_is_undone(tmp_path):
    src = R.patched_main_source()
    for name, _how, anchor, code in R.HOOKS:
        assert R.main_source()[0].count(anchor) == 1, name
        assert code in src, name
    compile(src, "x", "exec")
    orig = (P.main, P.monthly_series)
    rt = R.Runtime(tmp_path)
    with R.patched_pipeline(rt) as m:
        assert P.main is m and m is not orig[0] and P._SUBST_RT is rt and P.monthly_series is not orig[1]
    assert (P.main, P.monthly_series) == orig and not hasattr(P, "_SUBST_RT")


def test_results_path_hook_refuses_outside_or_existing(env, tmp_path):
    base = env.root / R.OUT_REL
    d = base / "x_dir"
    d.mkdir(parents=True)
    rt = R.Runtime(d)
    p = rt.on_results_path(env.oracle.json_path)
    assert p.parent == d.resolve() and p.name == "pipeline_run.json"
    p.write_text("{}")
    with pytest.raises(SystemExit):
        R.Runtime(d).on_results_path(env.root / "results" / "a.json")          # exists
    with pytest.raises(SystemExit):
        R.Runtime(tmp_path).on_results_path(env.root / "results" / "a.json")   # outside results/stage2/substitution
    with pytest.raises(SystemExit):
        R.new_out_dir(env.oracle, "L1", "x", d)                                # an existing folder


# ------------------------------------------------------------------------------------------------- identity checks
def test_l1_identity_one_column_and_files_untouched(env):
    before = _hashes(env.root)
    s = R.run_l1(env.oracle, {"c2": env.oracle.l1_answers["c2"]}, "own_c2", own=True)
    _assert_identity(s)
    rep = s["substitution"]["l1_columns"]["c2"]
    assert rep["both_present_and_differ"] == 0 and rep["oracle_present_generated_missing"] == 0
    assert s["identity_check"]["other_results_fields_differing"] == []
    assert _hashes(env.root) == before                                  # no file of results/ changed or appeared
    out = Path(s["output_folder"])
    assert (env.root / R.OUT_REL).resolve() in out.parents
    assert {"pipeline_run.json", "pipeline_run_monthly.csv", "summary.json", "monthly_full_precision.parquet"} <= set(
        p.name for p in out.iterdir())
    assert s["run"]["results_files_changed_outside_runner_folder"] == []
    assert Path(s["run"]["oracle_results_path_main_would_have_used"]) == env.oracle.json_path   # what main would have overwritten


def test_l1_identity_all_columns(env):
    s = R.run_l1(env.oracle, R.oracle_l1_answers(env.oracle), "own_all", own=True)
    _assert_identity(s)
    assert sorted(s["substitution"]["l1_columns"]) == sorted(C.CHARS)


def test_l2_identity(env):
    s = R.run_l2(env.oracle, R.oracle_l2_input(env.oracle), "own", own=True)
    _assert_identity(s)
    rep = s["substitution"]["l2_panel"]
    assert rep["generated_only_rows"] == 0 and rep["oracle_only_rows"] == 0


def test_l3_and_l4_identity(env, tmp_path):
    files = R.oracle_l3_inputs(env.oracle)
    s = R.run_l3(env.oracle, files, "own", own=True, factors="recompute")
    _assert_identity(s)
    assert s["substitution"]["l3_outputs"]["consistency_max_abs"]["fitted_minus_recomputed"] < 1e-12
    full = Path(s["output_folder"]) / "monthly_full_precision.parquet"
    # L4 from the full-precision monthly series of the L3 identity run: exact; from the oracle's monthly.csv (8 decimals): close
    s4 = R.run_l4(env.oracle, env.oracle.file("_monthly.csv"), "own", own=True, monthly_full=full)
    assert s4["identity_check_full_precision"]["passes"], s4["identity_check_full_precision"]["failures"]
    assert s4["identity_check_full_precision"]["statistics_compared"] == 6     # 5 statistics and the month count
    assert s4["identity_check"]["max_abs_difference"] < 1e-4
    st = s4["statistics_full_precision"]
    assert st["spread_mean_turnover_eq13"]["difference"] == pytest.approx(0, abs=1e-12)   # raw / 2 is eq. 13 for this book
    # the L3 files in the level layout (make_level_inputs.py: 'fitted', factors as parquet from the 8-decimal csv)
    d = tmp_path / "l3"
    d.mkdir()
    pr = pd.read_parquet(files["oos_predictions"]).rename(columns={"predicted": "fitted"}).drop(columns=["month"])
    pr.to_parquet(d / "oos_predictions.parquet", index=False)
    fo = pd.read_csv(files["factors_oos"])
    fo.rename(columns={fo.columns[0]: "date"}).assign(date=lambda x: pd.to_datetime(x["date"])).to_parquet(
        d / "factors_oos.parquet", index=False)
    pd.read_parquet(files["train_factors"]).to_parquet(d / "train_factors.parquet", index=False)
    pd.read_parquet(files["gammas"]).to_parquet(d / "gammas.parquet", index=False)
    s3f = R.run_l3(env.oracle, R.l3_files(d), "own_file_factors", own=True, factors="file")
    ic = s3f["identity_check"]
    assert ic["max_abs_difference"] < 1e-5             # only the tangency statistics move, by the 8-decimal factors
    assert s3f["statistics"]["oos_r2"]["difference"] == 0.0 and s3f["statistics"]["spread_net_sharpe"]["difference"] == 0.0
    assert 0 < s3f["substitution"]["l3_outputs"]["consistency_max_abs"]["f_file_minus_recomputed"] <= 5e-9


# ------------------------------------------------------------------------------------------------- a real substitution
def test_l1_perturbed_columns_move_the_statistics(env, tmp_path):
    rng = np.random.default_rng(5)
    raw = env.raw
    noise = raw[["cusip", "date"]].assign(value=rng.standard_normal(len(raw)))
    noise.to_parquet(tmp_path / "c1_noise.parquet", index=False)
    part = raw[["cusip", "date", "c3"]].rename(columns={"c3": "value"}).sample(frac=0.9, random_state=1)
    part.to_parquet(tmp_path / "c3_part.parquet", index=False)
    s = R.run_l1(env.oracle, {"c1": tmp_path / "c1_noise.parquet", "c3": tmp_path / "c3_part.parquet"}, "perturbed")
    assert "identity_check" not in s
    st = s["statistics"]
    for k in ("oos_r2", "spread_gross_sharpe", "tangency_gross_sharpe"):
        v = st[k]
        assert v["difference"] == pytest.approx(v["substituted"] - v["oracle"], abs=0) and v["difference"] != 0, k
    assert st["oos_r2"]["oracle"] == env.js["oos_r2"]
    rep = s["substitution"]["l1_columns"]
    assert rep["c1"]["both_present_and_differ"] == len(raw)
    assert rep["c3"]["oracle_present_generated_missing"] == len(raw) - len(part) and rep["c3"]["both_present_and_differ"] == 0
    assert st["observations"]["substituted"] < st["observations"]["oracle"]   # a missing characteristic drops the bond-month


# ------------------------------------------------------------------------------------------------- refusals
def test_refusals(env, tmp_path):
    with pytest.raises(SystemExit):                                          # not a characteristic column
        R.run_l1(env.oracle, {"oas": env.oracle.l1_answers["c1"]}, "bad")
    p = pd.read_parquet(R.oracle_l2_input(env.oracle))
    p.loc[p.index[3], "c2"] = np.nan
    p.to_parquet(tmp_path / "prep_nan.parquet", index=False)
    with pytest.raises(SystemExit, match="missing or infinite"):             # refused before main() runs
        R.run_l2(env.oracle, tmp_path / "prep_nan.parquet", "bad")
    files = dict(R.oracle_l3_inputs(env.oracle))
    pr = pd.read_parquet(files["oos_predictions"])
    pr.loc[pr.index[0], "cusip"] = "NOTABOND1"
    pr.to_parquet(tmp_path / "pred_bad.parquet", index=False)
    files["oos_predictions"] = tmp_path / "pred_bad.parquet"
    with pytest.raises(SystemExit, match="not in the prepared panel"):
        R.run_l3(env.oracle, files, "bad")
    assert not hasattr(P, "_SUBST_RT") and P.main is R._ORIG_MAIN


def test_oracle_configuration_must_match(env):
    bad = R.Oracle("synthetic", env.oracle.stem, dict(KW, universe="us_only"), env.oracle.l1_answers)
    with pytest.raises(SystemExit, match="does not match"):
        R.run_l1(bad, {"c2": env.oracle.l1_answers["c2"]}, "x", own=True)


# ------------------------------------------------------------------------------------------------- L1 run selection (no main)
def test_l1_run_selection(tmp_path):
    base = tmp_path / "claude-x" / "oracle_1" / "ledger"

    def mk(row, run, score, grades):
        d = base / f"row{row:02d}" / f"run{run}"
        for k, g in grades.items():
            (d / f"attempt{k}" / "output").mkdir(parents=True)
            (d / f"attempt{k}" / "output" / "result.parquet").write_bytes(b"x")
            (d / f"attempt{k}" / "grade.json").write_text(json.dumps(g))
        (d / "score.json").write_text(json.dumps(score))

    mk(4, 1, {"passes_at_999": True, "first_passing_attempt": 1, "best_attempt": 1},
       {0: {"passes_at_99": True}, 1: {"passes_at_99": True}})
    mk(5, 1, {"passes_at_999": False, "first_passing_attempt": None, "best_attempt": 0}, {0: {"passes_at_99": True}})
    mk(1, 1, {"passes_at_999": True, "first_passing_attempt": 0, "best_attempt": 0}, {0: {}})      # served under Oracle 1
    cols, sel = R.l1_run_columns(base, "oracle_1", 1)
    assert cols == {"bp": base / "row04/run1/attempt1/output/result.parquet"}
    assert "served" in sel["rows"][1] and "no attempt passes" in sel["rows"][5]
    cols99, _ = R.l1_run_columns(base, "oracle_1", 1, pass_rule="99")
    assert cols99["bp"].parts[-3] == "attempt0" and cols99["dte"].parts[-3] == "attempt0"
    with pytest.raises(SystemExit):
        R.l1_run_columns(base, "oracle_2", 1)


# ------------------------------------------------------------------------------------------------- monthly refit, as the oracles
@pytest.fixture(scope="module")
def synth_full(tmp_path_factory):
    """The same synthetic oracle with the monthly refit (fast False, the oracles' mode): one Gamma per out-of-sample month."""
    root = tmp_path_factory.mktemp("synth_full")
    df, _ = C.raw_panel(seed=7)
    path = C.write_panel(df, C.ipca_returns(df, z_lag=1, seed=3), root)
    st = _settings(root, path)
    kw = dict(KW, fast=False)
    with pytest.MonkeyPatch.context() as mp:
        for k, v in st.items():
            mp.setattr(P, k, v)
        P.main(dump_oos=True, dump_prepared=True, **kw)
    js = sorted((root / "results").glob("reference_run_full*.json"))
    assert len(js) == 1, js
    return types.SimpleNamespace(root=root, settings=st, oracle=R.Oracle("synthetic", js[0].with_suffix(""), kw))


def test_l2_and_l3_identity_monthly_refit(synth_full, monkeypatch):
    for k, v in synth_full.settings.items():
        monkeypatch.setattr(P, k, v)
    o = synth_full.oracle
    s3 = R.run_l3(o, R.oracle_l3_inputs(o), "own", own=True, factors="recompute")
    _assert_identity(s3)
    rep = s3["substitution"]["l3_outputs"]
    assert rep["gamma_refits"] == rep["months"] == s3["statistics"]["oos_months"]["oracle"]   # one refit per month
    _assert_identity(R.run_l2(o, R.oracle_l2_input(o), "own", own=True))

