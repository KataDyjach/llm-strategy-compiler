"""pipeline.py --dump-oos writes the out-of-sample frame and the Gamma
of every refit, and changes no result: on a synthetic panel, a run with the switch and a run without give the same results
json (except the time stamp) and the same monthly series; the two files have the expected columns, one prediction row per
out-of-sample bond-month and one Gamma per refit."""
import json

import numpy as np
import pandas as pd

import test_audit_2026_10_06_lookahead_canary as C

P = C.P


def _run(monkeypatch, root, path, dump):
    monkeypatch.setattr(P, "DATA_PATH", path)
    monkeypatch.setattr(P, "PROJECT_ROOT", root)
    monkeypatch.setattr(P, "CHARS", list(C.CHARS))
    monkeypatch.setattr(P, "CHAR_LAGS", {c: 1 for c in C.CHARS})
    monkeypatch.setattr(P, "CHAR_FILES", {})
    monkeypatch.setattr(P, "BASE_PANEL_CHARS", list(C.CHARS) + ["spread_dur", "oas"])
    monkeypatch.setattr(P, "K", 2)
    monkeypatch.setattr(P, "N_INIT", 36)
    monkeypatch.setattr(P, "RUN_BOOTSTRAP", False)
    P.main(fast=True, window="full", universe="all", dump_oos=dump)
    js = [j for j in sorted((root / "results").glob("reference_run_fast*.json")) if not j.stem.endswith(("_factors", "_gamma"))]
    assert len(js) == 1, js
    return js[0]


def test_dump_oos_writes_two_files_and_changes_no_result(monkeypatch, tmp_path):
    df, _ = C.raw_panel(seed=7)
    r = C.ipca_returns(df, z_lag=1, seed=3)
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(); b.mkdir()
    ja = _run(monkeypatch, a, C.write_panel(df, r, a), dump=False)
    jb = _run(monkeypatch, b, C.write_panel(df, r, b), dump=True)
    x, y = json.loads(ja.read_text()), json.loads(jb.read_text())
    x.pop("timestamp_utc", None); y.pop("timestamp_utc", None)
    assert x == y, "--dump-oos changed the results json"
    ma = pd.read_csv(ja.with_name(ja.stem + "_monthly.csv")); mb = pd.read_csv(jb.with_name(jb.stem + "_monthly.csv"))
    pd.testing.assert_frame_equal(ma, mb)
    assert not list(a.glob("results/*_oos_predictions.parquet")) and not list(a.glob("results/*_oos_gammas.parquet"))
    pr = pd.read_parquet(jb.with_name(jb.stem + "_oos_predictions.parquet"))
    assert {"date", "cusip", "actual", "predicted", "expected", "r_exc", "scale_den", "month"} <= set(pr.columns)
    assert len(pr) == y["observations"]
    ga = pd.read_parquet(jb.with_name(jb.stem + "_oos_gammas.parquet"))
    assert list(ga.columns) == ["refit_month", "instrument", "factor", "gamma"]
    n_ref = ga["refit_month"].nunique()
    assert n_ref >= 1 and len(ga) == n_ref * (len(C.CHARS) + 1) * 2
    assert set(ga["instrument"]) == set(C.CHARS) | {"const"} and np.isfinite(ga["gamma"]).all()
