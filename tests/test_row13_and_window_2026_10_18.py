"""Two tests:
  1. Oracle 1's row 13 (Mom. 6m industry): Mom. 6m minus its face-value-weighted mean within the Fama-French 17 industry and
     month (build_momentum_derived.py), recomputed here from the raw inputs on three months, with
     the weights clipped at zero; a test that would fail on FF30 or on equal weights.
  2. The evaluation window: Oracle 1 and Oracle 2 runs carry the same sample window, read from the results files that
     record it."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MONTHS = ["2006-03-31", "2012-09-30", "2019-06-30"]


@pytest.fixture(scope="module")
def panel():
    need = [DATA / "momentum_derived.parquet", DATA / "monthly_window_chars.parquet", DATA / "main_panel_2025.parquet"]
    if not all(p.exists() for p in need):
        pytest.skip("built files not on disk")
    ms = pd.to_datetime(MONTHS)
    def rd(f, cols):
        d = pd.read_parquet(f, columns=cols)
        d["date"] = (pd.to_datetime(d["date"]) + pd.offsets.MonthEnd(0)).dt.normalize()
        d["cusip"] = d["cusip"].astype(str).str.strip().str.upper()
        return d[d["date"].isin(ms)]
    p = rd(DATA / "main_panel_2025.parquet", ["cusip", "date", "ff17num", "ff30num", "fce_val"])
    w = rd(DATA / "monthly_window_chars.parquet", ["cusip", "date", "mom6_m"])
    b = rd(DATA / "momentum_derived.parquet", ["cusip", "date", "mom6_ind"])
    return p.merge(w, on=["cusip", "date"], how="left").merge(b, on=["cusip", "date"], how="left")


def _demean(x, grp, wt):
    ok = x["mom6_m"].notna() & x[grp].notna() & x[wt].notna()
    d = x[ok].copy()
    wv = d[wt].clip(lower=0) + 1e-12
    if wt == "one":
        wv = pd.Series(1.0, index=d.index)
    mu = (wv * d["mom6_m"]).groupby([d["date"], d[grp]]).transform("sum") / wv.groupby([d["date"], d[grp]]).transform("sum")
    return (d["mom6_m"] - mu).reindex(x.index)


def test_row13_is_ff17_face_value_weighted(panel):
    x = panel.copy()
    mine = _demean(x, "ff17num", "fce_val")
    both = mine.notna() & x["mom6_ind"].notna()
    assert both.sum() > 3000
    assert np.allclose(mine[both], x.loc[both, "mom6_ind"].astype(float), atol=1e-5)
    # the alternatives it must NOT equal
    ff30 = _demean(x, "ff30num", "fce_val")
    ew = _demean(x.assign(one=1.0), "ff17num", "one")
    for alt in (ff30, ew):
        ok = alt.notna() & x["mom6_ind"].notna()
        assert (np.abs(alt[ok] - x.loc[ok, "mom6_ind"].astype(float)) > 1e-5).mean() > 0.5


def test_oracle_runs_share_the_window():
    files = [ROOT / "results/reference_run_full.json"] + sorted((ROOT / "results").glob("reference_run_full_kp2022_universe*_jf.json"))
    runs = [json.loads(f.read_text()) for f in files if f.exists()]
    runs = [r for r in runs if "window" in r]            # older results files do not record it
    if len(runs) < 2:
        pytest.skip("no two oracle runs written since the window was recorded (code edit 18b)")
    assert len({(r["window"], tuple(r["window_bounds"] or ())) for r in runs}) == 1, [r["window"] for r in runs]
    assert len({r["oos_months"] for r in runs}) == 1
