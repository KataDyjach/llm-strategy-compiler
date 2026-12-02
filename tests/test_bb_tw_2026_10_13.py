"""
The month-begin return (comparison run), IPR's Spread-to-D2D (comparison run) and the alpha default. Synthetic frames; no data files needed.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm, spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "reference_pipeline"))

import pipeline as P  # noqa: E402


def test_begin_return_replaces_the_return_and_drops_the_column():
    df = pd.DataFrame({"cusip": ["A", "A", "B"], "date": pd.to_datetime(["2010-01-31", "2010-02-28", "2010-01-31"]),
                       "ret_vw": [0.01, 0.02, 0.03], "ret_vw_bgn": [0.005, np.nan, 0.025], "tret": [0.0, 0.0, 0.0]})
    out = P.substitute_begin_return(df.copy())
    assert "ret_vw_bgn" not in out.columns
    assert out["ret_vw"].iloc[0] == 0.005 and np.isnan(out["ret_vw"].iloc[1]) and out["ret_vw"].iloc[2] == 0.025
    assert (out["tret"] == 0.0).all()


def _ipr_frame(seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for d in pd.date_range("2010-01-31", periods=3, freq=pd.offsets.MonthEnd()):
        dd = rng.uniform(-1, 15, 300)
        lnpd = norm.logcdf(-dd)
        noise = rng.normal(0, 0.3, 300)
        oas = np.exp(-4.0 + 0.02 * lnpd + noise)
        for i in range(300):
            rows.append({"cusip": f"b{i}", "date": d, "oas": oas[i], "d2d": dd[i], "noise": noise[i]})
    return pd.DataFrame(rows)


def test_ipr_residual_is_orthogonal_and_recovers_the_noise():
    df = _ipr_frame()
    r = P.spread_to_d2d_ipr(df)
    x = norm.logcdf(-df["d2d"].to_numpy())
    for _d, g in df.assign(r=r, x=x).groupby("date"):
        assert abs(g["r"].mean()) < 1e-10
        assert abs(np.corrcoef(g["r"], g["x"])[0, 1]) < 1e-8
        assert np.corrcoef(g["r"], g["noise"])[0, 1] > 0.97   # the finite-sample noise is not exactly orthogonal to x


def test_ipr_removes_the_twin_kpps_version_keeps():
    df = _ipr_frame(1)
    kpp = np.log(df["oas"].to_numpy()) - norm.logcdf(-df["d2d"].to_numpy())
    r = P.spread_to_d2d_ipr(df)
    assert spearmanr(kpp, df["d2d"]).correlation > 0.9          # the twin
    assert abs(spearmanr(r, df["d2d"]).correlation) < 0.2       # gone


def test_ipr_missing_inputs_give_nan():
    df = _ipr_frame()
    df.loc[[0, 1], "d2d"] = np.nan
    df.loc[[2], "oas"] = np.nan
    r = P.spread_to_d2d_ipr(df)
    assert np.isnan(r[:3]).all() and np.isfinite(r[3:]).all()


@pytest.mark.parametrize("kw", [dict(return_price="bgn", microstructure="unadjusted_bgn"),
                                dict(return_price="bgn", kp2022_constructions="w005"),
                                dict(s2d_version="other")])
def test_invalid_combinations_stop_the_run(kw):
    with pytest.raises(SystemExit):
        P.main(**kw)


def test_switch_names_and_alpha_default_in_the_source():
    src = (ROOT / "reference_pipeline" / "pipeline.py").read_text()
    assert P.RETURN_PRICES == ("vw", "bid", "bgn") and P.SPREAD_TO_D2D == ("kpp", "ipr", "floor")  # floor: the default
    assert '("_retbgn" if return_price == "bgn" else "")' in src
    assert '("_s2dipr" if s2d_version == "ipr" else "")' in src
    assert P.BOOT_ALPHA_MODE == "kpp_code"
    assert '"--boot-alpha-mode", choices=["kps", "kpp_code"], default="kpp_code"' in src
