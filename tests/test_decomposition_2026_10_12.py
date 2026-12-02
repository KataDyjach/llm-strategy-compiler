"""
The decomposition switches, the 'everywhere' comparison run split, the KP2022 comparison without clipping, and their
columns. Synthetic frames for the switches; the built files for the columns (skipped if absent).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "reference_pipeline"))

import pipeline as P  # noqa: E402

DATA = ROOT / "data"


def _frame():
    dates = pd.date_range("2010-01-31", periods=8, freq=pd.offsets.MonthEnd())
    rows = []
    for b, base in (("A", 0.010), ("B", 0.030)):
        for i, d in enumerate(dates):
            rows.append({"cusip": b, "date": d, "md_dur": 4.0 + i, "cs": base + 0.001 * i, "spread_dur": 9.9,
                         "oas": 0.5, "mom6_spread": 7.7, "spread_to_d2d": 8.8, "d2d": 2.0})
    return pd.DataFrame(rows)


def test_split_objects():
    assert P.SPREAD_OBJECTS["dur_only"] == {"dur": "md_dur", "spread": "oas"}
    assert P.SPREAD_OBJECTS["spread_only"] == {"dur": "spread_dur", "spread": "cs"}


def test_dur_only_changes_row_6_only():
    df = P.substitute_panel_objects_everywhere(_frame(), parts="dur")
    assert np.allclose(df["spread_dur"], df["md_dur"])
    assert (df["oas"] == 0.5).all() and (df["mom6_spread"] == 7.7).all() and (df["spread_to_d2d"] == 8.8).all()


def test_spread_only_changes_rows_18_25_26_only():
    df = P.substitute_panel_objects_everywhere(_frame(), parts="spread")
    assert (df["spread_dur"] == 9.9).all()
    assert np.allclose(df["oas"], df["cs"])
    assert not (df["spread_to_d2d"] == 8.8).any()


@pytest.mark.parametrize("kw", [
    {"kp2022_parts": "momentum"},                                   # parts need T
    {"kp2022_mom_skip": True},                                      # skip needs T
    {"kp2022_constructions": "w005", "kp2022_parts": "windows", "kp2022_mom_skip": True},
    {"mom_variant": "c6n", "kp2022_constructions": "w005"},
    {"mom_variant": "bad"},
    {"window_excess": True, "kp2022_constructions": "w005"},
    {"kp2022_parts": "bad", "kp2022_constructions": "w005"},
])
def test_incompatible_switches_stop(kw):
    with pytest.raises(SystemExit):
        P.main(fast=True, **kw)


def test_raw_tag_and_suffixes_in_source():
    src = (ROOT / "reference_pipeline/pipeline.py").read_text()
    assert '"raw"' in src and "_kpskip" in src and "_mv{mom_variant}" in src and "_winx" in src
    assert 'kp2022_constructions != "none" and kp2022_parts == "all"' in src   # the return only for full T


@pytest.mark.skipif(not (DATA / "momentum_variants.parquet").exists(), reason="momentum_variants.parquet not built")
def test_variants_against_primary_and_each_other():
    v = pd.read_parquet(DATA / "momentum_variants.parquet", columns=["cusip", "date", "mom6_c5s", "mom6_c6n", "mom6_c5n", "mom6_s5s"])
    mw = pd.read_parquet(DATA / "monthly_window_chars.parquet", columns=["cusip", "date", "mom6_m"])
    p = pd.read_parquet(DATA / "main_panel_2025.parquet", columns=["cusip", "date", "ret_vw"])
    for d in (v, mw, p):
        d["date"] = pd.to_datetime(d["date"]) + pd.offsets.MonthEnd(0)
        d["cusip"] = d["cusip"].astype(str).str.strip().str.upper()
    x = v.merge(mw, on=["cusip", "date"]).merge(p, on=["cusip", "date"])
    # the primary Mom. 6m is SUMMED, so the variant equal to it is s5s (c5s is compounded)
    both = x["mom6_s5s"].notna() & x["mom6_m"].notna()
    assert both.sum() > 100_000
    assert (np.abs(x.loc[both, "mom6_s5s"] - x.loc[both, "mom6_m"]) <= 1e-6).mean() == 1.0       # s5s is the primary
    # c6n (t-5..t) = (1 + c5s (t-5..t-1)) (1 + r_t) - 1
    ok = x["mom6_c6n"].notna() & x["mom6_c5s"].notna()
    rhs = (1 + x.loc[ok, "mom6_c5s"].astype(float)) * (1 + x.loc[ok, "ret_vw"].astype(float)) - 1
    assert np.allclose(x.loc[ok, "mom6_c6n"].astype(float), rhs, atol=2e-6)
    # c5n at t (t-4..t) = c5s at t+1 (t-4..t), by calendar month
    nxt = x[["cusip", "date", "mom6_c5s"]].assign(date=lambda d: d["date"] - pd.offsets.MonthEnd(1))
    y = x[["cusip", "date", "mom6_c5n"]].merge(nxt, on=["cusip", "date"]).dropna()
    assert np.allclose(y["mom6_c5n"], y["mom6_c5s"], atol=1e-6)
    # summed is not compounded
    assert (np.abs(x["mom6_s5s"] - x["mom6_c5s"]) > 1e-6).mean() > 0.5


@pytest.mark.skipif(not (DATA / "kp2022_chars.parquet").exists(), reason="kp2022_chars.parquet not built")
def test_kpskip_is_the_sum_over_t5_t1():
    k = pd.read_parquet(DATA / "kp2022_chars.parquet", columns=["cusip", "date", "rx_w005", "mom6_kp_w005", "mom6_kpskip_w005", "rx_raw"])
    k["date"] = pd.to_datetime(k["date"]) + pd.offsets.MonthEnd(0)
    some = k["cusip"].drop_duplicates().sample(300, random_state=0)
    s = k[k["cusip"].isin(some)].sort_values(["cusip", "date"])
    checked = 0
    for _, g in s.groupby("cusip"):
        g = g.set_index("date").asfreq("ME")
        roll = g["rx_w005"].rolling(5, min_periods=5).sum().shift(1)
        both = g["mom6_kpskip_w005"].notna() & roll.notna()
        assert np.allclose(g.loc[both, "mom6_kpskip_w005"], roll[both], atol=1e-6)
        assert (g["mom6_kpskip_w005"].notna() <= roll.notna()).all()        # never from fewer than five months
        checked += int(both.sum())
    assert checked > 1000
    raw_bigger = (k["rx_raw"].abs() >= k["rx_w005"].abs() - 1e-7).mean()
    assert raw_bigger == 1.0                                               # raw is not clipped
