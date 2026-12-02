"""Oracle 2 reproduces Kelly and Pruitt's posted file (kp2022_public), not what Oracle 1 does from KPP's text.

1. The link: every bond of their file carries their one permno in every month of data/o2_link.parquet; every other bond keeps
   our dated link.
2. The spread recipe, on THEIR inputs: yield minus the CRSP fixed-term Treasury yield at the duration (build_o2_bond's own
   function) reproduces their 'spread' within 1 bp on every row; their age is (month - offering month) / 12.
3. The built Oracle 2 inputs against their columns, at least the measured shares
   (data/_build/o2_vs_kp_after_link_2026-10-18.log), less a margin.
4. pipeline.py takes these columns for Oracle 2 only (inside the Oracle 2 block).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
KP = DATA / "kp2022_public" / "corp_jkp_mergedv2.csv"
sys.path.insert(0, str(ROOT / "reference_pipeline"))
pytestmark = pytest.mark.skipif(not KP.exists(), reason="Kelly and Pruitt's file not on disk")


def _rd(name, cols):
    p = DATA / name
    if not p.exists():
        pytest.skip(f"{name} not built")
    d = pd.read_parquet(p, columns=["cusip", "date"] + cols)
    d["cusip"] = d["cusip"].astype(str).str.strip().str.upper()
    d["ym"] = pd.to_datetime(d["date"]).dt.year * 100 + pd.to_datetime(d["date"]).dt.month
    return d.drop(columns=["date"]).drop_duplicates(["cusip", "ym"])


@pytest.fixture(scope="module")
def kp():
    k = pd.read_csv(KP, low_memory=False, usecols=["dates", "cusip", "PERMNO_permno", "spread", "yield", "duration", "age",
                                                   "offrdate", "at_be", "at_me", "me", "rvol_21d", "totaldebt", "turn_vol",
                                                   "be_me"])
    k["cusip"] = k["cusip"].astype(str).str.strip().str.upper()
    return k.rename(columns={"dates": "ym"})


def test_link_is_their_permno_for_their_bonds_and_ours_otherwise(kp):
    o2 = _rd("o2_link.parquet", ["permno", "o2_source"])
    ours = _rd("bond_firm_link.parquet", ["permno"]).rename(columns={"permno": "pn_ours"})
    th = kp.drop_duplicates("cusip").set_index("cusip")["PERMNO_permno"]
    mine = o2[o2.cusip.isin(th.index)]
    assert (mine.o2_source == "theirs").all()
    assert (mine.permno.astype(float).to_numpy() == mine.cusip.map(th).astype(float).to_numpy()).all()
    other = o2[~o2.cusip.isin(th.index)].merge(ours, on=["cusip", "ym"])
    assert (other.o2_source == "ours").all()
    a, b = other.permno.astype(float).to_numpy(), other.pn_ours.astype(float).to_numpy()
    assert ((a == b) | (np.isnan(a) & np.isnan(b))).all()


def test_spread_recipe_reproduces_their_spread_on_their_inputs(kp):
    from build_o2_bond import treasury_at_duration
    x = kp.dropna(subset=["yield", "spread", "duration"])
    tr = treasury_at_duration(x["ym"].to_numpy(), x["duration"].to_numpy(float))
    d = np.abs((x["yield"].to_numpy() - tr) - x["spread"].to_numpy())
    assert len(x) > 400_000 and np.isfinite(d).all()
    assert (d <= 0.01).mean() == 1.0, f"within 1 bp on {100 * (d <= 0.01).mean():.4f}%"


def test_their_age_is_months_since_offering_over_12(kp):
    mo = (kp.ym // 100) * 12 + kp.ym % 100
    om = (kp.offrdate // 100) * 12 + kp.offrdate % 100
    x = kp.dropna(subset=["age", "offrdate"])
    assert (np.abs((mo - om) / 12.0 - kp.age)[x.index] < 1e-6).mean() > 0.9999


@pytest.mark.parametrize("theirs,file,col,share", [
    ("age", "o2_bond.parquet", "jf_age", 0.99),                     # 99.44% measured
    ("at_be", "jkp_firm_chars_o2link.parquet", "jf_bk_lev_o2l", 0.99),        # 99.37%
    ("at_me", "jkp_firm_chars_o2link.parquet", "jf_mkt_lev_o2l", 0.995),      # 99.80%
    ("rvol_21d", "jkp_firm_chars_o2link.parquet", "jf_eq_vol_o2l", 0.995),    # 99.90%
    ("totaldebt", "jkp_firm_chars_o2link.parquet", "jf_firm_debt_o2l", 0.99),  # 99.54%
    ("turn_vol", "jkp_firm_chars_o2link.parquet", "jf_turn_vol_o2l", 0.92),   # 92.48%
    ("be_me", "jkp_firm_chars_o2link.parquet", "jf_bp_o2l", 0.955),           # 96.13%
    ("me", "o2_d2d_ind.parquet", "jf_me", 0.999),                    # 100.00%
])
def test_built_oracle2_inputs_match_their_columns(kp, theirs, file, col, share):
    x = kp[["cusip", "ym", theirs]].merge(_rd(file, [col]), on=["cusip", "ym"]).dropna(subset=[theirs, col])
    w = (np.abs(x[theirs] - x[col]) <= 1e-3 * np.abs(x[theirs])).mean()
    assert len(x) > 300_000 and w >= share, f"{theirs} vs {col}: within 0.1% on {100 * w:.2f}% of {len(x):,}"


def test_pipeline_takes_them_for_oracle2_only():
    src = (ROOT / "reference_pipeline" / "pipeline.py").read_text()
    a = src.index('    if firm_constructions == "jkp" and kp2022_constructions != "none":')
    b = src.index('    elif o2_d2d != "fixed":', a)
    block = src[a:b]
    for needle in ['_subs[_prim] = ("jkp_firm_chars_o2link.parquet", _alt + "_o2l")', '_subs["age"] = ("o2_bond.parquet", "jf_age")',
                   '_subs["mom6_eq"] = ("o2_d2d_ind.parquet", "jf_ret61")', '_subs["mcap"] = ("o2_d2d_ind.parquet", "jf_me")',
                   '_subs["oas"] = ("o2_bond.parquet", "jf_spr")', '_subs["spread_dur"] = ("o2_bond.parquet", "jf_dur")',
                   '_subs["mom6_spread"] = ("o2_bond.parquet", "jf_mom6_spread_cal")', '"spr_rat_o2"', '"spr_d2d_kp_o2"',
                   '_subs["vix_beta"] = ("o2_returns.parquet", "jf_vix_beta")']:
        assert block.count(needle) == 1, needle
        assert src.count(needle) == 1, f"{needle} also outside the Oracle 2 block"


def test_every_oracle2_column_is_on_disk():
    """Every (file, column) Oracle 2 substitutes exists, so the run cannot stop at 'comparison column ... is not on disk'."""
    import pyarrow.parquet as pq
    import pipeline as P
    need = {"jkp_firm_chars_o2link.parquet": [c + "_o2l" for c in P.JF_COLUMNS.values()],
            "o2_bond.parquet": ["jf_age", "jf_spr", "jf_dur", "jf_mom6_spread", "jf_mom6_spread_cal"],
            "o2_d2d_ind.parquet": ["jf_d2d", "jf_d2d_pit", "jf_ret61ind", "jf_ret61", "jf_me"],
            "o2_row14.parquet": ["spr_rat_o2", "spr_d2d_kp_o2", "spr_d2d_kp_pit_o2"],
            "o2_returns.parquet": ["jf_mom6", "jf_vix_beta", "jf_bond_vol", "jf_bond_skew", "jf_var"]}
    for f, cols in need.items():
        p = DATA / f
        if not p.exists():
            pytest.skip(f"{f} not built")
        missing = sorted(set(cols) - set(pq.read_schema(p).names))
        assert not missing, (f, missing)


def test_their_mom6_counts_observations(kp):
    """Their mom6 is the sum of retexcwins over the bond's six most recent rows,
    t-5..t, all present, on every row that carries it, including rows whose six rows span a gap."""
    k = pd.read_csv(KP, low_memory=False, usecols=["dates", "cusip", "retexcwins", "mom6"])
    k["mo"] = (k.dates // 100) * 12 + k.dates % 100
    k = k.sort_values(["cusip", "mo"]).reset_index(drop=True)
    r6 = k.groupby("cusip")["retexcwins"].transform(lambda s: s.rolling(6, min_periods=6).sum())
    has = k.mom6.notna()
    assert has.sum() > 400_000
    assert ((r6[has] - k.mom6[has]).abs() < 1e-6).all() and r6[~has].isna().all()
    gap = (k.mo - k.groupby("cusip")["mo"].shift(5)) > 5
    assert (gap & has).sum() > 100, "no gap rows with a value: the test would not tell rows from months"


@pytest.mark.parametrize("theirs,source,rule", [("mom6", "retexcwins", "sum"), ("mom6mspread", "spread", "log6")])
def test_their_six_back_columns_count_rows(theirs, source, rule):
    """Every column of their file that looks six back, row 12 mom6
    and row 25 mom6mspread, counts the bond's ROWS: equal to the six-rows value on every row that carries it, and on the
    rows whose sixth earlier row is not month t-6 the calendar value never equals it."""
    k = pd.read_csv(KP, low_memory=False, usecols=["dates", "cusip", source, theirs])
    k["mo"] = (k.dates // 100) * 12 + k.dates % 100
    k = k.sort_values(["cusip", "mo"]).reset_index(drop=True)
    g = k.groupby("cusip")
    if rule == "sum":
        rows = g[source].transform(lambda s: s.rolling(6, min_periods=6).sum())
        cal = None              # on a gap row a calendar six-month sum lacks a month, so a value there is a rows value
    else:
        with np.errstate(divide="ignore", invalid="ignore"):
            rows = np.log(g[source].shift(6)) - np.log(k[source])
            c6 = k[["cusip", "mo", source]].assign(mo=k.mo + 6).rename(columns={source: "_c"})
            cal = np.log(k[["cusip", "mo"]].merge(c6, on=["cusip", "mo"], how="left")["_c"]) - np.log(k[source])
    has = k[theirs].notna()
    assert has.sum() > 400_000
    assert (np.abs(rows[has] - k[theirs][has]) < 1e-6).all() and not np.isfinite(rows[~has]).any()
    gap = (k.mo - g["mo"].shift(5 if rule == "sum" else 6)) > (5 if rule == "sum" else 6)
    assert (gap & has).sum() > 100, "no gap rows with a value: the test would not tell rows from months"
    if cal is not None:
        assert not (np.abs(cal[gap & has] - k[theirs][gap & has]) < 1e-6).any()


def test_oracle2_row25_is_six_rows_of_their_spread():
    """Oracle 2's jf_mom6_spread equals ln(jf_spr six rows back) - ln(jf_spr), recomputed here on o2_bond.parquet's rows."""
    b = _rd("o2_bond.parquet", ["jf_spr", "jf_mom6_spread"]).sort_values(["cusip", "ym"]).reset_index(drop=True)
    s6 = b.groupby("cusip")["jf_spr"].shift(6)
    with np.errstate(divide="ignore", invalid="ignore"):
        mine = np.where((s6 > 0) & (b.jf_spr > 0), np.log(s6) - np.log(b.jf_spr), np.nan)
    mine = pd.Series(mine)
    both = mine.notna() | b.jf_mom6_spread.notna()
    assert both.sum() > 1_000_000
    assert (np.abs(mine[both] - b.jf_mom6_spread[both]) <= 1e-9).all()
    mo = (b.ym // 100) * 12 + b.ym % 100
    gap = (mo - b.groupby("cusip")["ym"].shift(6).pipe(lambda y: (y // 100) * 12 + y % 100)) > 6
    assert (gap & b.jf_mom6_spread.notna()).sum() > 100_000      # the bond-months after a gap


def test_their_36_row_columns_count_panel_rows():
    """Their volatility, skew and VaR (rows 27, 24, 28) equal window_stats over the bond's 36 most
    recent rows of their panel (a row without a return counts as a row) on every row that carries them; the calendar rule
    and the rule over only the rows with a return do not."""
    from build_o2_returns import panel_row_stats
    k = pd.read_csv(KP, low_memory=False, usecols=["dates", "cusip", "retexcwins", "volatility", "skew", "VaR"])
    k["mo"] = (k.dates // 100) * 12 + k.dates % 100
    k = k.sort_values(["cusip", "mo"]).reset_index(drop=True)
    code_ = pd.factorize(k.cusip)[0]
    x = k.retexcwins.to_numpy(float)
    rows = panel_row_stats(code_, k.groupby("cusip").cumcount().to_numpy(), x)
    cal = panel_row_stats(code_, (k.mo - k.groupby("cusip").mo.transform("min")).to_numpy(), x)
    for j, col in enumerate(["volatility", "skew", "VaR"]):
        th = k[col].to_numpy(float)
        has = np.isfinite(th)
        assert has.sum() > 370_000
        ok = lambda v, th=th: np.isfinite(v) & (np.abs(v - th) <= 1e-6 * np.maximum(1.0, np.abs(th)))
        assert ok(rows[j])[has].all() and not np.isfinite(rows[j][~has]).any(), col
        assert (has & ~ok(cal[j])).sum() > 1_000, f"{col}: the calendar rule also fits; the test would not tell them apart"


def test_oracle2_36_row_columns_built_over_panel_rows():
    from build_o2_returns import panel_row_stats
    o = _rd("o2_returns.parquet", ["jf_bond_vol", "jf_bond_skew", "jf_var"])
    c = _rd("kp2022_chars.parquet", ["rx_w005", "bond_vol_kp_w005"])
    x = c.merge(o, on=["cusip", "ym"], how="left").sort_values(["cusip", "ym"]).reset_index(drop=True)
    mine = panel_row_stats(pd.factorize(x.cusip)[0], x.groupby("cusip").cumcount().to_numpy(), x.rx_w005.to_numpy(float))
    w = (x.ym >= 200308) & (x.ym <= 202009)
    for j, col in enumerate(["jf_bond_vol", "jf_bond_skew", "jf_var"]):
        b = x[col].to_numpy(float)
        same = (np.isnan(mine[j]) & np.isnan(b)) | (np.abs(mine[j] - b) <= 1e-9 * np.maximum(1.0, np.abs(b)))
        assert (~same[w.to_numpy()]).sum() <= 500, (col, int((~same[w.to_numpy()]).sum()))   # the panel rows without a return
    assert (w & (np.abs(x.jf_bond_vol - x.bond_vol_kp_w005) > 1e-9)).sum() > 100_000   # differs from the calendar column


def test_oracle2_row12_is_six_rows_of_the_clipped_return():
    from build_o2_returns import rows_sum
    o = _rd("o2_returns.parquet", ["jf_mom6"])
    c = _rd("kp2022_chars.parquet", ["rx_w005", "mom6_kp_w005"])
    pnl = _rd("main_panel_2025.parquet", [])                       # the panel's rows
    x = pnl.merge(c, on=["cusip", "ym"], how="outer").merge(o, on=["cusip", "ym"], how="left")
    x = x.sort_values(["cusip", "ym"]).reset_index(drop=True)
    # an independent path: six panel rows, all with a return (a row without one makes the sum missing)
    x["mine"] = x.groupby("cusip")["rx_w005"].transform(lambda s: s.rolling(6, min_periods=6).sum())
    r = x.dropna(subset=["rx_w005"]).reset_index(drop=True)
    mine = r["mine"]
    b = mine.notna() | r.jf_mom6.notna()
    assert (np.abs(mine[b] - r.jf_mom6[b]) <= 1e-6 + 1e-6 * np.abs(mine[b])).all()
    both = r.jf_mom6.notna() & r.mom6_kp_w005.notna()
    assert (np.abs(r.jf_mom6[both] - r.mom6_kp_w005[both]) <= 1e-6 + 1e-6 * np.abs(r.mom6_kp_w005[both])).all()
    assert (r.jf_mom6.notna() & r.mom6_kp_w005.isna()).sum() > 100_000      # the bond-months after a gap
    assert rows_sum(np.arange(1, 9, dtype=float), np.array([0] * 8), 6)[5] == 21.0
