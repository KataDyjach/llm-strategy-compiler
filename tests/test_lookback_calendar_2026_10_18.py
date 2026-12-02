"""All return characteristics count their look-back windows in calendar months, in both oracles: one test over EVERY
look-back characteristic of both oracles.

The property: each column a primary run uses for a row built from past months is computed over CALENDAR months, so on a
bond-month whose window contains a month without a row it equals the calendar recomputation (missing where the calendar
rule needs a month that is not there), never a value reached by counting rows back over the gap.
  Oracle 1 (default run): rows 12 (mom6_m), 14 (mom6_rat = mom6_m x rating), 24 (bond_skew_m), 27 (bond_vol_m),
    28 (var_m) in monthly_window_chars.parquet / momentum_derived.parquet; row 25 (mom6_spread) in derived_spread_chars.parquet;
    row 13 (mom6_ind) is the industry-demeaned row 12 (tests/test_characteristic_formulas.py); row 29 (vix_beta) and
    Oracle 2's row 29 regress on a date-indexed panel (checked in the source below).
  Oracle 2 (--kp2022-constructions w005 ...): rows 12, 24, 27, 28 from kp2022_chars.parquet (mom6_kp_w005,
    bond_skew_kp_w005, bond_vol_kp_w005, var_kp_w005); row 25 jf_mom6_spread_cal in o2_bond.parquet.
  Stock-return rows (7; the 12-month inputs of D2D) roll over CRSP monthly rows; the CRSP file has no empty month for any
    linked security (data/_build/crsp_monthly_gaps_2026-10-18.log), checked by the slow test at the end.
The source test checks that no primary uses a rows column (the comparison run 'rows' and the rows columns of Oracle 2 stay)."""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
sys.path.insert(0, str(ROOT / "reference_pipeline"))
REQUIRE = os.environ.get("REQUIRE_BUILT_DATA") == "1"
N = 300
SEED = 18


def _src(rel):
    return (ROOT / rel).read_text()


def test_no_primary_uses_a_rows_column():
    s = _src("reference_pipeline/pipeline.py")
    a = s.index('    if firm_constructions == "jkp" and kp2022_constructions != "none":')
    block = s[a:s.index('    elif o2_d2d != "fixed":', a)]
    for rows_col in ('"jf_mom6")', '"jf_bond_vol")', '"jf_bond_skew")', '"jf_var")', '"jf_mom6_spread")'):
        assert rows_col not in block, f"Oracle 2 still takes the rows column {rows_col}"
    assert block.count('_subs["mom6_spread"] = ("o2_bond.parquet", "jf_mom6_spread_cal")') == 1
    # Oracle 1: the rows columns only under --mom-variant rows
    assert s.count('"mom6_m_rows")') == 1 and 'if mom_variant == "rows":' in s
    # the regressions of row 29 run on a date-indexed panel (calendar months) in both oracles
    for f in ("reference_pipeline/build_vix_beta.py", "reference_pipeline/build_o2_returns.py"):
        assert re.search(r'pivot_table\(index="date", columns="cusip"', _src(f)), f
    # the builders' primary columns are the calendar ones
    m = _src("reference_pipeline/build_monthly_chars.py")
    assert '"mom6_m": mom61[keep].astype(np.float32),' in m and '"mom6_m_rows": mom_rows.astype(np.float32),' in m
    d = _src("reference_pipeline/build_momentum_derived.py")
    assert 'p["mom6_rat"] = p["mom6_m"] * p["rating"]' in d


def _read(f, cols):
    p = DATA / f
    if not p.exists():
        if REQUIRE:
            pytest.fail(f"{f} missing although REQUIRE_BUILT_DATA=1")
        pytest.skip(f"{f} not built")
    import pyarrow.parquet as pq
    have = pq.read_schema(p).names
    if not set(cols) <= set(have):
        if REQUIRE:
            pytest.fail(f"{f} lacks {sorted(set(cols) - set(have))}: rebuild it ('LOOKBACK: calendar', 18 Oct 2026)")
        pytest.skip(f"{f} built before 'LOOKBACK: calendar'")
    x = pd.read_parquet(p, columns=["cusip", "date"] + cols)
    x["cusip"] = x["cusip"].astype(str).str.strip().str.upper()
    x["mo"] = pd.to_datetime(x["date"]).dt.year * 12 + pd.to_datetime(x["date"]).dt.month
    return x.drop(columns=["date"]).drop_duplicates(["cusip", "mo"])


def _pop_skew(x):
    d = x - x.mean()
    m2 = (d ** 2).mean()
    return float((d ** 3).mean() / m2 ** 1.5) if m2 > 0 else np.nan


def _matlab_q05(x):
    s = np.sort(x)
    k = len(s)
    pos = 0.05 * k + 0.5
    j = int(np.floor(pos))
    if pos < 1:
        return float(s[0])
    return float(s[j - 1] * (1 - (pos - j)) + s[min(j, k - 1)] * (pos - j))


def assert_window_matches(built, series, col, win_lo, win_hi, need, f, gap_lo):
    """built: frame (cusip, mo, col); series: dict cusip -> pd.Series of the input indexed by month (complete calendar
    months only where the input exists). Sample N window bond-months whose calendar window [mo-gap_lo, mo] has a month with
    no input row, recompute f over the calendar window [mo-win_lo, mo-win_hi] (need = the minimum of present months, or
    'all') and compare."""
    w = built[(built.mo >= 2003 * 12 + 8) & (built.mo <= 2020 * 12 + 9)]
    rng = np.random.default_rng(SEED)
    picks, tried = [], 0
    idx = rng.permutation(len(w))
    for i in idx:
        r = w.iloc[i]
        s = series.get(r.cusip)
        if s is None:
            continue
        tried += 1
        months = range(r.mo - gap_lo, r.mo + 1)
        if all(m in s.index for m in months):
            continue                                # no empty month in the window: both rules agree, not informative
        picks.append(r)
        if len(picks) >= N or tried > 200_000:
            break
    assert len(picks) >= 50, f"{col}: too few gap rows sampled ({len(picks)})"
    bad = []
    for r in picks:
        s = series[r.cusip]
        x = s.reindex(range(r.mo - win_lo, r.mo - win_hi + 1))
        if need == "ends":                          # row 25: the months t-6 and t only
            v = x.to_numpy()
            exp = f(v) if np.isfinite(v[0]) and np.isfinite(v[-1]) else np.nan
        elif need == "all":
            exp = f(x.to_numpy()) if x.notna().all() else np.nan
        else:
            v = x.dropna().to_numpy()
            exp = f(v) if len(v) >= need else np.nan
        got = r[col]
        if (np.isnan(exp) != pd.isna(got)) or (pd.notna(got) and abs(got - exp) > 1e-4 * max(1.0, abs(exp))):
            bad.append((r.cusip, r.mo, got, exp))
    assert not bad, f"{col}: {len(bad)} of {len(picks)} gap bond-months are not the calendar value, first {bad[:3]}"


@pytest.fixture(scope="module")
def panel():
    p = pd.read_parquet(DATA / "main_panel_2025.parquet", columns=["cusip", "date", "ret_vw", "tret"])
    p["cusip"] = p["cusip"].astype(str).str.strip().str.upper()
    p["mo"] = pd.to_datetime(p["date"]).dt.year * 12 + pd.to_datetime(p["date"]).dt.month
    p = p.dropna(subset=["ret_vw"]).drop_duplicates(["cusip", "mo"])
    p["rx"] = p["ret_vw"] - p["tret"]
    return p


def _series(df, col):
    return {c: g.set_index("mo")[col] for c, g in df.groupby("cusip")}


def test_oracle1_return_windows_are_calendar(panel):
    from minobs import MIN, WINDOWS
    b = _read("monthly_window_chars.parquet", ["mom6_m", "bond_vol_m", "bond_skew_m", "var_m"])
    R, X = _series(panel, "ret_vw"), _series(panel, "rx")
    assert_window_matches(b, R, "mom6_m", 5, 1, "all", np.sum, 5)                                       # row 12: t-5..t-1, all five
    assert_window_matches(b, R, "bond_vol_m", WINDOWS["vol"] - 1, 0, MIN["vol"], lambda v: float(np.std(v, ddof=1)), WINDOWS["vol"] - 1)
    assert_window_matches(b, R, "bond_skew_m", WINDOWS["skew"] - 1, 0, MIN["skew"], _pop_skew, WINDOWS["skew"] - 1)
    assert_window_matches(b, X, "var_m", WINDOWS["var"] - 1, 0, MIN["var"], lambda v: float(np.sort(v)[1]), WINDOWS["var"] - 1)


def test_oracle1_rows_13_14_follow_the_calendar_row_12():
    b = _read("monthly_window_chars.parquet", ["mom6_m"])
    d = _read("momentum_derived.parquet", ["mom6_rat", "mom6_ind"])
    keys = ["cusip", "mo"]
    x = d.merge(b, on=keys, how="left", validate="one_to_one")
    x = x.merge(_read("industry_dated.parquet", ["ff17_dated"]), on=keys, how="left", validate="one_to_one")
    x = x.merge(_read("main_panel_2025.parquet", ["fce_val"]), on=keys, how="left", validate="one_to_one")
    x = x.merge(_read("fisd_chars.parquet", ["rating"]), on=keys, how="left", validate="one_to_one")
    obs = x.dropna(subset=["mom6_m", "ff17_dated", "fce_val"]).copy()
    obs["weight"] = obs["fce_val"].astype("float64").clip(lower=0) + 1e-12
    obs["weighted_momentum"] = obs["weight"] * obs["mom6_m"]
    groups = obs.groupby(["mo", "ff17_dated"])
    average = groups["weighted_momentum"].transform("sum") / groups["weight"].transform("sum")
    expected = (obs["mom6_m"] - average).reindex(x.index)
    np.testing.assert_allclose(x["mom6_ind"], expected, rtol=1e-5, atol=1e-7, equal_nan=True)
    np.testing.assert_allclose(x["mom6_rat"], x["mom6_m"] * x["rating"], rtol=1e-5, atol=1e-7, equal_nan=True)


def test_spread_momentum_is_calendar_in_both_oracles():
    o1 = _read("oas_chars.parquet", ["oas"])
    d1 = _read("derived_spread_chars.parquet", ["mom6_spread"])
    floor = 0.0001
    s1 = {c: g.set_index("mo")["oas"] for c, g in o1.dropna(subset=["oas"]).groupby("cusip")}
    assert_window_matches(d1, s1, "mom6_spread", 6, 0, "ends",
           lambda v: float(np.log(max(v[0], floor)) - np.log(max(v[-1], floor))), 6)
    o2 = _read("o2_bond.parquet", ["jf_spr", "jf_mom6_spread_cal"])
    s2 = {c: g.set_index("mo")["jf_spr"] for c, g in o2.dropna(subset=["jf_spr"]).groupby("cusip")}

    def lr(v):
        return float(np.log(v[0]) - np.log(v[-1])) if v[0] > 0 and v[-1] > 0 else np.nan
    assert_window_matches(o2, s2, "jf_mom6_spread_cal", 6, 0, "ends", lr, 6)


def test_oracle2_return_windows_are_calendar():
    k = _read("kp2022_chars.parquet", ["rx_w005", "mom6_kp_w005", "bond_vol_kp_w005", "bond_skew_kp_w005", "var_kp_w005"])
    S = _series(k.dropna(subset=["rx_w005"]), "rx_w005")
    assert_window_matches(k, S, "mom6_kp_w005", 5, 0, "all", np.sum, 5)                                 # row 12: t-5..t, all six
    assert_window_matches(k, S, "bond_vol_kp_w005", 35, 0, 12, lambda v: float(np.std(v, ddof=1)), 35)
    assert_window_matches(k, S, "bond_skew_kp_w005", 35, 0, 12, _pop_skew, 35)
    assert_window_matches(k, S, "var_kp_w005", 35, 0, 12, _matlab_q05, 35)


@pytest.mark.slow
def test_crsp_monthly_has_no_empty_month_for_linked_securities():
    """Rows 7 and the D2D inputs roll over CRSP monthly ROWS (build_equity_chars.py); that equals calendar months only if no
    linked security has an empty month."""
    import glob
    link = pd.read_parquet(DATA / "bond_firm_link.parquet", columns=["permno"])
    need = set(link.permno.dropna().astype(int))
    files = [DATA / "CRSP Quarterly Update Stock - Version 2 Monthly Stock File .csv"] + \
            [Path(p) for p in sorted(glob.glob(str(DATA / "Monthly Stock File(extra_*).csv")))]
    m = pd.concat([ch[ch.PERMNO.isin(need)] for f in files
                   for ch in pd.read_csv(f, usecols=["PERMNO", "MthCalDt"], chunksize=500_000)])
    d = pd.to_datetime(m.MthCalDt, errors="coerce")
    m = m.assign(mi=d.dt.year * 12 + d.dt.month).dropna(subset=["mi"]).drop_duplicates(["PERMNO", "mi"])
    m = m[(m.mi >= 2002 * 12 + 1) & (m.mi <= 2020 * 12 + 9)].sort_values(["PERMNO", "mi"])
    assert int((m.groupby("PERMNO").mi.diff() > 1).sum()) == 0
