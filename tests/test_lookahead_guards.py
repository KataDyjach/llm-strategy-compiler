"""
Seven look-ahead guards.

Every one asks the same question in a different place: can a value used to predict the return of month t+1 have been
known only after month t? Each guard tests the property its docstring states, on every row or on a fixed random sample.

Guards 6 and 7 (the training window and the tradable expected return) run the real pipeline on a small synthetic panel in tests/test_lookahead_behaviour_2026_10_17.py, with the tangency history,
the dependent-variable alignment and a cross-sectional canary. Guard 1 is a single bond-month check. Guards 2
and 4 also assert that the leaky version would differ ('discriminates'); guards 3, 3b and 5 have no such assertion.

Built files: a missing file skips the guard, EXCEPT when REQUIRE_BUILT_DATA=1 (set by the chain after a full build),
where it fails, so a run on a machine without the data cannot report a silent success.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
sys.path.insert(0, str(ROOT / "reference_pipeline"))
REQUIRE = os.environ.get("REQUIRE_BUILT_DATA") == "1"
SEED = 20261017
ME = pd.offsets.MonthEnd(0)


def _need(name: str):
    p = DATA / name
    if not p.exists():
        if REQUIRE:
            pytest.fail(f"{name} is missing although REQUIRE_BUILT_DATA=1")
        pytest.skip(f"{name} not built yet")
    return p


def _key(df):
    df["cusip"] = df["cusip"].astype("string").str.strip().str.upper()
    df["date"] = (pd.to_datetime(df["date"]) + ME).dt.normalize()
    return df


# ---------------------------------------------------------------- guard 1
def test_rolling_window_closes_before_the_predicted_month():
    """GUARD 1 (unchanged). bond_vol_m at month t is the sample sd of the 24 months ending at t, not t+1."""
    mw = _key(pd.read_parquet(_need("monthly_window_chars.parquet"), columns=["cusip", "date", "bond_vol_m"]))
    full = _key(pd.read_parquet(_need("main_panel_2025.parquet"), columns=["cusip", "date", "ret_vw"]))
    sub = mw.dropna(subset=["bond_vol_m"])
    assert len(sub), "no bond_vol_m values to check"
    row = sub.iloc[len(sub) // 2]
    ser = full[full["cusip"] == row["cusip"]].sort_values("date")
    ser = ser.set_index(ser["date"].dt.to_period("M"))["ret_vw"]
    here = pd.Period(row["date"], freq="M")
    at_t = ser.reindex(pd.period_range(end=here, periods=24, freq="M")).dropna()
    at_t1 = ser.reindex(pd.period_range(end=here + 1, periods=24, freq="M")).dropna()
    assert len(at_t) >= 12
    if len(at_t1) >= 12 and abs(at_t1.std() - at_t.std()) > 1e-8:
        assert abs(row["bond_vol_m"] - at_t.std(ddof=1)) < abs(row["bond_vol_m"] - at_t1.std(ddof=1)), \
            "bond_vol_m at month t is closer to the window ending at t+1"
    # the sample standard deviation
    assert row["bond_vol_m"] == pytest.approx(at_t.std(ddof=1), rel=1e-4, abs=1e-9)


# ---------------------------------------------------------------- guard 2
def test_momentum_is_months_t5_to_t1_and_never_month_t():
    """GUARD 2. On 300 random bond-months, mom6_m at month t equals the sum of the bond's returns over
    calendar months t-5 .. t-1 (all five present), and the same sum over t-4 .. t (a window that includes month t)
    differs on most of them: a partial leak (month t inside the window for some bonds) fails the equality on those
    bonds, which a correlation bar would not see."""
    w = _key(pd.read_parquet(_need("monthly_window_chars.parquet"), columns=["cusip", "date", "mom6_m"]))
    p = _key(pd.read_parquet(_need("main_panel_2025.parquet"), columns=["cusip", "date", "ret_vw", "tret"]))
    p = p.dropna(subset=["ret_vw"]).set_index(["cusip", "date"]).sort_index()["ret_vw"]
    s = w[(w.date >= "2003-08-01") & (w.date <= "2020-09-30")].dropna(subset=["mom6_m"]).sample(n=300, random_state=SEED)
    bad, differs = [], 0
    for _, r in s.iterrows():
        h = p.loc[r["cusip"]]
        prev = h.reindex([r["date"] - pd.offsets.MonthEnd(k) for k in range(5, 0, -1)])
        incl = h.reindex([r["date"] - pd.offsets.MonthEnd(k) for k in range(4, -1, -1)])
        if prev.notna().all() and abs(float(prev.sum()) - r["mom6_m"]) > 1e-5 * max(1.0, abs(r["mom6_m"])):
            bad.append((r["cusip"], r["date"].date(), r["mom6_m"], float(prev.sum())))
        differs += int(incl.notna().all() and abs(float(incl.sum()) - r["mom6_m"]) > 1e-5)
    assert not bad, f"{len(bad)} of 300 mom6_m values are not the sum over t-5..t-1, first: {bad[:3]}"
    assert differs >= 200, f"the window including month t differs on only {differs} of 300: the test would not see a leak"


# ---------------------------------------------------------------- guard 3
ANNUAL_COLS = ["bp", "dte", "firm_debt", "bk_lev", "mkt_lev", "op_lev", "prof", "prof_chg",
               "dte_annual", "op_lev_ann", "firm_debt_ann", "bk_lev_ann", "mkt_lev_ann", "prof_ann", "prof_chg_ann",
               "d2d_annual_debt"]
QUARTERLY_COLS = ["ep", "turn_vol", "dte_q", "firm_debt_q", "bk_lev_q", "mkt_lev_q", "op_lev_q", "turn_vol_cur4",
                  "turn_vol_20q", "prof_q_nf", "prof_chg_q_nf", "prof_ttm_nf", "dte_ttm", "op_lev_ttm", "bk_lev_prq",
                  "mkt_lev_prq", "bk_lev_pq", "mkt_lev_pq"]


def _acc_with_audit():
    """The full build if it carries the audit columns, else the smoke build."""
    import pyarrow.parquet as pq
    for p in (DATA / "accounting_chars.parquet", DATA / "_build/accounting_chars_smoke.parquet"):
        if p.exists() and {"a_avail", "q_avail"} <= set(pq.ParquetFile(p).schema.names):
            return p
    if REQUIRE:
        pytest.fail("no accounting file with the audit columns although REQUIRE_BUILT_DATA=1")
    pytest.skip("no accounting file with the audit columns yet: rebuild (the chain) or ACCT_SMOKE=1")


def test_every_accounting_value_was_available_at_its_month():
    """GUARD 3. On EVERY bond-month and every accounting column, the record behind the value was public
    at the month: annual records from datadate + 6 months and for fewer than 12 months; quarterly records from their
    report date (else datadate + 4 months), never before the quarter end, and for fewer than 6 months."""
    p = _acc_with_audit()
    import pyarrow.parquet as pq
    have = set(pq.ParquetFile(p).schema.names)
    missing = [c for c in ANNUAL_COLS + QUARTERLY_COLS + ["d2d", "pd_naive"] if c not in have]
    assert not missing, f"{p.name}: columns the guard covers are missing: {missing}"
    d = pd.read_parquet(p, columns=["date"] + ANNUAL_COLS + QUARTERLY_COLS + ["d2d", "pd_naive", "a_datadate", "a_avail", "q_datadate", "q_avail"])
    # one attached record per frequency and bond-month serves every column of that frequency (build_accounting_chars._step)
    # row 23 takes the quarterly debt, else the annual: a D2D needs one of the two records, public at the month
    dd = d[d[["d2d", "pd_naive"]].notna().any(axis=1)]
    ok_q = dd.q_avail.notna() & (dd.q_avail <= dd.date)
    ok_a = dd.a_avail.notna() & (dd.a_avail <= dd.date)
    assert (ok_q | ok_a).all(), f"{p.name}: a D2D with no public debt record at its month on {int((~(ok_q | ok_a)).sum())} bond-months"
    d["date"] = pd.to_datetime(d["date"])
    mo = lambda s: s.dt.year * 12 + s.dt.month
    a = d[d[ANNUAL_COLS].notna().any(axis=1)]
    assert a["a_avail"].notna().all(), f"{p.name}: an annual value without its record's availability"
    assert (a.a_avail <= a.date).all(), f"{p.name}: an annual value used before its record was public"
    assert (a.a_avail == a.a_datadate + pd.DateOffset(months=6)).all(), f"{p.name}: an annual record not on the 6-month rule"
    assert ((mo(a.date) - mo(a.a_avail)) < 12).all(), f"{p.name}: an annual record held 12 months or more"
    q = d[d[QUARTERLY_COLS].notna().any(axis=1)]
    assert q["q_avail"].notna().all(), f"{p.name}: a quarterly value without its record's availability"
    assert (q.q_avail <= q.date).all(), f"{p.name}: a quarterly value used before its quarter was public"
    assert (q.q_avail >= q.q_datadate).all(), f"{p.name}: a quarter public before it ended"
    assert ((mo(q.date) - mo(q.q_avail)) < 6).all(), f"{p.name}: a quarterly record held 6 months or more"


def test_the_quarter_attached_is_the_latest_public_one_and_follows_the_report_date():
    """GUARD 3b. On 200 random bond-months, recomputed from the raw CCM quarterly file: the attached quarter's
    availability is its report date where that is on or after the quarter end, else the quarter end + 4 months, and no
    LATER quarter of the firm was already public at the month (the merge looks backward, never forward)."""
    p = _acc_with_audit()
    d = pd.read_parquet(p, columns=["cusip", "date", "gvkey", "q_datadate", "q_avail"]).dropna(subset=["q_avail"])
    d["date"] = pd.to_datetime(d["date"])
    s = d.sample(n=min(200, len(d)), random_state=SEED)
    q = pd.read_csv(DATA / "CRSP:Compustat Merged Database - Fundamentals Quarterly(vol2).csv",
                    usecols=["GVKEY", "datadate", "rdq", "fyearq", "fqtr"])
    q = q[q.GVKEY.isin(set(pd.to_numeric(s.gvkey, errors="coerce").dropna().astype(int)))].dropna(subset=["fyearq", "fqtr"])
    q["datadate"] = pd.to_datetime(q.datadate); q["rdq"] = pd.to_datetime(q.rdq, errors="coerce")
    q["own"] = q.rdq.where(q.rdq >= q.datadate).fillna(q.datadate + pd.DateOffset(months=4))
    bad, found = [], 0
    for _, r in s.iterrows():
        f = q[q.GVKEY == int(r["gvkey"])]
        me = f[f.datadate == r["q_datadate"]]
        found += int(len(me) > 0)
        if len(me) and not (me["own"] == r["q_avail"]).any():
            bad.append(("availability", r["cusip"], r["date"].date(), r["q_avail"], list(me["own"])))
        later = f[(f.datadate > r["q_datadate"]) & (f["own"] <= r["date"])]
        if len(later):
            bad.append(("a later quarter was public", r["cusip"], r["date"].date(), r["q_datadate"].date()))
    assert found >= 190, f"the attached quarter was found in the raw file for only {found} of {len(s)} rows"
    assert not bad, f"{len(bad)} problems, first: {bad[:3]}"


# ---------------------------------------------------------------- guard 4
def test_equity_volatility_excludes_the_month_end_day():
    """GUARD 4. Campbell and Taksler: '180 days preceding (not including)'. For bond-months
    whose month-end date is a trading day, eq_vol is recomputed from the daily file: sqrt(252) x the sd of the daily
    excess return (DlyRet minus the CRSP value-weighted index) over the 180 calendar days ending at the last trading day
    BEFORE the month end. The stored value must equal that, and must differ from the version ending ON the month end."""
    import build_equity_chars as be
    eq = _key(pd.read_parquet(_need("equity_chars.parquet"), columns=["cusip", "date", "eq_vol"])).dropna(subset=["eq_vol"])
    lk = _key(pd.read_parquet(_need("bond_firm_link.parquet"), columns=["cusip", "date", "permno"])).dropna(subset=["permno"])
    x = eq.merge(lk, on=["cusip", "date"]).drop_duplicates(["permno", "date"])
    x = x[(x.date >= "2005-01-01") & (x.date <= "2019-12-31") & (x.date.dt.dayofweek < 5)]   # month end on a weekday
    s = x.sample(n=8, random_state=SEED)
    need = set(s.permno.astype(int))
    keep = []
    for ch in pd.read_csv(DATA / "CRSPQuarterly UpdateStock - Version 2 Daily Stock File.csv",
                          usecols=["PERMNO", "DlyCalDt", "DlyRet"], chunksize=3_000_000):
        ch = ch[ch.PERMNO.isin(need)]
        if len(ch):
            keep.append(ch)
    dly = pd.concat(keep); dly["d"] = pd.to_datetime(dly.DlyCalDt); dly["DlyRet"] = pd.to_numeric(dly.DlyRet, errors="coerce")
    idx = pd.read_csv(DATA / "CRSP Daily Stock Market Indexes (NYSE:AMEX:NASDAQ:ARCA).csv", usecols=["dlycaldt", "vwretd"])
    idx = idx.assign(d=pd.to_datetime(idx.dlycaldt)).set_index("d")["vwretd"]
    dly["exc"] = dly.DlyRet - dly.d.map(idx)
    checked, bad = 0, []
    for _, r in s.iterrows():
        e = dly[dly.PERMNO == int(r.permno)].dropna(subset=["exc"]).drop_duplicates("d").set_index("d")["exc"].sort_index()
        if r.date not in e.index:
            continue                                   # the month end was a holiday for this stock
        prev = e[e.index < r.date].index.max()
        excl = e[(e.index > prev - pd.Timedelta(days=be.VOL_DAYS)) & (e.index <= prev)]
        incl = e[(e.index > r.date - pd.Timedelta(days=be.VOL_DAYS)) & (e.index <= r.date)]
        v_ex, v_in = np.sqrt(252) * excl.std(ddof=1), np.sqrt(252) * incl.std(ddof=1)
        checked += 1
        if not np.isclose(r.eq_vol, v_ex, rtol=1e-6):
            bad.append((r.cusip, r.date.date(), r.eq_vol, v_ex, v_in))
        elif np.isclose(r.eq_vol, v_in, rtol=1e-9):
            bad.append(("inclusive equal too: test cannot discriminate", r.cusip, r.date.date()))
    assert checked >= 4, f"only {checked} bond-months with a trading day at the month end"
    assert not bad, f"eq_vol does not equal the window ending the day before the month end: {bad[:3]}"


# ---------------------------------------------------------------- guard 5
def test_firm_link_lies_inside_the_stocks_crsp_life():
    """GUARD 5a. (a) No linked bond-month lies outside the permno's CRSP life (SecurityBegDt to
    SecurityEndDt, by month): a permno attached after delisting is a survivorship error. (b) Every bond-month that carries
    an equity value (mcap) has a CRSP row for that permno in that month (validation test t7)."""
    v = _key(pd.read_parquet(_need("bond_firm_link_validation.parquet"), columns=["cusip", "date", "permno", "t7_crsp_month_exists"]))
    v = v[v.permno.notna()]
    hd = pd.read_csv(DATA / "CRSP Stock Header Information.csv", usecols=["PERMNO", "SecurityBegDt", "SecurityEndDt"])
    hd = hd.assign(beg=pd.to_datetime(hd.SecurityBegDt, errors="coerce") + ME,
                   end=pd.to_datetime(hd.SecurityEndDt, errors="coerce") + ME).groupby("PERMNO").agg(beg=("beg", "min"), end=("end", "max"))
    m = v.merge(hd, left_on=pd.to_numeric(v.permno, errors="coerce"), right_index=True, how="left")
    known = m.beg.notna() & m.end.notna()
    out = known & ((m.date < m.beg) | (m.date > m.end))
    assert int(out.sum()) == 0, f"{int(out.sum())} linked bond-months lie outside the permno's CRSP life, first: " \
                                f"{m.loc[out, ['cusip', 'date', 'permno', 'beg', 'end']].head(3).to_dict('records')}"


def test_equity_values_only_where_crsp_has_the_month():
    """GUARD 5b. Every bond-month OF THE WINDOW (Aug 2003 to Sep 2020) that carries an equity value (mcap) has a CRSP row
    for that permno in that month. Outside the window 2 bond-months do not."""
    v = _key(pd.read_parquet(_need("bond_firm_link_validation.parquet"), columns=["cusip", "date", "permno", "t7_crsp_month_exists"]))
    v = v[v.permno.notna()]
    eq = _key(pd.read_parquet(_need("equity_chars.parquet"), columns=["cusip", "date", "mcap"])).dropna(subset=["mcap"])
    j = eq.merge(v[["cusip", "date", "t7_crsp_month_exists"]], on=["cusip", "date"], how="inner")
    j = j[j.date.between("2003-08-01", "2020-09-30")]
    bad = ~j.t7_crsp_month_exists.astype(bool)
    assert int(bad.sum()) == 0, f"{int(bad.sum())} bond-months carry an equity value with no CRSP row that month"
