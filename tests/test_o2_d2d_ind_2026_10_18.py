"""Oracle 2's fixed-F distance to default, its approximate industry momentum and the debt-known-at-the-time comparison:
reference_pipeline/build_o2_d2d_ind.py.
  1. naive_dd is Bharath and Shumway's naive formula, NaN where F <= 0;
  2. jf_d2d reproduces Kelly and Pruitt's D2D within 1 per cent on at least 90 per cent of the bond-months both have
     (measured 92.74%, data/_build/o2_d2d_check_2026-10-18.log) and the debt-known-at-the-time version does not;
  3. jf_d2d_pit uses only quarters dated at least 4 months before the month: recomputed from the raw CCM file on 150 bond-months;
  4. jf_ret61ind is JKP's ret_6_1 minus the all-country equal-weighted SIC 4-digit mean, recomputed on one month;
  5. pipeline.py wires them into Oracle 2 only."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
sys.path.insert(0, str(ROOT / "reference_pipeline"))
import build_o2_d2d_ind as B  # noqa: E402

ME = pd.offsets.MonthEnd(0)


def test_naive_formula():
    E, F, sE, mu = 1000.0, 400.0, 0.3, 0.05
    sV = E / (E + F) * sE + F / (E + F) * (0.05 + 0.25 * sE)
    dd = (np.log((E + F) / F) + mu - 0.5 * sV ** 2) / sV
    assert np.isclose(B.naive_dd([E], [F], [sE], [mu])[0], dd, rtol=1e-12)
    assert np.isnan(B.naive_dd([E], [0.0], [sE], [mu])[0]) and np.isnan(B.naive_dd([E], [-1.0], [sE], [mu])[0])


@pytest.fixture(scope="module")
def built():
    if not (DATA / "o2_d2d_ind.parquet").exists():
        pytest.skip("data/o2_d2d_ind.parquet not built")
    o = pd.read_parquet(DATA / "o2_d2d_ind.parquet")
    o["cusip"] = o.cusip.astype(str); o["date"] = pd.to_datetime(o.date)
    return o


def test_reproduces_their_d2d(built):
    k = pd.read_csv(DATA / "kp2022_public/corp_jkp_mergedv2.csv", usecols=["dates", "cusip", "D2D"]).dropna()
    k["date"] = (pd.to_datetime((k.dates * 100 + 1).astype(str)) + ME).dt.normalize()
    k["cusip"] = k.cusip.astype(str).str.strip().str.upper()
    m = k.drop_duplicates(["cusip", "date"]).merge(built, on=["cusip", "date"])
    for col, lo, hi in (("jf_d2d", 0.90, 1.0), ("jf_d2d_pit", 0.0, 0.5)):
        s = m.dropna(subset=[col]); s = s[s.D2D.abs() > 0]
        share = ((s[col] - s.D2D).abs() / s.D2D.abs() < 0.01).mean()
        assert len(s) > 300_000 and lo <= share <= hi, (col, len(s), share)


def test_debt_known_at_the_time_is_never_later(built):
    # build_o2_d2d_ind.py reads Oracle 2's link, so the recomputation does too
    lk = pd.read_parquet(DATA / "o2_link.parquet", columns=["cusip", "date", "permno", "gvkey"])
    lk["cusip"] = lk.cusip.astype(str).str.strip().str.upper(); lk["date"] = (pd.to_datetime(lk.date) + ME).dt.normalize()
    x = built.dropna(subset=["jf_d2d_pit"]).merge(lk, on=["cusip", "date"]).sample(150, random_state=1)
    q = pd.read_csv(DATA / "CRSP:Compustat Merged Database - Fundamentals Quarterly(vol2).csv", usecols=["GVKEY", "datadate", "dlcq", "dlttq"])
    q = q[q.GVKEY.isin(set(pd.to_numeric(x.gvkey).astype(int)))].copy()
    q["datadate"] = pd.to_datetime(q.datadate, errors="coerce")
    q = q.dropna(subset=["datadate"]); q = q[q[["dlcq", "dlttq"]].notna().any(axis=1)]
    q = q.sort_values(["GVKEY", "datadate"]).drop_duplicates(["GVKEY", "datadate"], keep="last")
    mon = B.monthly_inputs(set(pd.to_numeric(x.permno).astype(int)))
    checked = 0
    for _, r in x.iterrows():
        mi = r.date.year * 12 + r.date.month
        g = q[(q.GVKEY == int(r.gvkey)) & (q.datadate.dt.year * 12 + q.datadate.dt.month + 4 <= mi)]
        if g.empty:
            continue
        F = (g.dlcq.fillna(0).iloc[-1] + 0.5 * g.dlttq.fillna(0).iloc[-1]) * 1000.0
        mm = mon[(mon.PERMNO == int(r.permno)) & (mon.mi == mi)].iloc[0]
        dd = B.naive_dd([mm.MthCap], [F], [mm.sE], [mm.mu])[0]
        assert np.isclose(dd, r.jf_d2d_pit, rtol=1e-9), (r.cusip, r.date)
        checked += 1
    assert checked >= 140


def test_industry_momentum_one_month(built):
    import pyarrow.dataset as ds
    month = pd.Timestamp("2014-05-31")
    t = ds.dataset(DATA / "jkp_global_usa_2002_2020.parquet").to_table(columns=["eom", "sic", "ret_6_1", "permno"],
                                                                        filter=ds.field("sic").is_valid() & ds.field("ret_6_1").is_valid())
    j = t.to_pandas(); j["eom"] = pd.to_datetime(j.eom)
    j = j[(j.eom.dt.year == month.year) & (j.eom.dt.month == month.month)]
    mean = j.groupby("sic").ret_6_1.mean()
    us = j.dropna(subset=["permno"]).drop_duplicates("permno").set_index("permno")
    lk = pd.read_parquet(DATA / "o2_link.parquet", columns=["cusip", "date", "permno"])
    lk["cusip"] = lk.cusip.astype(str).str.strip().str.upper(); lk["date"] = (pd.to_datetime(lk.date) + ME).dt.normalize()
    x = built[built.date == month].merge(lk, on=["cusip", "date"]).dropna(subset=["jf_ret61ind", "permno"])
    assert len(x) > 1000
    want = [us.loc[p, "ret_6_1"] - mean.loc[us.loc[p, "sic"]] for p in x.permno.astype(int)]
    assert np.allclose(x.jf_ret61ind.to_numpy(float), np.array(want, float), atol=1e-10)


def test_pipeline_wires_oracle_2_only():
    src = (ROOT / "reference_pipeline/pipeline.py").read_text()
    assert 'if firm_constructions == "jkp" and kp2022_constructions != "none":' in src
    assert '_subs["d2d"] = ("o2_d2d_ind.parquet", "jf_d2d" if o2_d2d == "fixed" else "jf_d2d_pit")' in src
    assert '_subs["mom6_ind"] = ("o2_d2d_ind.parquet", "jf_ret61ind")' in src
    row14 = (ROOT / "reference_pipeline/build_o2_row14.py").read_text()
    assert 'norm.cdf(-m["jf_d2d"]' in row14
