"""
Oracle 2, rows 23 and 13 as Kelly and Pruitt (2022) built them, and the comparison run with the debt known at the time.
Oracle 1 does not read these columns.

Row 23, distance to default, jf_d2d. Bharath and Shumway's (2008) naive formula ('SHUMWAY_D2D' in
data/CorpBond_JF_public-1/JF2_pubdata.m line 82):
    DD = [ ln((E + F) / F) + mu - 0.5 sigma_V^2 ] / sigma_V,
    sigma_V = E / (E + F) sigma_E + F / (E + F) (0.05 + 0.25 sigma_E)
with Kelly and Pruitt's inputs as reproduced on their file (within 1 per cent of their D2D on 95.49% of firm-months,
data/_build/kp2022_d2d_musum_2026-10-17.log):
    E        the linked security's CRSP MthCap at month t (thousands of dollars; their E equals it within 1 per cent on
             95.13% of matched bond-months, data/_build/kp2022_d2d_oracle1_inputs_2026-10-17.log);
    sigma_E  the sample sd of the security's 12 monthly returns t-12..t-1 (at least 10) times sqrt(12);
    mu       the SUM of those monthly returns (not compounded);
    F        their FIXED debt, one value per firm: for a security in their file, their own F (the value they carry most
             often for that PERMNO); otherwise dlcq + 0.5 dlttq (a missing item as zero, missing only if both are) of the
             firm's last fiscal quarter with datadate up to 31 Dec 2020, in thousands (their F equals that on 76.07% of
             1,141 firms, data/_build/kp2022_F_last_2026-10-16.log). This F uses information from after the month: the
             look-ahead is kept on purpose, because Oracle 2 reproduces their construction.
jf_d2d_pit (comparison run): the same with F = dlcq + 0.5 dlttq of the latest quarter whose datadate is at least
4 months before the month (the debt known at the time).

Row 13, industry-adjusted momentum, jf_ret61ind (an approximation): JKP's ret_6_1 of the linked security minus the
equal-weighted mean of JKP's US-dollar ret_6_1 over every stock of every country in the same SIC 4-digit industry and
month (data/jkp_global_usa_2002_2020.parquet, which holds all countries). An approximation: their own number is not
reproducible from today's data vintage (rank correlation +0.958, data/_build/kp2022_ret61ind_global2_2026-10-16.log).

Link: every column here is on Oracle 2's link, data/o2_link.parquet (Kelly and Pruitt's one
permno per bond for the bonds in their file, our dated link for the others; build_o2_link.py).
Rows 7 and 9 (Oracle 2 reproduces their file): jf_ret61 is JKP's ret_6_1 of the linked security, as
their file's ret_6_1 (rank correlation 1.0000, within 1% on 88.10%; data/_build/o2_rows_vs_kp_2026-10-18.log); jf_me is the
linked SECURITY's CRSP MthCap in millions, as their me (equal on 99.99%), not the company's summed cap of Oracle 1.

Every value dated month t is the one known (to Kelly and Pruitt's construction) at the end of month t; pipeline.py lags it
one month like every other characteristic.
Run:  python3 reference_pipeline/build_o2_d2d_ind.py
Out:  data/o2_d2d_ind.parquet  (cusip, date, jf_d2d, jf_d2d_pit, jf_ret61ind, jf_ret61, jf_me)
"""
from __future__ import annotations

import glob
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = DATA / "o2_d2d_ind.parquet"
ME = pd.offsets.MonthEnd(0)
F_CUTOFF = pd.Timestamp("2020-12-31")      # their fixed F: the last quarter up to this date
LAG_TO_PUBLIC = 4                          # the debt known at the time (comparison run), JKP's months


def naive_dd(E, F, sE, mu):
    """Bharath and Shumway's naive distance to default; NaN where F <= 0 or an input is missing."""
    E = np.asarray(E, float); F = np.asarray(F, float); sE = np.asarray(sE, float); mu = np.asarray(mu, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        F = np.where(F > 0, F, np.nan)
        V = E + F
        sV = E / V * sE + F / V * (0.05 + 0.25 * sE)
        return (np.log(V / F) + mu - 0.5 * sV ** 2) / sV


def monthly_inputs(permnos: set) -> pd.DataFrame:
    files = [DATA / "CRSP Quarterly Update Stock - Version 2 Monthly Stock File .csv"] + \
            [Path(p) for p in sorted(glob.glob(str(DATA / "Monthly Stock File(extra_*).csv")))]
    m = pd.concat([pd.read_csv(f, usecols=["PERMNO", "MthCalDt", "MthCap", "MthRet"]) for f in files], ignore_index=True)
    m = m[m.PERMNO.isin(permnos)].copy()
    m["MthRet"] = pd.to_numeric(m.MthRet, errors="coerce"); m["MthCap"] = pd.to_numeric(m.MthCap, errors="coerce")
    m["date"] = (pd.to_datetime(m.MthCalDt, errors="coerce") + ME).dt.normalize()
    m = m.dropna(subset=["date"]).drop_duplicates(["PERMNO", "date"]).sort_values(["PERMNO", "date"])
    # a complete monthly grid per security, so the 12-month windows are calendar months
    m["mi"] = m.date.dt.year * 12 + m.date.dt.month
    r = m.groupby("PERMNO").mi.agg(["min", "max"])
    g = pd.DataFrame({"PERMNO": np.repeat(r.index.to_numpy(), (r["max"] - r["min"] + 1).to_numpy()),
                      "mi": np.concatenate([np.arange(a, b + 1) for a, b in zip(r["min"], r["max"])])})
    g = g.merge(m[["PERMNO", "mi", "MthCap", "MthRet"]], on=["PERMNO", "mi"], how="left")
    G = g.groupby("PERMNO").MthRet
    g["sE"] = G.transform(lambda s: s.rolling(12, min_periods=10).std(ddof=1).shift(1)) * np.sqrt(12)
    g["mu"] = G.transform(lambda s: s.rolling(12, min_periods=10).sum().shift(1))
    return g[["PERMNO", "mi", "MthCap", "sE", "mu"]]


def debt_tables(gvkeys: set) -> tuple[pd.DataFrame, pd.DataFrame]:
    q = pd.read_csv(DATA / "CRSP:Compustat Merged Database - Fundamentals Quarterly(vol2).csv",
                    usecols=["GVKEY", "datadate", "dlcq", "dlttq"])
    q = q[q.GVKEY.isin(gvkeys)].copy()
    q["datadate"] = pd.to_datetime(q.datadate, errors="coerce")
    q = q.dropna(subset=["datadate"])
    q = q[q[["dlcq", "dlttq"]].notna().any(axis=1)]
    q = q.sort_values(["GVKEY", "datadate"]).drop_duplicates(["GVKEY", "datadate"], keep="last")
    q["debt"] = (q.dlcq.fillna(0) + 0.5 * q.dlttq.fillna(0)) * 1000.0          # millions -> thousands, as E
    fixed = q[q.datadate <= F_CUTOFF].groupby("GVKEY").debt.last().rename("F_rule")
    q["avail_mi"] = q.datadate.dt.year * 12 + q.datadate.dt.month + LAG_TO_PUBLIC
    return fixed.reset_index(), q[["GVKEY", "avail_mi", "debt"]]


def their_F() -> pd.DataFrame:
    k = pd.read_csv(DATA / "kp2022_public/corp_jkp_mergedv2.csv", usecols=["PERMNO_permno", "F"]).dropna()
    k = k[k.F > 0]
    mode = k.groupby("PERMNO_permno").F.agg(lambda s: s.value_counts().index[0])
    return mode.rename("F_theirs").reset_index().rename(columns={"PERMNO_permno": "PERMNO"})


def industry_momentum() -> pd.DataFrame:
    # The present-SIC filter is row 13's (the industry needs a SIC); row 7 copies every stock-month with a ret_6_1.
    t = ds.dataset(DATA / "jkp_global_usa_2002_2020.parquet").to_table(
        columns=["eom", "sic", "ret_6_1", "permno"], filter=ds.field("ret_6_1").is_valid())
    j = pd.DataFrame({"mi": (pd.to_datetime(t.column("eom").to_pandas()).dt.year * 12
                             + pd.to_datetime(t.column("eom").to_pandas()).dt.month).astype("int32"),
                      "sic": t.column("sic").to_pandas(),
                      "ret_6_1": t.column("ret_6_1").to_pandas().astype("float64"),
                      "PERMNO": t.column("permno").to_pandas()})
    del t
    js = j.dropna(subset=["sic"]).copy()
    js["sic"] = js["sic"].astype("int32")
    mean = js.groupby(["sic", "mi"]).ret_6_1.mean().rename("ind_mean")
    us = js.dropna(subset=["PERMNO"]).copy()
    us["PERMNO"] = us.PERMNO.astype("int64")
    us = us.drop_duplicates(["PERMNO", "mi"]).merge(mean, left_on=["sic", "mi"], right_index=True, how="left")
    us["jf_ret61ind"] = us.ret_6_1 - us.ind_mean
    a7 = j.dropna(subset=["PERMNO"]).copy()
    a7["PERMNO"] = a7.PERMNO.astype("int64")
    a7 = a7.drop_duplicates(["PERMNO", "mi"])
    a7["jf_ret61"] = a7.ret_6_1                              # row 7: their ret_6_1
    return a7[["PERMNO", "mi", "jf_ret61"]].merge(us[["PERMNO", "mi", "jf_ret61ind"]], on=["PERMNO", "mi"], how="left")


def main() -> None:
    lk = pd.read_parquet(DATA / "o2_link.parquet", columns=["cusip", "date", "permno", "gvkey"])   # Kelly and Pruitt's link
    lk["cusip"] = lk.cusip.astype("string").str.strip().str.upper()
    lk["date"] = (pd.to_datetime(lk.date) + ME).dt.normalize()
    lk["PERMNO"] = pd.to_numeric(lk.permno, errors="coerce"); lk["GVKEY"] = pd.to_numeric(lk.gvkey, errors="coerce")
    lk["mi"] = lk.date.dt.year * 12 + lk.date.dt.month
    assert not lk.duplicated(["cusip", "date"]).any()
    n0 = len(lk)
    x = lk.dropna(subset=["PERMNO"]).astype({"PERMNO": "int64"})
    mon = monthly_inputs(set(x.PERMNO))
    x = x.merge(mon, on=["PERMNO", "mi"], how="left")
    fixed, pit = debt_tables(set(x.GVKEY.dropna().astype("int64")))
    th = their_F()
    x = x.merge(th, on="PERMNO", how="left")
    x = x.merge(fixed.astype({"GVKEY": "float64"}), on="GVKEY", how="left")
    x["F_fixed"] = x.F_theirs.where(x.F_theirs.notna(), x.F_rule)
    xs = x.dropna(subset=["GVKEY"]).astype({"GVKEY": "int64", "mi": "int64"}).sort_values("mi")
    pit = pit.astype({"GVKEY": "int64", "avail_mi": "int64"}).sort_values("avail_mi")
    xs = pd.merge_asof(xs, pit, left_on="mi", right_on="avail_mi", by="GVKEY", direction="backward")
    x = x.merge(xs[["cusip", "date", "debt"]], on=["cusip", "date"], how="left")
    x["jf_d2d"] = naive_dd(x.MthCap, x.F_fixed, x.sE, x.mu)
    x["jf_d2d_pit"] = naive_dd(x.MthCap, x.debt, x.sE, x.mu)
    x["jf_me"] = x.MthCap.where(x.MthCap > 0) / 1000.0        # row 9: the linked security's cap, in millions
    ind = industry_momentum()
    x = x.merge(ind, on=["PERMNO", "mi"], how="left")
    _oc = ["jf_d2d", "jf_d2d_pit", "jf_ret61ind", "jf_ret61", "jf_me"]
    out = lk[["cusip", "date"]].merge(x[["cusip", "date"] + _oc], on=["cusip", "date"], how="left")
    for c in _oc:
        out[c] = out[c].replace([np.inf, -np.inf], np.nan).astype("float64")
    assert len(out) == n0 and not out.duplicated(["cusip", "date"]).any()
    out.to_parquet(OUT, index=False, compression="zstd")
    w = out[(out.date >= "2003-08-01") & (out.date <= "2020-09-30")]
    src = x[(x.date >= "2003-08-01") & (x.date <= "2020-09-30")]
    print(f"wrote {OUT}: {len(out):,} bond-months; window bond-months with a value: "
          + ", ".join(f"{c} {100 * w[c].notna().mean():.2f}%" for c in _oc))
    print(f"  fixed F from their file on {100 * src.F_theirs.notna().mean():.2f}% of window bond-months, from the "
          f"last-quarter-up-to-Dec-2020 rule on {100 * (src.F_theirs.isna() & src.F_rule.notna()).mean():.2f}%")


if __name__ == "__main__":
    main()
