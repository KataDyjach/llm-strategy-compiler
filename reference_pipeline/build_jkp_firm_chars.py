"""
JF: Kelly and Pruitt's (2022) firm columns for Oracle 2. Jensen, Kelly and Pedersen's (JKP) formulas and timing, from the JKP code
in data/jkp_data/Code - Data/ (line numbers below), on the Compustat items downloaded for this purpose
(data/jkp_items_annual_2026-10-13.csv, data/jkp_items_quarterly_2026-10-13.csv) and our CRSP files.

Rows of KPP's table built here (Oracle 2 only; the primary keeps KPP's words):
  row 4  Book-to-price          jf_bp       be_me    = be_x / me                       accounting_chars.sas l.1137
  row 5  Debt-to-EBITDA          jf_dte      debt_x / ebitda_x                         (Kelly and Pruitt's debt_ebitda)
  row 8  Earnings-to-price       jf_ep       ni_me    = ni_x / me                       l.1137
  row 10 Equity volatility       jf_eq_vol   rvol_21d = sd of daily returns in the month, at least 15, fewer than 10
                                             zero returns                              market_chars.sas l.536-549
  row 15 Book leverage           jf_bk_lev   at_be    = at_x / be_x                     l.985
  row 16 Market leverage         jf_mkt_lev  at_me    = at_x / me                       l.1137
  row 19 Operating leverage      jf_op_lev   sale_x / ebitda_x - 1                     (Kelly and Pruitt's oper_lvg)
  row 20 Profitability           jf_prof     gp_at    = gp_x / at_x                     l.720
  row 21 Profitability change    jf_prof_chg gp_at minus gp_at 60 months earlier, at_x > 0  char_macros.sas l.349-356
  row 11 Firm total debt      jf_firm_debt debt_x  = dltt + dlc                       (Kelly and Pruitt's totaldebt)
  row 17 Turnover volatility  jf_turn_vol sd (ddof 1) of monthly sales_at = sale_x / at_x over 73 consecutive months,
                                         all present (Kelly and Pruitt's turn_vol)
Helper items: accounting_chars.sas lines 168-243 (sale_x, gp_x, opex_x, ebitda_x, ebit_x, pi_x, xido_x, ni_x, debt_x,
pstk_x, seq_x, at_x, txditc_x, be_x; at, sale, revt negative set missing; be_x <= 0 set missing).
Annual rows: INDL, STD, C (JKP's screens); one row per (gvkey, datadate), the last fiscal-year-end month (fyr) kept as
JKP do (l.539-540). Quarterly rows: year-to-date items turned into quarters where the quarterly item is missing, then
the flows summed over four consecutive fiscal quarters, with the fourth quarter's year-to-date value where the sum is
missing (l.476-513); balance-sheet items as reported. JKP's QUARTERIZE macro is not in data/jkp_data; the
year-to-date difference within a fiscal year is the standard reading (not checked against their macro).
Currency: every item converted to US dollars at the month of its datadate (convert_to_usd=1, main.sas l.91;
accounting_chars.sas l.425-458), with Compustat's monthly rates (data/Compustat Exchange Rates Monthly(CAD USD GBP).csv,
the table the primary builder uses).
Timing: a record is usable from the end of the month 4 months after its datadate to the earlier of the month before the
next record's start and 18 months after its datadate (lag_to_public=4, max_data_lag=18, main.sas l.92-93;
accounting_chars.sas l.1071-1075); a quarterly characteristic replaces the annual one when its datadate is later or the
annual one is missing (combine_ann_qtr_chars, l.1220-1244).
Market equity: CRSP market cap of the linked security at month t, in millions (Kelly and Pruitt's me equals the linked
security's market cap on 99.99 per cent of their firm-months; data/_build/kp2022_jkp_firm_rebuild_2026-10-12.log).
Daily returns: no daily risk-free rate is on disk, so rvol uses the raw daily return (JKP use the excess return; within a
month the two differ only by the day-to-day change of the risk-free rate).

Link: --link ours (default) puts the firm columns on our dated link (data/bond_firm_link.parquet)
for the JF comparison runs; --link o2 puts them on Oracle 2's link (data/o2_link.parquet: Kelly and Pruitt's one permno per
bond) into data/jkp_firm_chars_o2link.parquet, columns jf_*_o2l, which Oracle 2 reads. Only the bonds stage depends on the link.

Stages (each well under three minutes): python3 reference_pipeline/build_jkp_firm_chars.py --stage acc|rvol|bonds|all [--link ours|o2]
Out: data/_build/jf_acc_stage.parquet, data/_build/jf_rvol_stage.parquet, data/jkp_firm_chars.parquet (cusip, date,
jf_*). The value dated month t is the one usable at the end of month t; pipeline.py lags it one month like every other
characteristic.
"""
from __future__ import annotations

import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
BUILD = DATA / "_build"
ANN = DATA / "jkp_items_annual_2026-10-13.csv"
QTR = DATA / "jkp_items_quarterly_2026-10-13.csv"
FX = DATA / "Compustat Exchange Rates Monthly(CAD USD GBP).csv"
LAG_TO_PUBLIC, MAX_DATA_LAG = 4, 18          # main.sas lines 92-93
JF_COLS = ["jf_bp", "jf_dte", "jf_ep", "jf_eq_vol", "jf_bk_lev", "jf_mkt_lev", "jf_op_lev", "jf_prof", "jf_prof_chg",
           "jf_firm_debt", "jf_turn_vol"] # the last two: Kelly and Pruitt's totaldebt and turn_vol
TURN_VOL_MONTHS = 73   # Kelly and Pruitt's turn_vol: sd of monthly sales_at over 73 months, exact on their own sales_at
ME = pd.offsets.MonthEnd(0)

A_ITEMS = ["sale", "revt", "gp", "cogs", "xopr", "xsga", "ebitda", "oibdp", "ebit", "oiadp", "dp", "pi", "xint", "spi",
           "nopi", "xido", "xi", "do", "ib", "ni", "txt", "mii", "dltt", "dlc", "pstkrv", "pstkl", "pstk", "seq", "ceq",
           "at", "lt", "lct", "lo", "txditc", "txdb", "itcb"]
Q_FLOWS = ["sale", "revt", "cogs", "xopr", "xsga", "oibdp", "oiadp", "dp", "pi", "xint", "spi", "nopi", "xido", "xi",
           "ib", "ni", "txt", "mii"]                       # l.501-504 (the ones the helpers need)
Q_STOCKS = ["seq", "ceq", "pstk", "at", "lt", "lct", "lo", "txditc", "txdb", "dltt", "dlc"]   # l.516-518


def coalesce(*xs):
    out = xs[0].copy()
    for x in xs[1:]:
        out = out.where(out.notna(), x)
    return out


def ssum(*xs):
    """SAS sum(): missing only when every argument is missing."""
    s = sum(x.fillna(0) for x in xs)
    return s.where(np.logical_or.reduce([x.notna().to_numpy() for x in xs]))


def col(d, c):
    return d[c] if c in d.columns else pd.Series(np.nan, index=d.index)


def helpers(d: pd.DataFrame) -> pd.DataFrame:
    """accounting_chars.sas lines 168-243, the items the nine characteristics need."""
    for c in ("at", "sale", "revt"):
        if c in d.columns:
            d.loc[d[c] < 0, c] = np.nan
    g = lambda c: col(d, c)
    o = pd.DataFrame(index=d.index)
    o["sale_x"] = coalesce(g("sale"), g("revt"))
    o["gp_x"] = coalesce(g("gp"), o.sale_x - g("cogs"))
    opex_x = coalesce(g("xopr"), g("cogs") + g("xsga"))
    o["ebitda_x"] = coalesce(g("ebitda"), g("oibdp"), o.sale_x - opex_x, o.gp_x - g("xsga"))
    ebit_x = coalesce(g("ebit"), g("oiadp"), o.ebitda_x - g("dp"))
    pi_x = coalesce(g("pi"), ebit_x - g("xint") + g("spi").fillna(0) + g("nopi").fillna(0))
    xido_x = coalesce(g("xido"), g("xi") + g("do").fillna(0))
    o["ni_x"] = coalesce(g("ib"), g("ni") - xido_x, pi_x - g("txt") - g("mii").fillna(0))
    o["debt_x"] = ssum(g("dltt"), g("dlc"))
    pstk_x = coalesce(g("pstkrv"), g("pstkl"), g("pstk"))
    seq_x = coalesce(g("seq"), g("ceq") + pstk_x.fillna(0), g("at") - g("lt"))
    o["at_x"] = coalesce(g("at"), seq_x + g("dltt") + g("lct").fillna(0) + g("lo").fillna(0) + g("txditc").fillna(0))
    txditc_x = coalesce(g("txditc"), ssum(g("txdb"), g("itcb")))
    be = seq_x + txditc_x.fillna(0) - pstk_x.fillna(0)
    o["be_x"] = be.where(be > 0)                            # l.240-244
    return o


def fx_usd() -> pd.DataFrame:
    x = pd.read_csv(FX, usecols=["datadate", "tocurm", "fromcurm", "exratm"])
    x = x[x["fromcurm"].eq("GBP")]
    x["mo"] = pd.to_datetime(x["datadate"]) + ME
    w = x.pivot_table(index="mo", columns="tocurm", values="exratm", aggfunc="first")
    out = pd.DataFrame({c: w["USD"] / w[c] for c in w.columns})
    out["USD"] = 1.0
    return out


def to_usd(d, items, cur_col, fx):
    m = (pd.to_datetime(d["datadate"]) + ME)
    rate = pd.Series(np.nan, index=d.index)
    for cur in d[cur_col].dropna().unique():
        sel = d[cur_col].eq(cur)
        if cur in fx.columns:
            rate[sel] = fx[cur].reindex(m[sel]).to_numpy()
    print(f"    currencies {d[cur_col].value_counts().to_dict()}; rate missing on {int(rate.isna().sum()):,} rows")
    for c in items:
        if c in d.columns:
            d[c] = d[c] * rate
    return d


def annual(fx):
    use = ["gvkey", "datadate", "fyr", "indfmt", "datafmt", "consol", "curcd"] + A_ITEMS
    a = pd.read_csv(ANN, usecols=lambda c: c in use, low_memory=False)
    n0 = len(a)
    a = a[a.indfmt.eq("INDL") & a.datafmt.eq("STD") & a.consol.eq("C")].copy()
    a["datadate"] = pd.to_datetime(a["datadate"]) + ME
    a = a.sort_values(["gvkey", "datadate", "fyr"]).drop_duplicates(["gvkey", "datadate"], keep="last")
    print(f"  annual: {n0:,} rows, INDL/STD/C one per (gvkey, datadate): {len(a):,}")
    a = to_usd(a, A_ITEMS, "curcd", fx)
    return pd.concat([a[["gvkey", "datadate"]], helpers(a)], axis=1)


def quarterly(fx):
    yv = [c + "y" for c in Q_FLOWS]
    use = (["gvkey", "datadate", "fyr", "fyearq", "fqtr", "curcdq", "indfmt", "datafmt", "consol"]
           + [c + "q" for c in Q_FLOWS + Q_STOCKS] + yv)
    q = pd.read_csv(QTR, usecols=lambda c: c in use, low_memory=False)
    n0 = len(q)
    q = q[q.indfmt.eq("INDL") & q.datafmt.eq("STD") & q.consol.eq("C")].dropna(subset=["fyearq", "fqtr"]).copy()
    q["datadate"] = pd.to_datetime(q["datadate"]) + ME
    q = q.sort_values(["gvkey", "fyr", "fyearq", "fqtr"]).drop_duplicates(["gvkey", "fyr", "fyearq", "fqtr"], keep="last")
    q = to_usd(q, [c + "q" for c in Q_FLOWS + Q_STOCKS] + yv, "curcdq", fx)
    g = q.groupby(["gvkey", "fyr", "fyearq"], sort=False)
    prev_q = g["fqtr"].shift(1)
    # year-to-date to quarter where the quarterly item is missing (the QUARTERIZE step, l.474 and l.484-490)
    for c in Q_FLOWS:
        y = q[c + "y"]
        yq = np.where(q["fqtr"].eq(1), y, np.where(prev_q.eq(q["fqtr"] - 1), y - g[c + "y"].shift(1), np.nan))
        q[c + "q"] = q[c + "q"].where(q[c + "q"].notna(), yq)
    # four-quarter sums (l.476, l.505-514)
    h = q.groupby("gvkey", sort=False)
    ok = (h["gvkey"].shift(3).eq(q["gvkey"]) & h["fyr"].shift(3).eq(q["fyr"]) & h["curcdq"].shift(3).eq(q["curcdq"])
          & (q["fqtr"] + h["fqtr"].shift(1) + h["fqtr"].shift(2) + h["fqtr"].shift(3)).eq(10))
    out = pd.DataFrame({"gvkey": q["gvkey"], "datadate": q["datadate"], "fyr": q["fyr"]})
    for c in Q_FLOWS:
        s = q[c + "q"] + h[c + "q"].shift(1) + h[c + "q"].shift(2) + h[c + "q"].shift(3)
        s = s.where(ok)
        s = s.where(s.notna() | ~q["fqtr"].eq(4), q[c + "y"])          # l.512-513
        out[c] = s
    for c in Q_STOCKS:
        out[c] = q[c + "q"]
    # one row per (gvkey, datadate), the last fyr (l.539-540)
    out = out.sort_values(["gvkey", "datadate", "fyr"]).drop_duplicates(["gvkey", "datadate"], keep="last")
    print(f"  quarterly: {n0:,} rows, one per (gvkey, datadate): {len(out):,}")
    return pd.concat([out[["gvkey", "datadate"]], helpers(out)], axis=1)


def expand(rec: pd.DataFrame) -> pd.DataFrame:
    """Each record from datadate + 4 months to min(next record's start - 1 month, datadate + 18 months), monthly."""
    r = rec.sort_values(["gvkey", "datadate"]).copy()
    r["start"] = r["datadate"] + pd.offsets.MonthEnd(LAG_TO_PUBLIC)
    nxt = r.groupby("gvkey")["start"].shift(-1)
    cap = r["datadate"] + pd.offsets.MonthEnd(MAX_DATA_LAG)
    r["end"] = np.minimum(cap, (nxt - pd.offsets.MonthEnd(1)).fillna(cap))
    r = r[r["end"] >= r["start"]]
    n = ((r["end"].dt.year - r["start"].dt.year) * 12 + r["end"].dt.month - r["start"].dt.month + 1).to_numpy()
    rep = r.loc[r.index.repeat(n)].copy()
    k = np.concatenate([np.arange(m) for m in n])
    rep["public_date"] = (rep["start"].values.astype("datetime64[M]") + k.astype("timedelta64[M]")).astype("datetime64[ns]")
    rep["public_date"] = rep["public_date"] + ME
    return rep.drop(columns=["start", "end"])


def chars_from(rec: pd.DataFrame) -> pd.DataFrame:
    """The ratios not involving market equity, on the record itself, then expanded to months."""
    o = rec[["gvkey", "datadate", "at_x", "be_x", "ni_x"]].copy()
    o["jf_dte"] = rec["debt_x"] / rec["ebitda_x"]
    o["jf_bk_lev"] = rec["at_x"] / rec["be_x"]
    o["jf_op_lev"] = rec["sale_x"] / rec["ebitda_x"] - 1
    o["jf_prof"] = rec["gp_x"] / rec["at_x"].where(rec["at_x"] > 0)
    o["jf_firm_debt"] = rec["debt_x"]                                  # row 11, Kelly and Pruitt's totaldebt
    o["sales_at"] = rec["sale_x"] / rec["at_x"].where(rec["at_x"] > 0)   # JKP's sales_at, the input of row 17
    # change over 60 months: the record dated exactly 60 months earlier (char_macros.sas l.349-356)
    past = o[["gvkey", "datadate", "jf_prof"]].copy()
    past["datadate"] = past["datadate"] + pd.offsets.MonthEnd(60)
    o = o.merge(past.rename(columns={"jf_prof": "_p60"}), on=["gvkey", "datadate"], how="left")
    o["jf_prof_chg"] = o["jf_prof"] - o["_p60"]
    return expand(o.drop(columns=["_p60"]))


def stage_acc():
    fx = fx_usd()
    print("JF accounting stage")
    a, q = chars_from(annual(fx)), chars_from(quarterly(fx))
    keys = ["gvkey", "public_date"]
    m = a.merge(q, on=keys, how="outer", suffixes=("", "_q"))
    use_q = m["datadate"].isna() | (m["datadate_q"].notna() & (m["datadate_q"] > m["datadate"]))
    vals = ["at_x", "be_x", "ni_x", "jf_dte", "jf_bk_lev", "jf_op_lev", "jf_prof", "jf_prof_chg", "jf_firm_debt", "sales_at"]
    for c in vals:      # l.1220-1244: per characteristic, the quarterly value when the annual one is missing or older
        m[c] = m[c].where(~(m[c].isna() | (m[f"{c}_q"].notna() & (m["datadate_q"] > m["datadate"]))), m[f"{c}_q"])
    m = m[keys + vals].rename(columns={"public_date": "date"})
    # row 17 (Kelly and Pruitt's turn_vol): on a complete monthly grid per firm, so a missing month breaks the 73-month window
    m = m.sort_values(["gvkey", "date"]).drop_duplicates(["gvkey", "date"], keep="last")
    _mi = m["date"].dt.year * 12 + m["date"].dt.month
    _r = _mi.groupby(m["gvkey"]).agg(["min", "max"])
    _g = pd.DataFrame({"gvkey": np.repeat(_r.index.to_numpy(), (_r["max"] - _r["min"] + 1).to_numpy()),
                       "mi": np.concatenate([np.arange(a, b + 1) for a, b in zip(_r["min"], _r["max"])])})
    _g = _g.merge(m[["gvkey", "sales_at"]].assign(mi=_mi.to_numpy()), on=["gvkey", "mi"], how="left")
    _g["jf_turn_vol"] = _g.groupby("gvkey")["sales_at"].transform(
        lambda s: s.rolling(TURN_VOL_MONTHS, min_periods=TURN_VOL_MONTHS).std(ddof=1))
    m = m.assign(mi=_mi.to_numpy()).merge(_g[["gvkey", "mi", "jf_turn_vol"]], on=["gvkey", "mi"], how="left").drop(columns=["mi"])
    m.to_parquet(BUILD / "jf_acc_stage.parquet", index=False)
    print(f"  wrote data/_build/jf_acc_stage.parquet: {len(m):,} firm-months, {m.gvkey.nunique():,} gvkeys; "
          f"quarterly used where more recent on {100 * use_q.mean():.1f}% of rows")


def stage_rvol():
    print("JF daily volatility stage (rvol_21d)")
    files = [DATA / "CRSPQuarterly UpdateStock - Version 2 Daily Stock File.csv"] + \
            [Path(p) for p in sorted(glob.glob(str(DATA / "Daily Stock File(extra_*).csv")))]
    # The extra files repeat some (PERMNO, day) rows of the main file (identical returns). A repeated day is counted once,
    # as Oracle 1 counts it (build_equity_chars.py). Only the PERMNOs either link names are read (the stage's only reader, stage_bonds, merges on them).
    need = set()
    for lf in ("bond_firm_link.parquet", "o2_link.parquet"):
        need |= set(pd.to_numeric(pd.read_parquet(DATA / lf, columns=["permno"])["permno"], errors="coerce").dropna().astype("int64"))
    keep = []
    for f in files:
        for ch in pd.read_csv(f, usecols=["PERMNO", "DlyCalDt", "DlyRet"], chunksize=5_000_000):
            ch = ch[ch["PERMNO"].isin(need)].copy()
            ch["DlyRet"] = pd.to_numeric(ch["DlyRet"], errors="coerce")
            ch = ch.dropna(subset=["DlyRet"])
            ch["day"] = pd.to_datetime(ch["DlyCalDt"])
            keep.append(ch[["PERMNO", "day", "DlyRet"]])
    d = pd.concat(keep, ignore_index=True)
    n_all = len(d)
    d = d.drop_duplicates(["PERMNO", "day"])
    print(f"  daily rows of the linked PERMNOs {n_all:,}; a repeated (PERMNO, day) counted once: {n_all - len(d):,} rows dropped")
    d["date"] = d["day"] + ME
    d["zero"] = d["DlyRet"].eq(0)
    d["r2"] = d["DlyRet"] ** 2
    g = d.groupby(["PERMNO", "date"]).agg(n=("DlyRet", "count"), s=("DlyRet", "sum"), s2=("r2", "sum"), z=("zero", "sum"))
    var = (g["s2"] - g["s"] ** 2 / g["n"]) / (g["n"] - 1)
    g["jf_eq_vol"] = np.sqrt(var.clip(lower=0)).where((g["n"] >= 15) & (g["z"] < 10))
    out = g[["jf_eq_vol"]].reset_index().rename(columns={"PERMNO": "permno"})
    out.to_parquet(BUILD / "jf_rvol_stage.parquet", index=False)
    print(f"  wrote data/_build/jf_rvol_stage.parquet: {len(out):,} stock-months, present {out.jf_eq_vol.notna().mean():.1%}")


def stage_bonds(link_kind: str = "ours"):
    print(f"JF bond-month stage, link {link_kind}")
    assert link_kind in ("ours", "o2"), link_kind
    lf = DATA / ("bond_firm_link.parquet" if link_kind == "ours" else "o2_link.parquet")
    link = pd.read_parquet(lf, columns=["cusip", "date", "permno", "gvkey"])
    link["cusip"] = link["cusip"].astype("string").str.strip().str.upper()
    link["date"] = pd.to_datetime(link["date"]) + ME
    acc = pd.read_parquet(BUILD / "jf_acc_stage.parquet")
    rv = pd.read_parquet(BUILD / "jf_rvol_stage.parquet")
    files = [DATA / "CRSP Quarterly Update Stock - Version 2 Monthly Stock File .csv"] + \
            [Path(p) for p in sorted(glob.glob(str(DATA / "Monthly Stock File(extra_*).csv")))]
    cr = pd.concat([pd.read_csv(f, usecols=["PERMNO", "MthCalDt", "MthCap"]) for f in files]).dropna()
    cr["date"] = pd.to_datetime(cr["MthCalDt"]) + ME
    cr = cr.drop_duplicates(["PERMNO", "date"]).rename(columns={"PERMNO": "permno"})
    cr["me"] = (cr["MthCap"] / 1000.0).where(cr["MthCap"] > 0)
    x = link.copy()
    x["gvkey"] = pd.to_numeric(x["gvkey"], errors="coerce")
    x["permno"] = pd.to_numeric(x["permno"], errors="coerce")
    acc["gvkey"] = pd.to_numeric(acc["gvkey"], errors="coerce")
    x = x.merge(acc, on=["gvkey", "date"], how="left").merge(cr[["permno", "date", "me"]], on=["permno", "date"], how="left")
    x = x.merge(rv, on=["permno", "date"], how="left")
    x["jf_bp"] = x["be_x"] / x["me"]
    x["jf_ep"] = x["ni_x"] / x["me"]
    x["jf_mkt_lev"] = x["at_x"] / x["me"]
    out = x[["cusip", "date"] + JF_COLS]
    assert len(out) == len(link) and not out.duplicated(["cusip", "date"]).any()
    if link_kind == "o2":
        out = out.rename(columns={c: c + "_o2l" for c in JF_COLS})
        out.to_parquet(DATA / "jkp_firm_chars_o2link.parquet", index=False)
        print(f"  wrote data/jkp_firm_chars_o2link.parquet: {len(out):,} bond-months (Oracle 2's link)")
        return
    out.to_parquet(DATA / "jkp_firm_chars.parquet", index=False)
    w = out[(out.date >= "2003-08-01") & (out.date <= "2020-09-30")]
    print(f"  wrote data/jkp_firm_chars.parquet: {len(out):,} bond-months; present on window bond-months: "
          + ", ".join(f"{c} {100 * w[c].notna().mean():.1f}%" for c in JF_COLS))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["acc", "rvol", "bonds", "all"], default="all")
    ap.add_argument("--link", choices=["ours", "o2"], default="ours")
    _a = ap.parse_args()
    s = _a.stage
    if s in ("acc", "all"):
        stage_acc()
    if s in ("rvol", "all"):
        stage_rvol()
    if s in ("bonds", "all"):
        stage_bonds(_a.link)
