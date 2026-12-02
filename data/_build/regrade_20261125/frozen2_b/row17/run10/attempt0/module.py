import numpy as np
import pandas as pd

COLS = ["GVKEY", "datadate", "fyearq", "fqtr", "rdq", "atq", "saleq", "cogsq"]


def prep(df):
    df = df[COLS].copy()
    df["_ord"] = np.arange(len(df))
    df["datadate"] = pd.to_datetime(df["datadate"], errors="coerce")
    df["rdq"] = pd.to_datetime(df["rdq"], errors="coerce")
    df = df.dropna(subset=["datadate", "fyearq", "fqtr"])
    df["_p"] = df["cogsq"].isna().astype(int)
    df = df.sort_values(["_p", "_ord"], kind="mergesort")
    g = df.groupby(["GVKEY", "datadate"], sort=False)
    out = g.first().reset_index()  # first observed value per item
    return out.drop(columns=["_p", "_ord"])


def compute(df):
    """Return per-record frame with gvkey, rank, umonth, tv."""
    df = df.copy()
    df["idx"] = 4 * df["fyearq"].astype("int64") + df["fqtr"].astype("int64")
    df = df.sort_values(["GVKEY", "idx", "datadate"], kind="mergesort").reset_index(drop=True)
    atq = df["atq"].where(df["atq"] != 0)
    df["ratio"] = (df["saleq"] / atq).replace([np.inf, -np.inf], np.nan)
    dm = df["datadate"].dt.year * 12 + df["datadate"].dt.month
    rm = df["rdq"].dt.year * 12 + df["rdq"].dt.month
    ok = df["rdq"].notna() & (df["rdq"] >= df["datadate"])
    df["umonth"] = np.where(ok, rm, dm + 4).astype("int64")
    tv = np.full(len(df), np.nan)
    gv = df["GVKEY"].values
    starts = np.r_[0, np.flatnonzero(gv[1:] != gv[:-1]) + 1]
    ends = np.r_[starts[1:], len(df)]
    idxv = df["idx"].values
    ratio = df["ratio"].values
    for s, e in zip(starts, ends):
        n = e - s
        ar = np.arange(n)
        pos = ar + np.maximum.accumulate(idxv[s:e] - ar)
        p0 = pos[0]
        L = pos[-1] - p0 + 1
        dense = np.full(L, np.nan)
        dense[pos - p0] = ratio[s:e]
        sd = pd.Series(dense).rolling(80, min_periods=10).std(ddof=1)
        t = sd.shift(1).rolling(4, min_periods=4).mean().values
        tv[s:e] = t[pos - p0]
    df["tv"] = tv
    df["rank"] = np.arange(len(df))
    return df[["GVKEY", "rank", "umonth", "tv"]]


def main():
    q = pd.read_parquet("/inputs/ccm_quarterly.parquet", columns=COLS)
    qd = pd.read_parquet("/inputs/ccm_quarterly_d1.parquet", columns=COLS)
    d1keys = set(qd["GVKEY"].unique())
    q = q[~q["GVKEY"].isin(d1keys)]
    comb = pd.concat([prep(q), prep(qd)], ignore_index=True)
    rec = compute(comb)

    link = pd.read_parquet("/inputs/link.parquet", columns=["cusip", "date", "gvkey"])
    link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
    link["date"] = pd.to_datetime(link["date"]).astype("datetime64[ns]")
    link["me"] = link["date"] + pd.offsets.MonthEnd(0)
    link["month"] = (link["me"].dt.year * 12 + link["me"].dt.month).astype("int64")

    qry = link.loc[link["gvkey"].notna(), ["gvkey", "month"]].drop_duplicates()
    qry["gvkey"] = qry["gvkey"].astype("int64")
    qry = qry.sort_values("month")

    r = rec.sort_values(["umonth"], kind="mergesort").copy()
    r["best"] = r.groupby("GVKEY")["rank"].cummax()
    r = r.rename(columns={"GVKEY": "gvkey"})
    r["gvkey"] = r["gvkey"].astype("int64")
    r = r[["gvkey", "umonth", "best"]].sort_values("umonth")
    m = pd.merge_asof(qry, r, left_on="month", right_on="umonth", by="gvkey", direction="backward")

    tvarr = rec.set_index("rank")["tv"]
    umarr = rec.set_index("rank")["umonth"]
    best = m["best"]
    has = best.notna()
    bi = best.fillna(0).astype("int64").values
    val = tvarr.reindex(bi).values
    um_best = umarr.reindex(bi).values
    valid = has.values & (m["month"].values - um_best < 6) & (m["month"].values >= um_best)
    m["value"] = np.where(valid, val, np.nan)
    m = m[["gvkey", "month", "value"]]

    link["gvkey2"] = link["gvkey"].astype("Int64")
    lk = link.copy()
    lk["gvkey"] = lk["gvkey"].astype("float64")
    m["gvkey"] = m["gvkey"].astype("float64")
    res = lk.merge(m, on=["gvkey", "month"], how="left")
    res = res[["cusip", "me", "value"]].rename(columns={"me": "date"})
    res = res.drop_duplicates(["cusip", "date"])
    res["value"] = res["value"].astype("float64")
    res["date"] = res["date"].astype("datetime64[ns]")
    import os
    os.makedirs("/output", exist_ok=True)
    res.to_parquet("/output/result.parquet", index=False)


main()
