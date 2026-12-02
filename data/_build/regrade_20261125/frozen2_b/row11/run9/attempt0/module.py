import os
import numpy as np
import pandas as pd

IN = "/inputs/"


def combine(df, has_cur):
    df = df.copy()
    df["_ord"] = np.arange(len(df))
    df["dd"] = pd.to_datetime(df["datadate"])
    df["_pri"] = np.where(df["cogs"].notna(), 0, np.where(df["xt"].notna(), 1, 2))
    df = df.sort_values(["GVKEY", "fyear", "_pri", "dd", "_ord"], kind="mergesort")
    items = ["dlc", "dltt"] + (["curncd"] if has_cur else [])
    g = df.groupby(["GVKEY", "fyear"], sort=False)
    out = g[items].first()
    out["dd"] = g["dd"].max()
    out = out.reset_index()
    if not has_cur:
        out["curncd"] = "USD"
    return out


def main():
    cols = ["GVKEY", "datadate", "fyear", "cogs", "xt", "dlc", "dltt"]
    m = pd.read_parquet(IN + "ccm_annual.parquet", columns=cols)
    d = pd.read_parquet(IN + "ccm_annual_d1.parquet", columns=cols + ["curncd"])
    d1keys = set(d["GVKEY"].unique())
    m = m[~m["GVKEY"].isin(d1keys)]
    mc = combine(m, False)
    dc = combine(d, True)
    dc["curncd"] = dc["curncd"].fillna("CAD")
    rec = pd.concat([mc, dc], ignore_index=True)

    # FX
    fx = pd.read_parquet(IN + "fx_monthly.parquet", columns=["datadate", "tocurm", "exratm"])
    fx["ym"] = fx["datadate"].str.slice(0, 7)
    q = fx.groupby(["ym", "tocurm"])["exratm"].first()  # first observed (non-null)
    q = q.dropna()
    qd = q.to_dict()
    rec["ym"] = rec["dd"].dt.strftime("%Y-%m")

    def fxrate(ym, c):
        if c == "USD":
            return 1.0
        u = qd.get((ym, "USD"))
        k = qd.get((ym, c))
        if u is None or k is None or k == 0:
            return np.nan
        return u / k

    pairs = rec[["ym", "curncd"]].drop_duplicates()
    pairs["fx"] = [fxrate(a, b) for a, b in zip(pairs["ym"], pairs["curncd"])]
    rec = rec.merge(pairs, on=["ym", "curncd"], how="left")

    both = rec[["dlc", "dltt"]]
    debt = both.sum(axis=1, min_count=1)
    rec["val"] = debt * rec["fx"]
    rec["avail"] = rec["dd"].dt.year * 12 + rec["dd"].dt.month - 1 + 6
    rec = rec[["GVKEY", "fyear", "avail", "val"]].sort_values(["avail", "fyear"], kind="mergesort")
    rec = rec.rename(columns={"GVKEY": "gvkey"})
    rec["gvkey"] = rec["gvkey"].astype("int64")

    link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
    link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
    link["date"] = pd.to_datetime(link["date"]) + pd.offsets.MonthEnd(0)
    link = link.drop_duplicates(["cusip", "date"], keep="first").reset_index(drop=True)
    link["month"] = link["date"].dt.year * 12 + link["date"].dt.month - 1

    k = link.loc[link["gvkey"].notna(), ["gvkey", "month"]].drop_duplicates()
    k["gvkey"] = k["gvkey"].astype("int64")
    k["month"] = k["month"].astype("int64")
    k = k.sort_values("month", kind="mergesort")
    rec["avail"] = rec["avail"].astype("int64")
    r = pd.merge_asof(k, rec, left_on="month", right_on="avail", by="gvkey",
                      direction="backward")
    ok = r["avail"].notna() & (r["month"] <= r["avail"] + 11)
    r["value"] = np.where(ok, r["val"], np.nan)
    r = r[["gvkey", "month", "value"]]

    link["gk"] = link["gvkey"].astype("Int64")
    lk = link.copy()
    lk["gvkey"] = lk["gvkey"].astype("float64")
    r["gvkey"] = r["gvkey"].astype("float64")
    res = lk.merge(r, on=["gvkey", "month"], how="left")
    out = pd.DataFrame({
        "cusip": res["cusip"].astype(str),
        "date": res["date"].astype("datetime64[ns]"),
        "value": res["value"].astype("float64"),
    })
    os.makedirs("/output", exist_ok=True)
    out.to_parquet("/output/result.parquet", index=False)


main()
