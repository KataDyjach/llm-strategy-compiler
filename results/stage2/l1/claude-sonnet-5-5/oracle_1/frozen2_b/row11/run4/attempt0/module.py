import numpy as np
import pandas as pd

INP = "/inputs/"


def month_idx(s):
    d = pd.to_datetime(s)
    return (d.dt.year * 12 + d.dt.month - 1).astype("int64")


def combine(df):
    df = df.copy()
    df["_ord"] = np.arange(len(df))
    df["_dd"] = pd.to_datetime(df["datadate"])
    pr = np.where(df["cogs"].notna(), 0, np.where(df["xt"].notna(), 1, 2))
    df["_pr"] = pr
    df = df.sort_values(["GVKEY", "fyear", "_pr", "_dd", "_ord"], kind="mergesort")
    g = df.groupby(["GVKEY", "fyear"], sort=False)
    out = g[["dlc", "dltt", "curncd"]].first()
    out["_dd"] = g["_dd"].max()
    return out.reset_index()


def main():
    cols = ["GVKEY", "datadate", "fyear", "cogs", "xt", "dlc", "dltt"]
    main_a = pd.read_parquet(INP + "ccm_annual.parquet", columns=cols)
    main_a["curncd"] = "USD"
    d1 = pd.read_parquet(INP + "ccm_annual_d1.parquet", columns=cols + ["curncd"])
    d1_keys = set(d1["GVKEY"].unique())
    main_a = main_a[~main_a["GVKEY"].isin(d1_keys)]
    rec = pd.concat([combine(main_a), combine(d1)], ignore_index=True)

    # FX
    fx = pd.read_parquet(INP + "fx_monthly.parquet", columns=["datadate", "tocurm", "exratm"])
    fx = fx[fx["exratm"].notna()].copy()
    fx["m"] = month_idx(fx["datadate"])
    fx = fx.drop_duplicates(["m", "tocurm"], keep="first")
    piv = fx.pivot(index="m", columns="tocurm", values="exratm")

    rec["m0"] = (rec["_dd"].dt.year * 12 + rec["_dd"].dt.month - 1).astype("int64")
    usd_q = piv["USD"] if "USD" in piv.columns else pd.Series(dtype=float)
    num = rec["m0"].map(usd_q)
    cur = rec["curncd"]
    den = pd.Series(np.nan, index=rec.index)
    for c in cur.dropna().unique():
        if c == "USD":
            continue
        if c in piv.columns:
            mask = cur == c
            den[mask] = rec.loc[mask, "m0"].map(piv[c])
    fxr = num / den
    fxr[cur == "USD"] = 1.0
    fxr[cur.isna()] = np.nan
    rec["fx"] = fxr

    s = rec[["dlc", "dltt"]].sum(axis=1, min_count=1)
    rec["debt"] = s * rec["fx"]

    # availability windows
    rec["avail"] = rec["m0"] + 6
    parts = []
    base = rec[["GVKEY", "fyear", "avail", "debt"]]
    for k in range(12):
        p = base.copy()
        p["t"] = p["avail"] + k
        parts.append(p)
    ex = pd.concat(parts, ignore_index=True)
    ex = ex.sort_values(["GVKEY", "t", "avail", "fyear"])
    ex = ex.drop_duplicates(["GVKEY", "t"], keep="last")[["GVKEY", "t", "debt"]]

    link = pd.read_parquet(INP + "link.parquet", columns=["cusip", "date", "gvkey"])
    link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
    d = pd.to_datetime(link["date"])
    link["t"] = (d.dt.year * 12 + d.dt.month - 1).astype("int64")
    link["date"] = (d + pd.offsets.MonthEnd(0)).astype("datetime64[ns]")
    link["GVKEY"] = link["gvkey"].astype("Int64")
    link = link.drop_duplicates(["cusip", "date"], keep="first")
    ex["GVKEY"] = ex["GVKEY"].astype("Int64")
    res = link.merge(ex, on=["GVKEY", "t"], how="left")
    res["value"] = res["debt"].astype("float64")
    out = res[["cusip", "date", "value"]].copy()
    out["cusip"] = out["cusip"].astype(str)
    import os
    os.makedirs("/output", exist_ok=True)
    out.to_parquet("/output/result.parquet", index=False)


main()
