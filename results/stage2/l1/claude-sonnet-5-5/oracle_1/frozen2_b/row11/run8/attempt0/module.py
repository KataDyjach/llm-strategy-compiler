import numpy as np
import pandas as pd

IN = "/inputs/"


def combine(df):
    df = df.copy()
    df["_ord"] = np.arange(len(df))
    df["_dd"] = pd.to_datetime(df["datadate"])
    pr = np.where(df["cogs"].notna(), 0, np.where(df["xt"].notna(), 1, 2))
    df["_pr"] = pr
    df = df.sort_values(["GVKEY", "fyear", "_pr", "_dd", "_ord"], kind="mergesort")
    g = df.groupby(["GVKEY", "fyear"], sort=False)
    cols = [c for c in ["dlc", "dltt", "curncd"] if c in df.columns]
    out = g[cols].first()          # first observed (non-null) value per item
    out["datadate"] = g["_dd"].max()
    return out.reset_index()


def main():
    # ---- annual accounts
    use = ["GVKEY", "datadate", "fyear", "cogs", "xt", "dlc", "dltt"]
    main_a = pd.read_parquet(IN + "ccm_annual.parquet", columns=use)
    d1 = pd.read_parquet(IN + "ccm_annual_d1.parquet", columns=use + ["curncd"])
    d1_keys = set(d1["GVKEY"].unique())
    main_a = main_a[~main_a["GVKEY"].isin(d1_keys)]

    cm = combine(main_a)
    cm["curncd"] = "USD"
    cd = combine(d1)
    cd["curncd"] = cd["curncd"].fillna("CAD")
    acc = pd.concat([cm, cd], ignore_index=True)

    # ---- FX (USD per unit of reporting currency)
    fx = pd.read_parquet(IN + "fx_monthly.parquet", columns=["datadate", "tocurm", "exratm"])
    fx = fx[fx["exratm"].notna()].copy()
    fx["m"] = pd.to_datetime(fx["datadate"]).dt.to_period("M")
    fx = fx.groupby(["m", "tocurm"], sort=False)["exratm"].first().unstack()
    acc["m"] = acc["datadate"].dt.to_period("M")
    usd = fx["USD"] if "USD" in fx.columns else pd.Series(dtype=float)
    fxv = np.full(len(acc), np.nan)
    is_usd = (acc["curncd"] == "USD").values
    fxv[is_usd] = 1.0
    for c in acc.loc[~is_usd, "curncd"].unique():
        sel = (acc["curncd"] == c).values
        if c in fx.columns:
            rate = usd / fx[c]
            fxv[sel] = acc.loc[sel, "m"].map(rate).values.astype(float)
    acc["fx"] = fxv

    # ---- debt
    dsum = acc[["dlc", "dltt"]].sum(axis=1, min_count=1)
    acc["debt"] = dsum * acc["fx"]

    # ---- availability windows
    acc["avail"] = acc["m"] + 6
    acc = acc[["GVKEY", "fyear", "avail", "debt"]]
    parts = []
    for k in range(12):
        t = acc.copy()
        t["mon"] = t["avail"] + k
        parts.append(t)
    ex = pd.concat(parts, ignore_index=True)
    ex["availn"] = ex["avail"].astype("int64") if False else ex["avail"].map(lambda p: p.ordinal)
    ex = ex.sort_values(["GVKEY", "mon", "availn", "fyear"], kind="mergesort")
    ex = ex.drop_duplicates(["GVKEY", "mon"], keep="last")
    ex["monn"] = ex["mon"].map(lambda p: p.ordinal)
    ex = ex[["GVKEY", "monn", "debt"]]

    # ---- link
    link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
    link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
    d = pd.to_datetime(link["date"])
    link["monn"] = (d.dt.year - 1970) * 12 + (d.dt.month - 1)
    link["GVKEY"] = link["gvkey"].astype("Int64")
    link = link.drop(columns="gvkey")
    ex["GVKEY"] = ex["GVKEY"].astype("Int64")
    res = link.merge(ex, on=["GVKEY", "monn"], how="left")
    res["date"] = (d.dt.to_period("M").dt.to_timestamp("M")).values if False else \
        (pd.to_datetime(link["date"]).dt.to_period("M").dt.end_time.dt.normalize()).values
    res = res.rename(columns={"debt": "value"})
    res["value"] = res["value"].astype("float64")
    res["date"] = pd.to_datetime(res["date"]).astype("datetime64[ns]")
    res = res[["cusip", "date", "value"]].drop_duplicates(["cusip", "date"], keep="first")

    import os
    os.makedirs("/output", exist_ok=True)
    res.to_parquet("/output/result.parquet", index=False)


main()
