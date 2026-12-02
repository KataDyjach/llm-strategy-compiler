import numpy as np
import pandas as pd

IN = "/inputs/"


def combine(df):
    """Combine records per GVKEY/fyear item by item with priority cogs, xt, other."""
    df = df.copy()
    df["_ord"] = np.arange(len(df))
    df["_dd"] = pd.to_datetime(df["datadate"])
    df["_pri"] = np.where(df["cogs"].notna(), 0, np.where(df["xt"].notna(), 1, 2))
    df = df.sort_values(["GVKEY", "fyear", "_pri", "_dd", "_ord"], kind="mergesort")
    items = [c for c in ["dlc", "dltt", "curncd"] if c in df.columns]
    g = df.groupby(["GVKEY", "fyear"], sort=False)
    out = g[items].first()
    out["_dd"] = g["_dd"].max()
    return out.reset_index()


def main():
    # annual main
    am = pd.read_parquet(IN + "ccm_annual.parquet",
                         columns=["GVKEY", "datadate", "fyear", "cogs", "xt", "dlc", "dltt"])
    am["curncd"] = "USD"
    ad = pd.read_parquet(IN + "ccm_annual_d1.parquet",
                         columns=["GVKEY", "datadate", "fyear", "curncd", "cogs", "xt", "dlc", "dltt"])
    d1_keys = set(ad["GVKEY"].unique())
    am = am[~am["GVKEY"].isin(d1_keys)]
    cm = combine(am)
    cd = combine(ad)
    acc = pd.concat([cm, cd], ignore_index=True)

    # FX
    fx = pd.read_parquet(IN + "fx_monthly.parquet", columns=["datadate", "tocurm", "exratm", "fromcurm"])
    fx = fx[fx["exratm"].notna()].copy()
    fx["ym"] = pd.to_datetime(fx["datadate"]).dt.to_period("M")
    fx["tocurm"] = fx["tocurm"].astype(str).str.strip().str.upper()
    first = fx.groupby(["ym", "tocurm"], sort=False)["exratm"].first()
    usd = first.xs("USD", level="tocurm")
    fxt = first.reset_index().rename(columns={"exratm": "q_c"})
    fxt["q_usd"] = fxt["ym"].map(usd)
    fxt["fx"] = fxt["q_usd"] / fxt["q_c"]
    fxmap = fxt.set_index(["ym", "tocurm"])["fx"]

    acc["ym"] = acc["_dd"].dt.to_period("M")
    cur = acc["curncd"].astype(object).where(acc["curncd"].notna(), None)
    cur = cur.map(lambda x: None if x is None else str(x).strip().upper())
    idx = pd.MultiIndex.from_arrays([acc["ym"], cur.fillna("__NA__")])
    fxv = fxmap.reindex(idx).to_numpy()
    fxv = np.where(cur == "USD", 1.0, fxv)
    fxv = np.where(cur.isna(), np.nan, fxv)
    acc["fx"] = fxv

    dlc, dltt = acc["dlc"], acc["dltt"]
    debt = dlc.fillna(0) + dltt.fillna(0)
    debt = debt.where(dlc.notna() | dltt.notna())
    acc["debt"] = debt * acc["fx"]

    acc["avail"] = acc["_dd"].dt.year * 12 + acc["_dd"].dt.month - 1 + 6
    acc = acc[["GVKEY", "fyear", "avail", "debt"]]
    acc = acc.sort_values(["GVKEY", "avail", "fyear"])
    acc = acc.drop_duplicates(["GVKEY", "avail"], keep="last")  # later fiscal year
    acc = acc.rename(columns={"GVKEY": "gvkey"})
    acc["gvkey"] = acc["gvkey"].astype("int64")

    # link
    lk = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
    lk["date"] = pd.to_datetime(lk["date"]).astype("datetime64[ns]")
    lk["obs"] = lk["date"].dt.year * 12 + lk["date"].dt.month - 1
    lk["key"] = lk["cusip"].astype(str).str.strip().str.upper()
    lk["_i"] = np.arange(len(lk))

    has = lk["gvkey"].notna()
    left = lk.loc[has, ["_i", "gvkey", "obs"]].copy()
    left["gvkey"] = left["gvkey"].astype("int64")
    left["obs"] = left["obs"].astype("int64")
    left = left.sort_values("obs")
    right = acc.sort_values("avail")
    right["avail"] = right["avail"].astype("int64")
    m = pd.merge_asof(left, right, left_on="obs", right_on="avail", by="gvkey",
                      direction="backward")
    ok = (m["obs"] - m["avail"]) <= 11
    m["value"] = np.where(ok, m["debt"], np.nan)

    val = np.full(len(lk), np.nan)
    val[m["_i"].to_numpy()] = m["value"].to_numpy()
    lk["value"] = val

    out = pd.DataFrame({
        "cusip": lk["cusip"].astype(str),
        "date": (lk["date"] + pd.offsets.MonthEnd(0)).astype("datetime64[ns]"),
        "value": lk["value"].astype("float64"),
    })
    out["_k"] = lk["key"].values
    out = out.drop_duplicates(["_k", "date"], keep="first").drop(columns="_k")

    import os
    os.makedirs("/output", exist_ok=True)
    out.to_parquet("/output/result.parquet", index=False)


main()
