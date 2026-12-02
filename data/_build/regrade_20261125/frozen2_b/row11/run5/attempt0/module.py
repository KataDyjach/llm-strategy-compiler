import numpy as np
import pandas as pd
import os

IN = "/inputs/"
os.makedirs("/output", exist_ok=True)


def combine(df, extra_cols):
    df = df.copy()
    df["_order"] = np.arange(len(df))
    df["_pri"] = np.where(df["cogs"].notna(), 0, np.where(df["xt"].notna(), 1, 2))
    df["_dd"] = pd.to_datetime(df["datadate"])
    df = df.sort_values(["GVKEY", "fyear", "_pri", "_dd", "_order"], kind="mergesort")
    cols = ["dlc", "dltt"] + extra_cols
    g = df.groupby(["GVKEY", "fyear"], sort=False)
    out = g[cols].first()
    out["datadate"] = g["_dd"].max()
    return out.reset_index()


# ---------- annual accounts ----------
acols = ["GVKEY", "datadate", "fyear", "cogs", "xt", "dlc", "dltt"]
main = pd.read_parquet(IN + "ccm_annual.parquet", columns=acols)
d1 = pd.read_parquet(IN + "ccm_annual_d1.parquet", columns=acols + ["curncd"])

d1_keys = set(d1["GVKEY"].unique())
main = main[~main["GVKEY"].isin(d1_keys)]

main_c = combine(main, [])
main_c["curncd"] = "USD"
d1_c = combine(d1, ["curncd"])
d1_c["curncd"] = d1_c["curncd"].fillna("CAD")  # D1 file is the CAD-reporting family

ann = pd.concat([main_c, d1_c], ignore_index=True)

# ---------- FX ----------
fx = pd.read_parquet(IN + "fx_monthly.parquet", columns=["datadate", "tocurm", "exratm"])
fx["tocurm"] = fx["tocurm"].astype(str).str.strip().str.upper()
fx = fx[fx["exratm"].notna()].copy()
fx["ym"] = fx["datadate"].str[:7]
fx = fx.drop_duplicates(["ym", "tocurm"], keep="first")
fxp = fx.pivot(index="ym", columns="tocurm", values="exratm")


def usd_per_unit(ym, cur):
    if cur == "USD":
        return 1.0
    if "USD" not in fxp.columns or cur not in fxp.columns or ym not in fxp.index:
        return np.nan
    u = fxp.at[ym, "USD"]
    c = fxp.at[ym, cur]
    if pd.isna(u) or pd.isna(c) or c == 0:
        return np.nan
    return u / c


ann["ym"] = ann["datadate"].dt.strftime("%Y-%m")
ann["curncd"] = ann["curncd"].astype(str).str.strip().str.upper()
pairs = ann[["ym", "curncd"]].drop_duplicates()
pairs["fx"] = [usd_per_unit(a, b) for a, b in zip(pairs["ym"], pairs["curncd"])]
ann = ann.merge(pairs, on=["ym", "curncd"], how="left")

both = ann["dlc"].notna() | ann["dltt"].notna()
debt = ann["dlc"].fillna(0) + ann["dltt"].fillna(0)
ann["debt"] = np.where(both, debt, np.nan) * ann["fx"]

# availability months
ann["avail"] = ann["datadate"].dt.year * 12 + ann["datadate"].dt.month - 1 + 6
ann = ann[["GVKEY", "fyear", "avail", "debt"]]
rep = pd.concat([ann.assign(month=ann["avail"] + k) for k in range(12)], ignore_index=True)
rep = rep.sort_values(["GVKEY", "month", "avail", "fyear"], kind="mergesort")
rep = rep.drop_duplicates(["GVKEY", "month"], keep="last")[["GVKEY", "month", "debt"]]

# ---------- link ----------
link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
d = pd.to_datetime(link["date"])
link["month"] = d.dt.year * 12 + d.dt.month - 1
link["date"] = d + pd.offsets.MonthEnd(0)
link["GVKEY"] = link["gvkey"].astype("Int64")
link = link.drop_duplicates(["cusip", "month"], keep="first").reset_index(drop=True)

key = link[["GVKEY", "month"]].copy()
key["GVKEY"] = key["GVKEY"].astype("float64")
rep["GVKEY"] = rep["GVKEY"].astype("float64")
m = key.merge(rep, on=["GVKEY", "month"], how="left")
link["value"] = m["debt"].to_numpy(dtype="float64")

res = link[["cusip", "date", "value"]].copy()
res["date"] = res["date"].astype("datetime64[ns]")
res["value"] = res["value"].astype("float64")
res.to_parquet("/output/result.parquet", index=False)
