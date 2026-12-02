import numpy as np
import pandas as pd

IN = "/inputs/"

def mi_from_str(s):
    d = pd.to_datetime(s, errors="coerce")
    return d.dt.year * 12 + d.dt.month - 1, d

# ---------- quarterly data ----------
qm = pd.read_parquet(IN + "ccm_quarterly.parquet",
                     columns=["GVKEY", "datadate", "fyearq", "fqtr", "rdq", "niq"])
qm["cur"] = "USD"
qc = pd.read_parquet(IN + "ccm_quarterly_d1.parquet",
                     columns=["GVKEY", "datadate", "fyearq", "fqtr", "rdq", "niq"])
qc["cur"] = "CAD"
q = pd.concat([qm, qc], ignore_index=True)
q["GVKEY"] = q["GVKEY"].astype("int64")

# deduplicate GVKEY/datadate: first non-missing value per column, earliest report date
q = q.sort_values(["GVKEY", "datadate"], kind="mergesort")
q = q.groupby(["GVKEY", "datadate"], as_index=False).agg(
    fyearq=("fyearq", "first"), fqtr=("fqtr", "first"),
    rdq=("rdq", "min"), niq=("niq", "first"), cur=("cur", "first"))

# FX: USD per CAD at the quarter-end month
fx = pd.read_parquet(IN + "fx_monthly.parquet", columns=["datadate", "tocurm", "exratm"])
fx = fx[fx["tocurm"].isin(["USD", "CAD"])].copy()
fx["mi"], _ = mi_from_str(fx["datadate"])
fxp = fx.pivot_table(index="mi", columns="tocurm", values="exratm", aggfunc="first")
rate = (fxp["USD"] / fxp["CAD"]).rename("usd_per_cad")

q["dd_mi"], q["dd"] = mi_from_str(q["datadate"])
q["rdq_d"] = pd.to_datetime(q["rdq"], errors="coerce")
q = q.merge(rate, left_on="dd_mi", right_index=True, how="left")
is_cad = q["cur"] == "CAD"
q["ni_usd"] = np.where(is_cad, q["niq"] * q["usd_per_cad"], q["niq"])

# fiscal quarter position
q["qi"] = q["fyearq"] * 4 + q["fqtr"]
q = q.sort_values(["GVKEY", "qi", "dd"]).drop_duplicates(["GVKEY", "qi"], keep="last")

base = q[["GVKEY", "qi", "ni_usd"]]
ttm = q[["GVKEY", "qi", "dd", "dd_mi", "rdq_d"]].copy()
tot = np.zeros(len(ttm))
for k in range(4):
    b = base.copy()
    b["qi"] = b["qi"] + k
    m = ttm[["GVKEY", "qi"]].merge(b, on=["GVKEY", "qi"], how="left")
    tot = tot + m["ni_usd"].values  # NaN if any missing
ttm["ttm"] = tot * 1000.0  # millions -> thousands of USD

# usable month
ok = ttm["rdq_d"].notna() & (ttm["rdq_d"] >= ttm["dd"])
rd_mi = ttm["rdq_d"].dt.year * 12 + ttm["rdq_d"].dt.month - 1
ttm["u"] = np.where(ok, rd_mi, ttm["dd_mi"] + 4)
ttm = ttm.dropna(subset=["dd"])
ttm["u"] = ttm["u"].astype("int64")

# expand over 6 months
parts = []
for k in range(6):
    t = ttm[["GVKEY", "dd", "ttm", "u"]].copy()
    t["mi"] = t["u"] + k
    parts.append(t[["GVKEY", "mi", "dd", "ttm"]])
ex = pd.concat(parts, ignore_index=True)
ex = ex.sort_values(["GVKEY", "mi", "dd"]).drop_duplicates(["GVKEY", "mi"], keep="last")
ex = ex[["GVKEY", "mi", "ttm"]]

# ---------- bond panel ----------
eq = pd.read_parquet(IN + "supplied_equity.parquet", columns=["cusip", "date", "mcap"])
eq["cusip"] = eq["cusip"].astype(str).str.strip().str.upper()
eq["date"] = pd.to_datetime(eq["date"]).astype("datetime64[ns]")
eq["mi"] = eq["date"].dt.year * 12 + eq["date"].dt.month - 1

lk = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey", "permno", "permco"])
lk["cusip"] = lk["cusip"].astype(str).str.strip().str.upper()
lk["date"] = pd.to_datetime(lk["date"])
lk["mi"] = lk["date"].dt.year * 12 + lk["date"].dt.month - 1
lk = lk.drop(columns="date").drop_duplicates(["cusip", "mi"])

df = eq.drop_duplicates(["cusip", "date"]).merge(lk, on=["cusip", "mi"], how="left")
df.loc[~(df["mcap"] > 0), "mcap"] = np.nan

# company-level market cap: sum distinct equity values within permco-month
sub = df.dropna(subset=["permco", "mcap"])[["permco", "mi", "mcap"]].drop_duplicates()
comp = sub.groupby(["permco", "mi"], as_index=False)["mcap"].sum().rename(columns={"mcap": "cmcap"})
df = df.merge(comp, on=["permco", "mi"], how="left")
df["mc"] = df["cmcap"].where(df["permco"].notna(), df["mcap"])
df["mc"] = df["mc"].fillna(df["mcap"].where(df["permco"].isna()))

df["GVKEY"] = df["gvkey"]
d1 = df[df["GVKEY"].notna()].copy()
d1["GVKEY"] = d1["GVKEY"].astype("int64")
d1 = d1.merge(ex, on=["GVKEY", "mi"], how="left")
d1["value"] = d1["ttm"] / d1["mc"]

out = df[["cusip", "date", "mi"]].merge(d1[["cusip", "mi", "value"]], on=["cusip", "mi"], how="left")
out = out[["cusip", "date", "value"]].drop_duplicates(["cusip", "date"])
out["value"] = out["value"].astype("float64").replace([np.inf, -np.inf], np.nan)
out["cusip"] = out["cusip"].astype(str)

import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
