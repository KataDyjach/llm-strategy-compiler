import numpy as np
import pandas as pd

IN = "/inputs/"

def mkey(s):
    d = pd.to_datetime(s)
    return (d.dt.year * 12 + d.dt.month - 1).astype("int64")

# ---------- FX: USD per CAD at each month ----------
fx = pd.read_parquet(IN + "fx_monthly.parquet", columns=["datadate", "tocurm", "exratm"])
fx = fx[fx["tocurm"].isin(["USD", "CAD"])].copy()
fx["m"] = mkey(fx["datadate"])
fxp = fx.drop_duplicates(["m", "tocurm"]).pivot(index="m", columns="tocurm", values="exratm")
usd_per_cad = (fxp["USD"] / fxp["CAD"]).rename("fxr").reset_index()

# ---------- Annual accounts ----------
rank = {"P": 0, "C": 1, "J": 2, "N": 3}

def prep(path, cad):
    cols = ["GVKEY", "LINKPRIM", "datadate", "dlc", "dltt"]
    df = pd.read_parquet(IN + path, columns=cols)
    df["lr"] = df["LINKPRIM"].map(rank).fillna(4)
    df["m"] = mkey(df["datadate"])
    df["src"] = 1 if cad else 0
    return df

a = pd.concat([prep("ccm_annual.parquet", False), prep("ccm_annual_d1.parquet", True)],
              ignore_index=True)
a = a.sort_values(["GVKEY", "m", "src", "lr"], kind="mergesort")
# collapse duplicates: first non-missing per column, preferring USD file, then primary links
a = a.groupby(["GVKEY", "m"], as_index=False).agg(
    dlc=("dlc", "first"), dltt=("dltt", "first"), src=("src", "min"))
a = a.merge(usd_per_cad, on="m", how="left")
debt = a[["dlc", "dltt"]].sum(axis=1, min_count=1)
a["debt"] = np.where(a["src"] == 1, debt * a["fxr"], debt)

# ---------- Eligibility window: months m+6 .. m+17, latest fiscal year wins ----------
parts = []
for k in range(6, 18):
    t = a[["GVKEY", "m", "debt"]].copy()
    t["obs"] = t["m"] + k
    parts.append(t)
e = pd.concat(parts, ignore_index=True)
e = e.sort_values(["GVKEY", "obs", "m"]).drop_duplicates(["GVKEY", "obs"], keep="last")
e = e[["GVKEY", "obs", "debt"]]

# ---------- Link ----------
lk = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
lk["cusip"] = lk["cusip"].astype(str).str.strip().str.upper()
lk["date"] = pd.to_datetime(lk["date"])
lk["obs"] = (lk["date"].dt.year * 12 + lk["date"].dt.month - 1).astype("int64")
lk["date"] = lk["date"] + pd.offsets.MonthEnd(0)
lk = lk.drop_duplicates(["cusip", "date"])
lk["GVKEY"] = lk["gvkey"]
lk = lk.merge(e, on=["GVKEY", "obs"], how="left") if False else lk
lk["GVKEY"] = lk["gvkey"].astype("Int64")
m = lk.copy()
m["GVKEY"] = m["GVKEY"].astype("float64")
e2 = e.copy()
e2["GVKEY"] = e2["GVKEY"].astype("float64")
m = m.merge(e2, on=["GVKEY", "obs"], how="left")

out = pd.DataFrame({
    "cusip": m["cusip"].astype(str),
    "date": pd.to_datetime(m["date"]).astype("datetime64[ns]"),
    "value": m["debt"].astype("float64"),
})
import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
