import numpy as np
import pandas as pd
import os

IN = "/inputs/"

# ---------- link ----------
link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
link["per"] = pd.to_datetime(link["date"]).dt.to_period("M")
link["gvkey"] = link["gvkey"].astype("Int64")

# ---------- fx: USD per CAD ----------
fx = pd.read_parquet(IN + "fx_monthly.parquet", columns=["datadate", "tocurm", "exratm"])
fx["per"] = pd.to_datetime(fx["datadate"]).dt.to_period("M")
fx = fx[fx["tocurm"].isin(["USD", "CAD"])]
fxp = fx.pivot_table(index="per", columns="tocurm", values="exratm", aggfunc="last").sort_index()
if "USD" in fxp.columns and "CAD" in fxp.columns:
    full = pd.period_range(fxp.index.min(), fxp.index.max(), freq="M")
    fxp = fxp.reindex(full).ffill()
    usd_per_cad = (fxp["USD"] / fxp["CAD"]).rename("fxr")
else:
    usd_per_cad = pd.Series(dtype=float, name="fxr")

# ---------- annual accounts ----------
cols = ["GVKEY", "LINKPRIM", "datadate", "dlc", "dltt"]
a = pd.read_parquet(IN + "ccm_annual.parquet", columns=cols)
a["cur"] = "USD"
d = pd.read_parquet(IN + "ccm_annual_d1.parquet", columns=cols + ["curncd"])
d["cur"] = d["curncd"].fillna("CAD")
d = d.drop(columns=["curncd"])
acc = pd.concat([a, d], ignore_index=True)
acc["per"] = pd.to_datetime(acc["datadate"]).dt.to_period("M")

# resolve duplicates: prefer rows with both items, then link primacy
acc["nn"] = acc["dlc"].notna().astype(int) + acc["dltt"].notna().astype(int)
prio = {"P": 0, "C": 1, "J": 2, "N": 3}
acc["pr"] = acc["LINKPRIM"].map(prio).fillna(4)
acc["tot"] = acc["dlc"].fillna(0) + acc["dltt"].fillna(0)
acc = acc.sort_values(["GVKEY", "per", "nn", "pr", "tot"],
                      ascending=[True, True, False, True, False])
acc = acc.drop_duplicates(["GVKEY", "per"], keep="first").copy()

# total debt, missing component treated as zero if the other is present
acc["debt"] = np.where(acc["nn"] > 0, acc["tot"], np.nan)
# currency conversion to USD
acc["fxr"] = acc["per"].map(usd_per_cad) if len(usd_per_cad) else np.nan
is_usd = acc["cur"].eq("USD")
acc.loc[~is_usd, "debt"] = acc.loc[~is_usd, "debt"] * acc.loc[~is_usd, "fxr"]
acc = acc[["GVKEY", "per", "debt"]]

# expand each record over usable months (first usable = +6, 12 months)
parts = []
for k in range(6, 18):
    t = acc.copy()
    t["obs"] = t["per"] + k
    t["datadate_per"] = t["per"]
    parts.append(t[["GVKEY", "obs", "datadate_per", "debt"]])
ex = pd.concat(parts, ignore_index=True)
ex = ex.sort_values(["GVKEY", "obs", "datadate_per"])
ex = ex.drop_duplicates(["GVKEY", "obs"], keep="last")  # latest fiscal year
ex = ex.rename(columns={"GVKEY": "gvkey", "obs": "per"})[["gvkey", "per", "debt"]]
ex["gvkey"] = ex["gvkey"].astype("Int64")

# ---------- merge ----------
m = link.merge(ex, on=["gvkey", "per"], how="left")
m["date"] = m["per"].dt.to_timestamp(how="end").dt.normalize()
m["date"] = m["date"].astype("datetime64[ns]")
m["value"] = m["debt"].astype("float64")
m = m.drop_duplicates(["cusip", "date"], keep="first")

out = m[["cusip", "date", "value"]].reset_index(drop=True)
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
