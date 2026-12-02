import numpy as np
import pandas as pd

IN = "/inputs/"

# ---------- annual accounts (USD) ----------
a = pd.read_parquet(IN + "ccm_annual.parquet",
                    columns=["GVKEY", "LINKPRIM", "datadate", "dlc", "dltt"])
a["cur"] = "USD"
d = pd.read_parquet(IN + "ccm_annual_d1.parquet",
                    columns=["GVKEY", "LINKPRIM", "datadate", "curncd", "dlc", "dltt"])
d["cur"] = d["curncd"].fillna("CAD")
d = d.drop(columns=["curncd"])
acc = pd.concat([a, d], ignore_index=True)
acc["GVKEY"] = acc["GVKEY"].astype("int64")
acc["datadate"] = pd.to_datetime(acc["datadate"]).astype("datetime64[ns]")

# resolve duplicate rows per (gvkey, datadate, currency): primary links first,
# then first non-missing value per field
prio = {"P": 0, "C": 1, "J": 2, "N": 3}
acc["_p"] = acc["LINKPRIM"].map(prio).fillna(9)
acc = acc.sort_values(["GVKEY", "datadate", "_p"], kind="mergesort")
acc = acc.groupby(["GVKEY", "datadate"], as_index=False).agg(
    dlc=("dlc", "first"), dltt=("dltt", "first"), cur=("cur", "first"))

# total debt (dlc + dltt), one missing component treated as absent
acc["debt"] = acc[["dlc", "dltt"]].sum(axis=1, min_count=1)

# ---------- FX to USD ----------
fx = pd.read_parquet(IN + "fx_monthly.parquet", columns=["datadate", "tocurm", "exratm"])
fx["datadate"] = pd.to_datetime(fx["datadate"]).astype("datetime64[ns]")
fx = fx[fx["tocurm"].isin(["USD", "CAD"])]
fxp = fx.pivot_table(index="datadate", columns="tocurm", values="exratm", aggfunc="last").sort_index()
fxp["usd_per_cad"] = fxp["USD"] / fxp["CAD"]
rate = fxp[["usd_per_cad"]].dropna().reset_index().rename(columns={"datadate": "fxdate"})

acc = acc.sort_values("datadate")
acc = pd.merge_asof(acc, rate.sort_values("fxdate"), left_on="datadate",
                    right_on="fxdate", direction="backward")
mult = np.where(acc["cur"] == "USD", 1.0,
                np.where(acc["cur"] == "CAD", acc["usd_per_cad"], np.nan))
acc["debt"] = acc["debt"] * mult

# ---------- eligibility windows ----------
acc["start"] = acc["datadate"].dt.to_period("M") + 6
rows = []
for k in range(12):
    t = acc[["GVKEY", "datadate", "debt"]].copy()
    t["mon"] = acc["start"] + k
    rows.append(t)
panel = pd.concat(rows, ignore_index=True)
panel = panel.sort_values(["GVKEY", "mon", "datadate"], kind="mergesort")
panel = panel.drop_duplicates(["GVKEY", "mon"], keep="last")  # newest fiscal year wins
panel = panel[["GVKEY", "mon", "debt"]]

# ---------- link to bonds ----------
lk = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
lk["cusip"] = lk["cusip"].astype(str).str.strip().str.upper()
lk["mon"] = pd.to_datetime(lk["date"]).dt.to_period("M")
lk["GVKEY"] = lk["gvkey"].astype("Int64")
m = lk.merge(panel.assign(GVKEY=panel["GVKEY"].astype("Int64")),
             on=["GVKEY", "mon"], how="left")
m = m.drop_duplicates(["cusip", "mon"])
m.loc[m["GVKEY"].isna(), "debt"] = np.nan

out = pd.DataFrame({
    "cusip": m["cusip"].astype(str).values,
    "date": m["mon"].dt.to_timestamp(how="end").dt.normalize().astype("datetime64[ns]").values,
    "value": m["debt"].astype("float64").values,
})

import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
