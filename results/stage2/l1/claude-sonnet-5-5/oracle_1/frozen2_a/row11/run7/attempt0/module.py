import numpy as np
import pandas as pd

IN = "/inputs/"

# ---------- annual accounts ----------
cols_main = ["GVKEY", "LINKPRIM", "datadate", "dlc", "dltt"]
a = pd.read_parquet(IN + "ccm_annual.parquet", columns=cols_main)
a["curncd"] = "USD"
a["src"] = 0
d = pd.read_parquet(IN + "ccm_annual_d1.parquet",
                    columns=cols_main + ["curncd"])
d["curncd"] = d["curncd"].fillna("CAD")
d["src"] = 1
acc = pd.concat([a, d], ignore_index=True)
acc["datadate"] = pd.to_datetime(acc["datadate"]).astype("datetime64[ns]")

# resolve duplicate rows per (GVKEY, datadate): most complete debt data,
# then primary link, then main (USD) file
prio = {"P": 0, "C": 1, "J": 2, "N": 3}
acc["pr"] = acc["LINKPRIM"].map(prio).fillna(4)
acc["nn"] = acc[["dlc", "dltt"]].notna().sum(axis=1)
acc = acc.sort_values(["GVKEY", "datadate", "src", "nn", "pr"],
                      ascending=[True, True, True, False, True])
# keep main-file rows over d1 rows: src ascending, then best row
acc = acc.drop_duplicates(["GVKEY", "datadate"], keep="first").copy()

# currency conversion to USD at the fiscal year-end
fx = pd.read_parquet(IN + "fx_monthly.parquet",
                     columns=["datadate", "tocurm", "exratm"])
fx["datadate"] = pd.to_datetime(fx["datadate"]).astype("datetime64[ns]")
fxp = (fx[fx["tocurm"].isin(["USD", "CAD"])]
       .pivot_table(index="datadate", columns="tocurm", values="exratm", aggfunc="last")
       .sort_index())
fxp["usd_per_cad"] = fxp["USD"] / fxp["CAD"]
fxr = fxp[["usd_per_cad"]].dropna().reset_index()
acc = acc.sort_values("datadate")
acc = pd.merge_asof(acc, fxr, on="datadate", direction="backward",
                    tolerance=pd.Timedelta(days=62))
rate = np.where(acc["curncd"] == "USD", 1.0, acc["usd_per_cad"])
debt = acc["dlc"].add(acc["dltt"], fill_value=0.0)
debt = debt.where(acc[["dlc", "dltt"]].notna().any(axis=1))
acc["debt"] = debt * rate

acc["start"] = (acc["datadate"].dt.year * 12 + acc["datadate"].dt.month - 1 + 6).astype("int64")
acc = acc[["GVKEY", "start", "datadate", "debt"]].sort_values(["start", "GVKEY"]).reset_index(drop=True)
acc["GVKEY"] = acc["GVKEY"].astype("int64")

# ---------- link ----------
lk = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
lk["cusip"] = lk["cusip"].astype(str).str.strip().str.upper()
lk["date"] = pd.to_datetime(lk["date"]).astype("datetime64[ns]") + pd.offsets.MonthEnd(0)
lk = lk.drop_duplicates(["cusip", "date"], keep="first").reset_index(drop=True)
lk["m"] = (lk["date"].dt.year * 12 + lk["date"].dt.month - 1).astype("int64")

has = lk["gvkey"].notna()
q = lk.loc[has, ["gvkey", "m"]].copy()
q["gvkey"] = q["gvkey"].astype("int64")
q["idx"] = q.index
q = q.sort_values("m")
mg = pd.merge_asof(q, acc.rename(columns={"GVKEY": "gvkey"}),
                   left_on="m", right_on="start", by="gvkey", direction="backward")
ok = (mg["m"] - mg["start"]) <= 11
mg["value"] = np.where(ok, mg["debt"], np.nan)

val = pd.Series(np.nan, index=lk.index)
val.loc[mg["idx"].values] = mg["value"].values
out = pd.DataFrame({"cusip": lk["cusip"].astype(str),
                    "date": lk["date"].astype("datetime64[ns]"),
                    "value": val.astype("float64").values})

import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
