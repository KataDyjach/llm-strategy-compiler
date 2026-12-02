import numpy as np
import pandas as pd

IN = "/inputs/"
cols = ["GVKEY", "LINKPRIM", "datadate", "at", "lt", "mib", "ceq", "pstk", "seq"]
valcols = ["at", "lt", "mib", "ceq", "pstk", "seq"]

# ---------- annual accounts ----------
a = pd.read_parquet(IN + "ccm_annual.parquet", columns=cols)
a["curncd"] = "USD"
d = pd.read_parquet(IN + "ccm_annual_d1.parquet", columns=cols + ["curncd"])
d["curncd"] = d["curncd"].fillna("CAD")
acc = pd.concat([a, d], ignore_index=True)
acc["GVKEY"] = acc["GVKEY"].astype("int64")
acc["prio"] = acc["LINKPRIM"].map({"P": 0, "C": 1, "J": 2, "N": 3}).fillna(4)
acc = acc.sort_values(["GVKEY", "datadate", "prio"], kind="mergesort")
# coalesce duplicate rows: first non-missing value per item (preferring primary links)
acc = acc.groupby(["GVKEY", "datadate"], as_index=False).agg(
    {**{c: "first" for c in valcols}, "curncd": "first"})

# book equity including preferred stock
be = acc["seq"]
be = be.fillna(acc["ceq"] + acc["pstk"])
be = be.fillna(acc["at"] - acc["lt"] - acc["mib"].fillna(0).where(acc["mib"].notna(), 0))
acc["be"] = be

# currency conversion to USD
fx = pd.read_parquet(IN + "fx_monthly.parquet", columns=["datadate", "tocurm", "exratm"])
fx = fx[fx["tocurm"].isin(["USD", "CAD"])]
fxp = fx.pivot_table(index="datadate", columns="tocurm", values="exratm", aggfunc="first")
cad_usd = (fxp["USD"] / fxp["CAD"]).rename("cad_usd").reset_index()
acc = acc.merge(cad_usd, on="datadate", how="left")
rate = np.where(acc["curncd"] == "USD", 1.0, acc["cad_usd"])
acc["be_usd"] = acc["be"] * rate

dd = pd.to_datetime(acc["datadate"])
acc["start"] = (dd.dt.year * 12 + dd.dt.month - 1 + 6).astype("int64")
acc = acc.dropna(subset=["be_usd"])
acc = acc[["GVKEY", "start", "be_usd"]].rename(columns={"GVKEY": "gvkey"})
acc = acc.sort_values(["start", "gvkey"]).reset_index(drop=True)

# ---------- bond-month panel ----------
lk = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
lk["cusip"] = lk["cusip"].astype(str).str.strip().str.upper()
lk["m"] = (lk["date"].dt.year * 12 + lk["date"].dt.month - 1).astype("int64")

eq = pd.read_parquet(IN + "supplied_equity.parquet", columns=["cusip", "date", "mcap"])
eq["cusip"] = eq["cusip"].astype(str).str.strip().str.upper()
eq["m"] = (eq["date"].dt.year * 12 + eq["date"].dt.month - 1).astype("int64")
eq = eq.drop_duplicates(["cusip", "m"])[["cusip", "m", "mcap"]]

lk = lk.drop_duplicates(["cusip", "m"])
df = lk[["cusip", "m", "gvkey"]].merge(eq, on=["cusip", "m"], how="left")

has = df["gvkey"].notna()
left = df[has].copy()
left["gvkey"] = left["gvkey"].astype("int64")
left = left.sort_values(["m", "gvkey"])
left["_i"] = np.arange(len(left))
mg = pd.merge_asof(left, acc, left_on="m", right_on="start", by="gvkey",
                   direction="backward")
mg["be_usd"] = mg["be_usd"].where(mg["m"] <= mg["start"] + 11)
left = mg

mcap_m = left["mcap"] / 1000.0  # thousands USD -> millions USD
mcap_m = mcap_m.where(mcap_m > 0)
left["value"] = left["be_usd"] / mcap_m

out = df[["cusip", "m"]].merge(left[["cusip", "m", "value"]], on=["cusip", "m"], how="left")
out["date"] = (pd.to_datetime(dict(year=out["m"] // 12, month=out["m"] % 12 + 1, day=1))
               + pd.offsets.MonthEnd(0))
out["value"] = out["value"].astype("float64").replace([np.inf, -np.inf], np.nan)
out = out[["cusip", "date", "value"]].drop_duplicates(["cusip", "date"])

import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
