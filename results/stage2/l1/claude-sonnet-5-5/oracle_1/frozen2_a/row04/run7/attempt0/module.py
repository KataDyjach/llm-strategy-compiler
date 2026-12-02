import numpy as np
import pandas as pd

IN = "/inputs/"

def norm(s):
    return s.astype("string").str.strip().str.upper()

# ---------- bond-month keys and links ----------
link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
link["cusip"] = norm(link["cusip"])
link["date"] = pd.to_datetime(link["date"]).dt.to_period("M").dt.to_timestamp("M")
link["mi"] = link["date"].dt.year * 12 + link["date"].dt.month
link = link.drop_duplicates(["cusip", "date"])

eq = pd.read_parquet(IN + "supplied_equity.parquet", columns=["cusip", "date", "mcap"])
eq["cusip"] = norm(eq["cusip"])
eq["date"] = pd.to_datetime(eq["date"]).dt.to_period("M").dt.to_timestamp("M")
eq = eq.drop_duplicates(["cusip", "date"])

# ---------- annual accounts ----------
cols = ["GVKEY", "LINKPRIM", "datadate", "at", "ceq", "lt", "mib", "pstk", "seq"]
a1 = pd.read_parquet(IN + "ccm_annual.parquet", columns=cols)
a1["curncd"] = "USD"
a2 = pd.read_parquet(IN + "ccm_annual_d1.parquet", columns=cols + ["curncd"])
a2["curncd"] = "CAD"  # file is entirely CAD reporters (curncd missing on 2 rows)
acc = pd.concat([a1, a2], ignore_index=True)
acc["datadate"] = pd.to_datetime(acc["datadate"])
acc["datadate"] = acc["datadate"].dt.to_period("M").dt.to_timestamp("M")

# book equity including preferred stock
be = acc["seq"]
be = be.where(be.notna(), acc["ceq"] + acc["pstk"].fillna(0).where(acc["ceq"].notna()))
be = be.where(be.notna(), acc["at"] - acc["lt"] - acc["mib"].fillna(0))
acc["be"] = be

# FX to USD (USD per unit of reporting currency)
fx = pd.read_parquet(IN + "fx_monthly.parquet", columns=["datadate", "tocurm", "exratm"])
fx["datadate"] = pd.to_datetime(fx["datadate"]).dt.to_period("M").dt.to_timestamp("M")
fx = fx[fx["tocurm"].isin(["USD", "CAD"])].drop_duplicates(["datadate", "tocurm"])
fxw = fx.pivot(index="datadate", columns="tocurm", values="exratm").sort_index()
cad_usd = (fxw["USD"] / fxw["CAD"]).dropna().rename("fxrate").reset_index()
acc = acc.sort_values("datadate")
acc = pd.merge_asof(acc, cad_usd, on="datadate", direction="backward")
acc["fxrate"] = np.where(acc["curncd"] == "USD", 1.0, acc["fxrate"])
acc["be_usd"] = acc["be"] * acc["fxrate"]

# one record per gvkey / datadate: prefer complete, then primary link
rank = acc["LINKPRIM"].map({"P": 0, "C": 1, "J": 2, "N": 3}).fillna(4)
acc["_nn"] = (~acc["be_usd"].isna()).astype(int)
acc["_r"] = rank
acc = acc.sort_values(["GVKEY", "datadate", "_nn", "_r"], ascending=[True, True, False, True])
acc = acc.drop_duplicates(["GVKEY", "datadate"])[["GVKEY", "datadate", "be_usd"]]

# usable window: months 6..17 after fiscal year end
acc["mi0"] = acc["datadate"].dt.year * 12 + acc["datadate"].dt.month
parts = []
for k in range(6, 18):
    t = acc[["GVKEY", "datadate", "be_usd"]].copy()
    t["mi"] = acc["mi0"] + k
    parts.append(t)
use = pd.concat(parts, ignore_index=True)
use = use.sort_values(["GVKEY", "mi", "datadate"]).drop_duplicates(["GVKEY", "mi"], keep="last")
use = use[["GVKEY", "mi", "be_usd"]].rename(columns={"GVKEY": "gvkey"})

# ---------- assemble ----------
df = link.merge(eq[["cusip", "date", "mcap"]], on=["cusip", "date"], how="left")
df["gvkey"] = df["gvkey"].astype("Int64")
df_ok = df["gvkey"].notna()
df["gvkey_i"] = df["gvkey"].astype("float64")
use["gvkey"] = use["gvkey"].astype("float64")
df = df.merge(use.rename(columns={"gvkey": "gvkey_i"}), on=["gvkey_i", "mi"], how="left")

mcap_m = df["mcap"] / 1000.0  # thousands USD -> millions USD
val = df["be_usd"] / mcap_m.where(mcap_m > 0)
val = val.where(df_ok.values)
out = pd.DataFrame({
    "cusip": df["cusip"].astype(str),
    "date": pd.to_datetime(df["date"]).astype("datetime64[ns]"),
    "value": val.astype("float64").replace([np.inf, -np.inf], np.nan),
})
out = out.drop_duplicates(["cusip", "date"])

import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
