import numpy as np
import pandas as pd

IN = "/inputs/"
cols = ["at", "ceq", "lt", "mib", "pstk", "seq"]

# ---------- annual accounts ----------
a1 = pd.read_parquet(IN + "ccm_annual.parquet",
                     columns=["GVKEY", "LINKPRIM", "datadate"] + cols)
a1["curncd"] = "USD"
a2 = pd.read_parquet(IN + "ccm_annual_d1.parquet",
                     columns=["GVKEY", "LINKPRIM", "datadate", "curncd"] + cols)
a2["curncd"] = a2["curncd"].fillna("CAD")
a = pd.concat([a1, a2], ignore_index=True)
a["datadate"] = pd.to_datetime(a["datadate"])
a["gvkey"] = a["GVKEY"].astype("int64")

# book equity including preferred stock
be = a["seq"].copy()
alt1 = a["ceq"] + a["pstk"].fillna(0)
be = be.fillna(alt1)
alt2 = a["at"] - a["lt"] - a["mib"].fillna(0)
be = be.fillna(alt2)
a["be"] = be

# FX to USD
fx = pd.read_parquet(IN + "fx_monthly.parquet", columns=["datadate", "tocurm", "exratm"])
fx["datadate"] = pd.to_datetime(fx["datadate"])
usd = fx[fx.tocurm == "USD"][["datadate", "exratm"]].rename(columns={"exratm": "usd"})
cad = fx[fx.tocurm == "CAD"][["datadate", "exratm"]].rename(columns={"exratm": "cad"})
r = usd.merge(cad, on="datadate", how="inner").sort_values("datadate")
r["cad_usd"] = r["usd"] / r["cad"]
r = r[["datadate", "cad_usd"]].dropna()
a = a.sort_values("datadate")
a = pd.merge_asof(a, r, on="datadate", direction="backward")
rate = np.where(a["curncd"] == "USD", 1.0, a["cad_usd"])
a["be_usd"] = a["be"] * rate
a.loc[(a["curncd"] != "USD") & (a["cad_usd"].isna()), "be_usd"] = np.nan

# dedupe gvkey, datadate
a["nn"] = a[cols].notna().sum(axis=1)
a["bok"] = a["be_usd"].notna().astype(int)
a["pr"] = a["LINKPRIM"].map({"P": 0, "C": 1, "J": 2, "N": 3}).fillna(4)
a = a.sort_values(["gvkey", "datadate", "bok", "nn", "pr"],
                  ascending=[True, True, False, False, True])
a = a.drop_duplicates(["gvkey", "datadate"], keep="first")
a["use_mi"] = a["datadate"].dt.year * 12 + a["datadate"].dt.month - 1 + 6
acc = a[["gvkey", "use_mi", "be_usd"]].sort_values("use_mi").reset_index(drop=True)

# ---------- link + equity ----------
lk = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey", "permno", "permco"])
lk["cusip"] = lk["cusip"].astype(str).str.strip().str.upper()
lk["mi"] = lk["date"].dt.year * 12 + lk["date"].dt.month - 1
lk = lk.drop_duplicates(["cusip", "mi"])

eq = pd.read_parquet(IN + "supplied_equity.parquet", columns=["cusip", "date", "mcap"])
eq["cusip"] = eq["cusip"].astype(str).str.strip().str.upper()
eq["mi"] = eq["date"].dt.year * 12 + eq["date"].dt.month - 1
eq["date"] = (eq["date"].dt.to_period("M").dt.to_timestamp("M")).astype("datetime64[ns]")
eq = eq.drop_duplicates(["cusip", "mi"])

df = eq.merge(lk[["cusip", "mi", "gvkey", "permco"]], on=["cusip", "mi"], how="left")
df.loc[~(df["mcap"] > 0), "mcap"] = np.nan

# company market cap: sum over distinct security caps within a permco-month
pc = df[df["permco"].notna() & df["mcap"].notna()][["permco", "mi", "mcap"]].drop_duplicates()
comp = pc.groupby(["permco", "mi"], as_index=False)["mcap"].sum().rename(columns={"mcap": "comp_mcap"})
df = df.merge(comp, on=["permco", "mi"], how="left")
df["comp"] = df["comp_mcap"].fillna(df["mcap"])
df["comp_m"] = df["comp"] / 1000.0  # thousands USD -> millions USD

# ---------- attach accounts ----------
has = df[df["gvkey"].notna()].copy()
has["gvkey"] = has["gvkey"].astype("int64")
has = has.sort_values("mi")
m = pd.merge_asof(has, acc, left_on="mi", right_on="use_mi", by="gvkey", direction="backward")
m["be_usd"] = m["be_usd"].where((m["mi"] - m["use_mi"]) <= 11)
m["value"] = m["be_usd"] / m["comp_m"]
m["value"] = m["value"].replace([np.inf, -np.inf], np.nan)

out = df[["cusip", "date", "mi"]].merge(m[["cusip", "mi", "value"]], on=["cusip", "mi"], how="left")
out = out[["cusip", "date", "value"]].drop_duplicates(["cusip", "date"])
out["value"] = out["value"].astype("float64")
out["date"] = pd.to_datetime(out["date"]).astype("datetime64[ns]")

import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
