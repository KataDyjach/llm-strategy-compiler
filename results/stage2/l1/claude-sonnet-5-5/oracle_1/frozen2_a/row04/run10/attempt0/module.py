import numpy as np
import pandas as pd

IN = "/inputs/"

# ---------- bond panel: link + equity ----------
link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey", "permno", "permco"])
link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
link["m"] = link["date"].values.astype("datetime64[M]")
link = link.drop_duplicates(["cusip", "m"])

eq = pd.read_parquet(IN + "supplied_equity.parquet", columns=["cusip", "date", "mcap"])
eq["cusip"] = eq["cusip"].astype(str).str.strip().str.upper()
eq["m"] = eq["date"].values.astype("datetime64[M]")
eq = eq.drop_duplicates(["cusip", "m"])

df = link.merge(eq[["cusip", "m", "mcap"]], on=["cusip", "m"], how="left")

# Company market cap: sum over distinct permnos (share classes) in a permco-month
pc = df.loc[df["permco"].notna() & df["permno"].notna() & df["mcap"].notna(),
            ["permco", "permno", "m", "mcap"]]
pc = pc.drop_duplicates(["permco", "permno", "m"])
firm_mcap = pc.groupby(["permco", "m"], as_index=False)["mcap"].sum().rename(columns={"mcap": "firm_mcap"})
df = df.merge(firm_mcap, on=["permco", "m"], how="left")
df["mcap_musd"] = df["firm_mcap"] / 1000.0  # thousands USD -> millions USD
df.loc[~(df["mcap_musd"] > 0), "mcap_musd"] = np.nan

# ---------- annual accounts ----------
cols = ["seq", "ceq", "pstk", "at", "lt", "mib"]
a1 = pd.read_parquet(IN + "ccm_annual.parquet", columns=["GVKEY", "LINKPRIM", "datadate"] + cols)
a1["cur"] = "USD"
a2 = pd.read_parquet(IN + "ccm_annual_d1.parquet", columns=["GVKEY", "LINKPRIM", "datadate", "curncd"] + cols)
a2["cur"] = a2["curncd"].fillna("CAD")
a2 = a2.drop(columns="curncd")
a1["src"] = 0
a2["src"] = 1
a = pd.concat([a1, a2], ignore_index=True)
prio = {"P": 0, "C": 1, "J": 2, "N": 3}
a["pr"] = a["LINKPRIM"].map(prio).fillna(4)
a = a.sort_values(["GVKEY", "datadate", "src", "pr"], kind="mergesort")
# first non-missing per item within gvkey-datadate (USD file preferred)
g = a.groupby(["GVKEY", "datadate"], as_index=False).first()

# book equity including preferred
be = g["seq"].copy()
be = be.fillna(g["ceq"] + g["pstk"])
be = be.fillna(g["at"] - g["lt"] - g["mib"].fillna(0.0))
g["be"] = be

# FX to USD
fx = pd.read_parquet(IN + "fx_monthly.parquet", columns=["datadate", "tocurm", "exratm"])
fx = fx[fx["tocurm"].isin(["USD", "CAD"])]
fxp = fx.pivot_table(index="datadate", columns="tocurm", values="exratm", aggfunc="first")
fxp["CADUSD"] = fxp["USD"] / fxp["CAD"]
fxr = fxp["CADUSD"].dropna()
g["rate"] = np.where(g["cur"] == "USD", 1.0, g["datadate"].map(fxr))
g.loc[(g["cur"] != "USD") & g["rate"].isna(), "rate"] = np.nan
g["be_musd"] = g["be"] * g["rate"]

g["ym"] = pd.to_datetime(g["datadate"]).values.astype("datetime64[M]")
g = g.dropna(subset=["be_musd"]) if False else g  # keep records even if BE missing (newer record wins)

# expand each record to its usable months (offset 6..17)
rows = []
for k in range(6, 18):
    t = g[["GVKEY", "datadate", "ym", "be_musd"]].copy()
    t["m"] = t["ym"] + np.timedelta64(0, "M") if False else (t["ym"].astype("datetime64[M]") + k)
    rows.append(t)
ex = pd.concat(rows, ignore_index=True)
ex = ex.sort_values(["GVKEY", "m", "ym"]).drop_duplicates(["GVKEY", "m"], keep="last")
ex = ex[["GVKEY", "m", "be_musd"]].rename(columns={"GVKEY": "gvkey"})

df["gvkey"] = df["gvkey"].astype("Int64")
ex["gvkey"] = ex["gvkey"].astype("Int64")
df = df.merge(ex, on=["gvkey", "m"], how="left")

df["value"] = (df["be_musd"] / df["mcap_musd"]).astype("float64")
df.loc[~np.isfinite(df["value"]), "value"] = np.nan
df.loc[df["gvkey"].isna() | df["permco"].isna(), "value"] = np.nan

df["date"] = (df["m"].astype("datetime64[M]") + 1).astype("datetime64[D]") - np.timedelta64(1, "D")
df["date"] = df["date"].astype("datetime64[ns]")
out = df[["cusip", "date", "value"]].drop_duplicates(["cusip", "date"])

import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
