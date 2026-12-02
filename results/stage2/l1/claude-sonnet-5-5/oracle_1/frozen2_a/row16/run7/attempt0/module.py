import numpy as np
import pandas as pd

IN = "/inputs/"

# ---------- bond-month keys, link, equity ----------
link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey", "permno", "permco"])
link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
link["ym"] = link["date"].dt.year.astype("int64") * 12 + (link["date"].dt.month.astype("int64") - 1)
link = link.drop(columns="date")

eq = pd.read_parquet(IN + "supplied_equity.parquet", columns=["cusip", "date", "mcap"])
eq["cusip"] = eq["cusip"].astype(str).str.strip().str.upper()
eq["ym"] = eq["date"].dt.year.astype("int64") * 12 + (eq["date"].dt.month.astype("int64") - 1)
eq = eq.drop(columns="date")
eq = eq.groupby(["cusip", "ym"], as_index=False)["mcap"].mean()

df = link.drop_duplicates(["cusip", "ym"]).merge(eq, on=["cusip", "ym"], how="left")
df["mcap"] = df["mcap"].where(df["mcap"] > 0)

# company-level market equity: sum over distinct permnos of the permco
pp = df.dropna(subset=["permco", "permno", "mcap"])
pp = pp.groupby(["permco", "permno", "ym"], as_index=False)["mcap"].mean()
co = pp.groupby(["permco", "ym"], as_index=False)["mcap"].sum().rename(columns={"mcap": "me_co"})
df["permco"] = df["permco"].astype("Int64")
co["permco"] = co["permco"].astype("Int64")
df = df.merge(co, on=["permco", "ym"], how="left")
df["me"] = df["me_co"] / 1000.0  # thousands -> millions USD

# ---------- annual accounts ----------
cols = ["dlc", "dltt", "mib", "pstk", "pstkl", "pstkrv", "che", "invt"]
a1 = pd.read_parquet(IN + "ccm_annual.parquet", columns=["GVKEY", "LINKPRIM", "datadate"] + cols)
a1["curncd"] = "USD"
a2 = pd.read_parquet(IN + "ccm_annual_d1.parquet", columns=["GVKEY", "LINKPRIM", "datadate", "curncd"] + cols)
a2["curncd"] = a2["curncd"].fillna("CAD")

fx = pd.read_parquet(IN + "fx_monthly.parquet", columns=["datadate", "tocurm", "exratm"])
fx = fx[fx["tocurm"].isin(["USD", "CAD"])]
fxp = fx.pivot_table(index="datadate", columns="tocurm", values="exratm", aggfunc="first")
fxp["cad_usd"] = fxp["USD"] / fxp["CAD"]
rate = fxp["cad_usd"]
a2["rate"] = a2["datadate"].map(rate)
for c in cols:
    a2[c] = a2[c] * a2["rate"]
a2 = a2.drop(columns="rate")

acc = pd.concat([a1, a2], ignore_index=True)
prio = {"P": 0, "C": 1, "J": 2, "N": 3}
acc["pr"] = acc["LINKPRIM"].map(prio).fillna(4)
acc = acc.sort_values(["GVKEY", "datadate", "pr"], kind="mergesort")
acc = acc.groupby(["GVKEY", "datadate"], as_index=False)[cols].first()  # first non-null per item

pref = acc["pstkrv"].fillna(acc["pstkl"]).fillna(acc["pstk"]).fillna(0.0)
debt = acc[["dlc", "dltt"]].sum(axis=1, min_count=1)
acc["numx"] = debt + acc["mib"].fillna(0.0) + pref - acc["che"].fillna(0.0) - acc["invt"].fillna(0.0)

dd = pd.to_datetime(acc["datadate"])
acc["start"] = (dd.dt.year * 12 + dd.dt.month - 1 + 6).astype("int64")
acc = acc[["GVKEY", "start", "numx"]].dropna(subset=["numx"]) if False else acc[["GVKEY", "start", "numx"]]
acc = acc.sort_values(["start", "GVKEY"]).rename(columns={"GVKEY": "gvkey"})
acc["gvkey"] = acc["gvkey"].astype("int64")

# ---------- as-of match ----------
keys = df.dropna(subset=["gvkey"])[["gvkey", "ym"]].drop_duplicates()
keys["gvkey"] = keys["gvkey"].astype("int64")
keys = keys.sort_values("ym")
m = pd.merge_asof(keys, acc, left_on="ym", right_on="start", by="gvkey", direction="backward")
m.loc[(m["ym"] - m["start"]) > 11, "numx"] = np.nan
m = m[["gvkey", "ym", "numx"]]

df["gvkey"] = df["gvkey"].astype("Int64")
df = df.merge(m.assign(gvkey=m["gvkey"].astype("Int64")), on=["gvkey", "ym"], how="left")

df["value"] = (df["me"] + df["numx"]) / df["me"]
df.loc[df["gvkey"].isna() | df["permco"].isna(), "value"] = np.nan
df["value"] = df["value"].replace([np.inf, -np.inf], np.nan).astype("float64")

df["date"] = (pd.to_datetime(
    {"year": df["ym"] // 12, "month": df["ym"] % 12 + 1, "day": 1}
) + pd.offsets.MonthEnd(0)).astype("datetime64[ns]")

out = df[["cusip", "date", "value"]].drop_duplicates(["cusip", "date"])
import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
