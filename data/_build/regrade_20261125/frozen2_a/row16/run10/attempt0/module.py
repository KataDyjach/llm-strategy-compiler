import numpy as np
import pandas as pd

IN = "/inputs/"

def norm(s):
    return s.astype("string").str.strip().str.upper()

def mkey(dt):
    dt = pd.to_datetime(dt)
    return (dt.dt.year * 12 + dt.dt.month - 1).astype("int64")

# ---------------- bond-month keys ----------------
link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey", "permno", "permco"])
link["cusip"] = norm(link["cusip"])
link["date"] = pd.to_datetime(link["date"]).astype("datetime64[ns]")
link["mk"] = mkey(link["date"])
link["date"] = link["date"] + pd.offsets.MonthEnd(0)
link = link.drop_duplicates(["cusip", "mk"])

eq = pd.read_parquet(IN + "supplied_equity.parquet", columns=["cusip", "date", "mcap"])
eq["cusip"] = norm(eq["cusip"])
eq["date"] = pd.to_datetime(eq["date"]).astype("datetime64[ns]")
eq["mk"] = mkey(eq["date"])
eq = eq.drop_duplicates(["cusip", "mk"])[["cusip", "mk", "mcap"]]

df = link.merge(eq, on=["cusip", "mk"], how="left")
del eq, link
df["mcap"] = df["mcap"].astype(float)
df.loc[df["mcap"] <= 0, "mcap"] = np.nan

# company-level equity value: sum over distinct permnos of the permco
has = df["permco"].notna() & df["permno"].notna() & df["mcap"].notna()
pn = (df[has].groupby(["permco", "permno", "mk"], as_index=False)["mcap"].mean())
co = pn.groupby(["permco", "mk"], as_index=False)["mcap"].sum().rename(columns={"mcap": "co_mcap"})
df = df.merge(co, on=["permco", "mk"], how="left")
df["E"] = df["co_mcap"].where(df["co_mcap"].notna(), df["mcap"]) / 1000.0  # millions USD

# ---------------- annual accounts ----------------
cols = ["GVKEY", "LINKPRIM", "datadate", "at", "che", "dlc", "dltt", "invt", "mib", "pstk", "pstkl", "pstkrv"]
a1 = pd.read_parquet(IN + "ccm_annual.parquet", columns=cols)
a1["curncd"] = "USD"
a2 = pd.read_parquet(IN + "ccm_annual_d1.parquet", columns=cols + ["curncd"])
a2["curncd"] = a2["curncd"].fillna("CAD")
a = pd.concat([a1, a2], ignore_index=True)
del a1, a2

vals = ["at", "che", "dlc", "dltt", "invt", "mib", "pstk", "pstkl", "pstkrv"]
a["nn"] = a[vals].notna().sum(axis=1)
a["prio"] = a["LINKPRIM"].map({"P": 0, "C": 1, "J": 2, "N": 3}).fillna(4)
a["usd_first"] = (a["curncd"] != "USD").astype(int)
a = a.sort_values(["GVKEY", "datadate", "nn", "prio"], ascending=[True, True, False, True])
a = a.drop_duplicates(["GVKEY", "datadate"], keep="first")

# fx conversion to USD
fx = pd.read_parquet(IN + "fx_monthly.parquet", columns=["datadate", "tocurm", "exratm"])
fx = fx[fx["tocurm"].isin(["USD", "CAD"])]
fx["mk"] = mkey(pd.to_datetime(fx["datadate"]))
fxp = fx.pivot_table(index="mk", columns="tocurm", values="exratm", aggfunc="last").sort_index()
fxp = fxp.reindex(range(fxp.index.min(), fxp.index.max() + 1)).ffill()
usd_per_cad = (fxp["USD"] / fxp["CAD"])

a["dd"] = pd.to_datetime(a["datadate"])
a["dmk"] = mkey(a["dd"])
rate = np.where(a["curncd"] == "USD", 1.0, a["dmk"].map(usd_per_cad).values)
for c in vals:
    a[c] = a[c] * rate

pref = a["pstkrv"].where(a["pstkrv"].notna(), a["pstkl"].where(a["pstkl"].notna(), a["pstk"]))
debt = a["dlc"].fillna(0) + a["dltt"].fillna(0)
debt = debt.where(a["dlc"].notna() | a["dltt"].notna())
a["nonEq"] = debt + a["mib"].fillna(0) + pref.fillna(0) - a["che"] - a["invt"].fillna(0)
a = a[a["at"].notna() | debt.notna()]
a["start"] = a["dmk"] + 6
a["end"] = a["start"] + 12   # exclusive
acc = a[["GVKEY", "start", "end", "nonEq"]].dropna(subset=["nonEq"]).copy()
acc = acc.rename(columns={"GVKEY": "gvkey"})
acc["gvkey"] = acc["gvkey"].astype("int64")
acc = acc.sort_values("start")

# ---------------- match latest eligible record ----------------
d = df[["cusip", "date", "mk", "gvkey", "E"]].copy()
ok = d["gvkey"].notna()
d["gv"] = d["gvkey"].fillna(-1).astype("int64")
d = d.sort_values("mk")
acc2 = acc.rename(columns={"gvkey": "gv"})
m = pd.merge_asof(d, acc2, left_on="mk", right_on="start", by="gv", direction="backward")
m.loc[~ok.reindex(m.index).fillna(False).values if False else (m["gv"] == -1), "nonEq"] = np.nan
elig = m["mk"] < m["end"]
nonEq = m["nonEq"].where(elig)
m["value"] = (m["E"] + nonEq) / m["E"]
m.loc[~np.isfinite(m["value"]), "value"] = np.nan

out = m[["cusip", "date", "value"]].copy()
out["cusip"] = out["cusip"].astype(str)
out["date"] = pd.to_datetime(out["date"]).astype("datetime64[ns]")
out["value"] = out["value"].astype("float64")
out = out.drop_duplicates(["cusip", "date"])

import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
