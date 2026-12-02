import numpy as np
import pandas as pd

IN = "/inputs/"
ITEMS = ["dlc", "dltt", "che", "invt", "mib", "pstk", "pstkl", "pstkrv"]


def norm(s):
    return s.astype("string").str.strip().str.upper()


def month_idx(dt):
    return dt.dt.year * 12 + dt.dt.month - 1


# ---------- accounting ----------
cols_main = ["GVKEY", "LINKPRIM", "datadate"] + ITEMS
am = pd.read_parquet(IN + "ccm_annual.parquet", columns=cols_main)
am["curncd"] = "USD"
ad = pd.read_parquet(IN + "ccm_annual_d1.parquet", columns=cols_main + ["curncd"])
ad["curncd"] = "CAD"  # file holds CAD reporters (curncd missing on 2 rows)

fx = pd.read_parquet(IN + "fx_monthly.parquet", columns=["datadate", "tocurm", "exratm"])
fx = fx[fx["tocurm"].isin(["USD", "CAD"])]
fxp = fx.pivot_table(index="datadate", columns="tocurm", values="exratm", aggfunc="last").sort_index()
fxp["cad_usd"] = fxp["USD"] / fxp["CAD"]  # USD per 1 CAD
fxp["cad_usd"] = fxp["cad_usd"].ffill().bfill()
cad_usd = fxp["cad_usd"]

ad["rate"] = ad["datadate"].map(cad_usd)
ad["rate"] = ad["rate"].fillna(cad_usd.iloc[-1] if len(cad_usd) else np.nan)
for c in ITEMS:
    ad[c] = ad[c] * ad["rate"]
ad = ad.drop(columns="rate")

acc = pd.concat([am, ad], ignore_index=True)
acc["datadate"] = pd.to_datetime(acc["datadate"])
acc["prim"] = acc["LINKPRIM"].map({"P": 0, "C": 1, "J": 2, "N": 3}).fillna(4)
acc["nn"] = acc[ITEMS].notna().sum(axis=1)
acc = acc.sort_values(["GVKEY", "datadate", "nn", "prim"], ascending=[True, True, False, True])
acc = acc.groupby(["GVKEY", "datadate"], as_index=False)[ITEMS].first()  # first non-null per item

pref = acc["pstkrv"].copy()
pref = pref.fillna(acc["pstkl"]).fillna(acc["pstk"])
debt = acc["dlc"].fillna(0) + acc["dltt"].fillna(0)
debt[acc["dlc"].isna() & acc["dltt"].isna()] = np.nan
acc["net_claims"] = (debt + acc["mib"].fillna(0) + pref.fillna(0)
                     - acc["che"] - acc["invt"].fillna(0))
acc = acc[["GVKEY", "datadate", "net_claims"]].copy()
acc["usable"] = month_idx(acc["datadate"]) + 6
acc = acc.sort_values(["usable", "GVKEY"]).reset_index(drop=True)
acc = acc.rename(columns={"GVKEY": "gvkey"})
acc["gvkey"] = acc["gvkey"].astype("int64")

# ---------- bond panel ----------
eq = pd.read_parquet(IN + "supplied_equity.parquet", columns=["cusip", "date", "mcap"])
eq["cusip"] = norm(eq["cusip"])
eq["date"] = pd.to_datetime(eq["date"]).astype("datetime64[ns]")
eq["m"] = month_idx(eq["date"])

lk = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey", "permno", "permco"])
lk["cusip"] = norm(lk["cusip"])
lk["m"] = month_idx(pd.to_datetime(lk["date"]))
lk = lk.drop(columns="date").drop_duplicates(["cusip", "m"])

eq = eq.drop_duplicates(["cusip", "date"])
df = eq.merge(lk, on=["cusip", "m"], how="left")

# ---------- company-level equity value ----------
mc = df.dropna(subset=["permco", "permno", "mcap"])[["permco", "permno", "m", "mcap"]].drop_duplicates(["permco", "permno", "m"])
g = mc.groupby(["permco", "m"])["mcap"]
cnt = g.transform("size")
multi = mc[cnt > 1]
if len(multi):
    same = multi.groupby(["permco", "m"])["mcap"].nunique().eq(1).mean()
else:
    same = 0.0
if same > 0.5:
    comp = mc.groupby(["permco", "m"])["mcap"].mean()   # already company-level
else:
    comp = mc.groupby(["permco", "m"])["mcap"].sum()
comp = comp.rename("me_co").reset_index()
df = df.merge(comp, on=["permco", "m"], how="left")
df["me"] = df["me_co"].where(df["permco"].notna(), df["mcap"])
df["me"] = df["me"] / 1000.0  # thousands -> millions USD
df.loc[~(df["me"] > 0), "me"] = np.nan

# ---------- attach latest eligible annual record ----------
has = df["gvkey"].notna()
left = df.loc[has, ["cusip", "date", "m", "gvkey", "me"]].copy()
left["gvkey"] = left["gvkey"].astype("int64")
left = left.sort_values("m")
mg = pd.merge_asof(left, acc[["gvkey", "usable", "net_claims"]], left_on="m", right_on="usable",
                   by="gvkey", direction="backward")
ok = mg["usable"].notna() & ((mg["m"] - mg["usable"]) <= 11)
mg["net_claims"] = mg["net_claims"].where(ok)
mg["value"] = (mg["me"] + mg["net_claims"]) / mg["me"]
mg["value"] = mg["value"].replace([np.inf, -np.inf], np.nan)

out = df[["cusip", "date"]].merge(mg[["cusip", "date", "value"]], on=["cusip", "date"], how="left")
out["value"] = out["value"].astype("float64")
out["cusip"] = out["cusip"].astype(str)
out = out.drop_duplicates(["cusip", "date"])

import os
os.makedirs("/output", exist_ok=True)
out[["cusip", "date", "value"]].to_parquet("/output/result.parquet", index=False)
