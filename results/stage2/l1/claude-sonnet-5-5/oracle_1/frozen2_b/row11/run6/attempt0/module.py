import pandas as pd
import numpy as np

IN = "/inputs/"

# ---------- annual accounts ----------
main = pd.read_parquet(IN + "ccm_annual.parquet",
                       columns=["GVKEY", "datadate", "fyear", "cogs", "xt", "dlc", "dltt"])
main["curncd"] = "USD"
main["ford"] = np.arange(len(main))
d1 = pd.read_parquet(IN + "ccm_annual_d1.parquet",
                     columns=["GVKEY", "datadate", "fyear", "curncd", "cogs", "xt", "dlc", "dltt"])
d1["curncd"] = d1["curncd"].fillna("CAD")  # the D1 family reports in CAD
d1["ford"] = np.arange(len(d1))

d1_keys = set(d1["GVKEY"].unique())
main = main[~main["GVKEY"].isin(d1_keys)]
acc = pd.concat([main, d1], ignore_index=True)
acc["datadate"] = pd.to_datetime(acc["datadate"])
acc["prio"] = np.where(acc["cogs"].notna(), 0, np.where(acc["xt"].notna(), 1, 2))
acc = acc.sort_values(["GVKEY", "fyear", "prio", "datadate", "ford"], kind="mergesort")

g = acc.groupby(["GVKEY", "fyear"], sort=False)
comb = g[["dlc", "dltt", "curncd"]].first()   # first observed value per item
comb["datadate"] = g["datadate"].max()        # dated at the latest datadate
comb = comb.reset_index()

# ---------- FX ----------
fx = pd.read_parquet(IN + "fx_monthly.parquet", columns=["datadate", "tocurm", "exratm"])
fx = fx[fx["exratm"].notna()].copy()
fx["ym"] = fx["datadate"].str[:7]
fxf = fx.groupby(["ym", "tocurm"], sort=False)["exratm"].first().unstack()
usd = fxf["USD"] if "USD" in fxf.columns else pd.Series(dtype=float)

comb["ym"] = comb["datadate"].dt.strftime("%Y-%m")
def rate(row_ym, cur):
    pass
usd_q = comb["ym"].map(usd)
cur_q = pd.Series(np.nan, index=comb.index)
for c in comb["curncd"].dropna().unique():
    if c == "USD":
        continue
    if c in fxf.columns:
        m = comb["curncd"] == c
        cur_q[m] = comb.loc[m, "ym"].map(fxf[c])
fxrate = usd_q / cur_q
fxrate = np.where(comb["curncd"] == "USD", 1.0, fxrate)
comb["fx"] = fxrate

# ---------- debt ----------
dsum = comb[["dlc", "dltt"]].sum(axis=1, min_count=1)
comb["debt"] = dsum * comb["fx"]

# availability
comb["avail"] = comb["datadate"].dt.year * 12 + comb["datadate"].dt.month - 1 + 6
rec = comb[["GVKEY", "fyear", "avail", "debt"]].sort_values(["GVKEY", "avail", "fyear"])
rec = rec.drop_duplicates(["GVKEY", "avail"], keep="last")
rec = rec.rename(columns={"avail": "mi_av"})
rec["mi"] = rec["mi_av"]
rec = rec.sort_values("mi").reset_index(drop=True)

# ---------- link ----------
lk = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
lk["cusip"] = lk["cusip"].astype(str).str.strip().str.upper()
lk["date"] = pd.to_datetime(lk["date"]) + pd.offsets.MonthEnd(0)
lk = lk.drop_duplicates(["cusip", "date"], keep="first").reset_index(drop=True)
lk["mi"] = lk["date"].dt.year * 12 + lk["date"].dt.month - 1

pairs = lk.loc[lk["gvkey"].notna(), ["gvkey", "mi"]].drop_duplicates()
pairs["GVKEY"] = pairs["gvkey"].astype("int64")
pairs = pairs[["GVKEY", "mi"]].sort_values("mi").reset_index(drop=True)

mg = pd.merge_asof(pairs, rec[["GVKEY", "mi", "mi_av", "debt"]].rename(columns={"mi": "mi_r"}),
                   left_on="mi", right_on="mi_r", by="GVKEY", direction="backward")
ok = mg["mi_av"].notna() & (mg["mi"] <= mg["mi_av"] + 11)
mg["value"] = np.where(ok, mg["debt"], np.nan)
mg = mg[["GVKEY", "mi", "value"]]

lk["GVKEY"] = lk["gvkey"].astype("Int64")
lkv = lk[lk["GVKEY"].notna()].copy()
lkv["GVKEY"] = lkv["GVKEY"].astype("int64")
lkv = lkv.merge(mg, on=["GVKEY", "mi"], how="left")
lk = lk.merge(lkv[["cusip", "date", "value"]], on=["cusip", "date"], how="left")

out = lk[["cusip", "date", "value"]].copy()
out["value"] = out["value"].astype("float64")
out["date"] = out["date"].astype("datetime64[ns]")
import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
