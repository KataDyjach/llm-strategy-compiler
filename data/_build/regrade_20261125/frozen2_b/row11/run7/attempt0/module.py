import numpy as np
import pandas as pd

IN = "/inputs/"

def midx(s):
    d = pd.to_datetime(s)
    return (d.dt.year * 12 + d.dt.month - 1).astype("int64")

# ---------- annual records ----------
main = pd.read_parquet(IN + "ccm_annual.parquet",
                       columns=["GVKEY", "datadate", "fyear", "cogs", "xt", "dlc", "dltt"])
d1 = pd.read_parquet(IN + "ccm_annual_d1.parquet",
                     columns=["GVKEY", "datadate", "fyear", "curncd", "cogs", "xt", "dlc", "dltt"])
main["curncd"] = "USD"
d1_keys = set(d1["GVKEY"].unique())
main = main[~main["GVKEY"].isin(d1_keys)]
main["ford"] = np.arange(len(main))
d1["ford"] = np.arange(len(d1))
main["fam"] = 0
d1["fam"] = 1
a = pd.concat([main, d1], ignore_index=True)
a["datadate"] = pd.to_datetime(a["datadate"])
a["prio"] = np.where(a["cogs"].notna(), 0, np.where(a["xt"].notna(), 1, 2))
a = a.sort_values(["GVKEY", "fyear", "prio", "datadate", "fam", "ford"], kind="mergesort")
g = a.groupby(["GVKEY", "fyear"], sort=False)
comb = g[["dlc", "dltt", "curncd"]].first()
comb["datadate"] = g["datadate"].max()
comb = comb.reset_index()
# D1 rows with missing currency: file is CAD-reporting
fam1 = comb["GVKEY"].isin(d1_keys)
comb.loc[comb["curncd"].isna() & fam1, "curncd"] = "CAD"
comb.loc[comb["curncd"].isna() & ~fam1, "curncd"] = "USD"

# ---------- FX ----------
fx = pd.read_parquet(IN + "fx_monthly.parquet", columns=["datadate", "tocurm", "exratm"])
fx = fx[fx["exratm"].notna()].copy()
fx["m"] = midx(fx["datadate"])
fx = fx.groupby(["m", "tocurm"], sort=False)["exratm"].first().unstack()
comb["dm"] = midx(comb["datadate"])
usd = fx["USD"] if "USD" in fx.columns else pd.Series(dtype=float)
rate = np.full(len(comb), np.nan)
cur = comb["curncd"].values
dm = comb["dm"].values
usd_q = pd.Series(dm).map(usd).values
for c in pd.unique(cur):
    msk = cur == c
    if c == "USD":
        rate[msk] = 1.0
    elif c in fx.columns:
        cq = pd.Series(dm[msk]).map(fx[c]).values
        rate[msk] = usd_q[msk] / cq
comb["fx"] = rate

both = comb[["dlc", "dltt"]]
debt = both.sum(axis=1, min_count=1)
comb["debt"] = debt * comb["fx"]
comb["avail"] = comb["dm"] + 6

# ---------- expand to months ----------
rec = comb[["GVKEY", "fyear", "avail", "debt"]]
parts = []
for k in range(12):
    r = rec.copy()
    r["m"] = r["avail"] + k
    parts.append(r)
ex = pd.concat(parts, ignore_index=True)
ex = ex.sort_values(["GVKEY", "m", "avail", "fyear"], kind="mergesort")
ex = ex.drop_duplicates(["GVKEY", "m"], keep="last")[["GVKEY", "m", "debt"]]

# ---------- link ----------
lk = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
lk["cusip"] = lk["cusip"].astype(str).str.strip().str.upper()
lk["date"] = pd.to_datetime(lk["date"]).astype("datetime64[ns]")
lk["m"] = (lk["date"].dt.year * 12 + lk["date"].dt.month - 1).astype("int64")
lk["GVKEY"] = lk["gvkey"].astype("Int64")
lk = lk.drop_duplicates(["cusip", "m"], keep="first")
lk = lk.merge(ex.assign(GVKEY=ex["GVKEY"].astype("Int64")), on=["GVKEY", "m"], how="left")
out = pd.DataFrame({
    "cusip": lk["cusip"].astype(str),
    "date": (lk["date"].dt.to_period("M").dt.to_timestamp("M")).astype("datetime64[ns]"),
    "value": lk["debt"].astype("float64"),
})
import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
