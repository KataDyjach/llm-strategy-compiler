import numpy as np
import pandas as pd

IN = "/inputs/"

def load(fn, cols):
    return pd.read_parquet(IN + fn, columns=cols)

cols = ["GVKEY", "datadate", "fyearq", "fqtr", "rdq", "atq", "cogsq", "saleq"]
main = load("ccm_quarterly.parquet", cols)
d1 = load("ccm_quarterly_d1.parquet", cols)
d1_keys = set(d1["GVKEY"].unique())
main = main[~main["GVKEY"].isin(d1_keys)]
q = pd.concat([main, d1], ignore_index=True)  # file order: main then d1 (disjoint gvkeys)
del main, d1

q = q[q["datadate"].notna() & q["fyearq"].notna() & q["fqtr"].notna()].copy()
q["_ord"] = np.arange(len(q))
q["_pri"] = (~q["cogsq"].notna()).astype(int)
q = q.sort_values(["_pri", "_ord"], kind="stable")

g = q.groupby(["GVKEY", "datadate"], sort=False)
comb = g[["saleq", "atq", "rdq"]].first()
fy = g[["fyearq", "fqtr"]].first()  # placeholders (non-null anyway) replaced below
first_rec = q.drop_duplicates(["GVKEY", "datadate"], keep="first").set_index(["GVKEY", "datadate"])[["fyearq", "fqtr"]]
comb = comb.join(first_rec).reset_index()
del q, g, fy, first_rec

comb["dd"] = pd.to_datetime(comb["datadate"], errors="coerce")
comb = comb[comb["dd"].notna()].copy()
comb["rd"] = pd.to_datetime(comb["rdq"], errors="coerce")
comb["idx"] = 4 * comb["fyearq"].astype(np.int64) + comb["fqtr"].astype(np.int64)
comb = comb.sort_values(["GVKEY", "idx", "dd"], kind="stable").reset_index(drop=True)

# usable month
use_date = comb["rd"].where(comb["rd"].notna() & (comb["rd"] >= comb["dd"]),
                            comb["dd"] + pd.DateOffset(months=4))
comb["um"] = (use_date.dt.year * 12 + use_date.dt.month - 1).astype(np.int64)

atq = comb["atq"].where(comb["atq"] != 0)
comb["ratio"] = comb["saleq"] / atq
comb["ratio"] = comb["ratio"].replace([np.inf, -np.inf], np.nan)

gv_arr = comb["GVKEY"].to_numpy()
idx_arr = comb["idx"].to_numpy()
ratio_arr = comb["ratio"].to_numpy()
bounds = np.flatnonzero(np.r_[True, gv_arr[1:] != gv_arr[:-1], True])
pos_all = np.zeros(len(comb), dtype=np.int64)
val_all = np.full(len(comb), np.nan)
for a, b in zip(bounds[:-1], bounds[1:]):
    ix = idx_arr[a:b]
    pos = np.empty(len(ix), dtype=np.int64)
    p = ix[0]
    pos[0] = p
    for i in range(1, len(ix)):
        p = max(p + 1, ix[i])
        pos[i] = p
    pos_all[a:b] = pos
    n = pos[-1] - pos[0] + 1
    grid = np.full(n, np.nan)
    grid[pos - pos[0]] = ratio_arr[a:b]
    sd = pd.Series(grid).rolling(80, min_periods=10).std(ddof=1).to_numpy()
    s = np.full(n, np.nan)
    acc = np.zeros(n)
    ok = np.ones(n, dtype=bool)
    for k in range(1, 5):
        sh = np.full(n, np.nan)
        sh[k:] = sd[:-k]
        acc = acc + sh
        ok &= ~np.isnan(sh)
    s = np.where(ok, acc / 4.0, np.nan)
    val_all[a:b] = s[pos - pos[0]]
comb["pos"] = pos_all
comb["val"] = val_all

R = comb[["GVKEY", "um", "pos", "val"]].copy()
rec_map = R.rename(columns={"um": "um_rec", "val": "val_rec"})[["GVKEY", "pos", "um_rec", "val_rec"]]
R = R.sort_values(["GVKEY", "um", "pos"], kind="stable").reset_index(drop=True)
R["cmax"] = R.groupby("GVKEY")["pos"].cummax()
cm = R[["GVKEY", "um", "cmax"]].copy()
cm = cm.sort_values(["um", "GVKEY"], kind="stable")

# link
link = load("link.parquet", ["cusip", "date", "gvkey"])
link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
d = pd.to_datetime(link["date"])
link["date_out"] = d + pd.offsets.MonthEnd(0)
link["m"] = (d.dt.year * 12 + d.dt.month - 1).astype(np.int64)
link = link.drop_duplicates(["cusip", "date_out"], keep="first").reset_index(drop=True)

has = link["gvkey"].notna()
pairs = link.loc[has, ["gvkey", "m"]].copy()
pairs["gvkey"] = pairs["gvkey"].astype(np.int64)
pairs = pairs.drop_duplicates().rename(columns={"gvkey": "GVKEY"})
pairs = pairs.sort_values("m", kind="stable")

mg = pd.merge_asof(pairs, cm, left_on="m", right_on="um", by="GVKEY", direction="backward")
mg = mg.rename(columns={"cmax": "pos"})
mg = mg.merge(rec_map, on=["GVKEY", "pos"], how="left")
valid = mg["pos"].notna() & ((mg["m"] - mg["um_rec"]) < 6)
mg["value"] = np.where(valid, mg["val_rec"], np.nan)
mg = mg[["GVKEY", "m", "value"]]

link["GVKEY"] = link["gvkey"].astype("Int64")
out = link.merge(mg.assign(GVKEY=mg["GVKEY"].astype("Int64")), on=["GVKEY", "m"], how="left")
res = pd.DataFrame({
    "cusip": out["cusip"].astype(str),
    "date": pd.to_datetime(out["date_out"]).astype("datetime64[ns]"),
    "value": out["value"].astype("float64"),
})
res.loc[~np.isfinite(res["value"]), "value"] = np.nan
res = res.drop_duplicates(["cusip", "date"], keep="first")

import os
os.makedirs("/output", exist_ok=True)
res.to_parquet("/output/result.parquet", index=False)
