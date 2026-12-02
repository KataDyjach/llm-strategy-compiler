import numpy as np
import pandas as pd

IN = "/inputs/"
cols = ["GVKEY", "datadate", "fyearq", "fqtr", "rdq", "atq", "saleq", "cogsq"]


def load(fn):
    d = pd.read_parquet(IN + fn, columns=cols)
    d["_file_order"] = np.arange(len(d))
    return d


main = load("ccm_quarterly.parquet")
d1 = load("ccm_quarterly_d1.parquet")
d1_g = set(d1["GVKEY"].unique())
main = main[~main["GVKEY"].isin(d1_g)]
q = pd.concat([main, d1], ignore_index=True)
del main, d1

q["datadate"] = pd.to_datetime(q["datadate"], errors="coerce")
q["rdq"] = pd.to_datetime(q["rdq"], errors="coerce")
q = q[q["datadate"].notna() & q["fyearq"].notna() & q["fqtr"].notna()].copy()
q["_prio"] = (~q["cogsq"].notna()).astype(int)
q = q.sort_values(["GVKEY", "datadate", "_prio", "_file_order"], kind="mergesort")
g = q.groupby(["GVKEY", "datadate"], sort=True)
c = g[["saleq", "atq", "rdq"]].first()
c["fyearq"] = g["fyearq"].nth(0).values if False else g["fyearq"].first()
c["fqtr"] = g["fqtr"].first()
c = c.reset_index()
del q, g

c["idx"] = 4 * c["fyearq"].astype(np.int64) + c["fqtr"].astype(np.int64)
c = c.sort_values(["GVKEY", "idx", "datadate"], kind="mergesort").reset_index(drop=True)
n = len(c)
loc = c.groupby("GVKEY").cumcount().values
tmp = pd.Series(c["idx"].values - loc)
cm = tmp.groupby(c["GVKEY"].values).cummax().values
c["pos"] = loc + cm

at = c["atq"].values.astype(float)
sale = c["saleq"].values.astype(float)
ratio = np.where((at != 0) & ~np.isnan(at) & ~np.isnan(sale), sale / np.where(at == 0, 1, at), np.nan)
c["ratio"] = ratio

# turnover volatility per record
tv = np.full(n, np.nan)
gv = c["GVKEY"].values
pos = c["pos"].values
bounds = np.flatnonzero(np.r_[True, gv[1:] != gv[:-1], True])
for a, b in zip(bounds[:-1], bounds[1:]):
    p = pos[a:b]
    p0 = p[0]
    L = p[-1] - p0 + 1
    arr = np.full(L, np.nan)
    arr[p - p0] = ratio[a:b]
    s = pd.Series(arr).rolling(80, min_periods=10).std().values
    t = np.full(L, np.nan)
    if L > 4:
        t[4:] = (s[3:-1] + s[2:-2] + s[1:-3] + s[0:-4]) / 4.0
    tv[a:b] = t[p - p0]
c["tv"] = tv


def mi(s):
    return (s.dt.year * 12 + s.dt.month - 1).astype(np.int64)


valid_r = c["rdq"].notna() & (c["rdq"] >= c["datadate"])
u = np.where(valid_r, mi(c["rdq"].fillna(c["datadate"])), mi(c["datadate"]) + 4)
c["u"] = u.astype(np.int64)

# order by usable month within gvkey; cummax of within-group rank (pos,date order)
c["rank"] = loc
start = np.arange(n) - loc
c["start"] = start
c = c.sort_values(["GVKEY", "u"], kind="mergesort").reset_index(drop=True)
c["best"] = c.groupby("GVKEY")["rank"].cummax().values
# map back to original ordering arrays
orig_u = pd.Series(0, index=range(n))
key = pd.DataFrame({"GVKEY": c["GVKEY"], "rank": c["rank"], "u": c["u"], "tv": c["tv"]})
lookup = key.set_index(["GVKEY", "rank"])
bi = pd.MultiIndex.from_arrays([c["GVKEY"].values, c["best"].values])
c["bu"] = lookup["u"].reindex(bi).values
c["btv"] = lookup["tv"].reindex(bi).values
tab = c[["GVKEY", "u", "bu", "btv"]].copy()
tab = tab.sort_values("u", kind="mergesort").reset_index(drop=True)

link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
link["date"] = pd.to_datetime(link["date"])
link["m"] = mi(link["date"])
link["date"] = link["date"] + pd.offsets.MonthEnd(0)
link = link.drop_duplicates(["cusip", "date"]).reset_index(drop=True)
link["GVKEY"] = link["gvkey"].astype("Int64")
has = link["GVKEY"].notna()
left = link.loc[has, ["m", "GVKEY"]].copy()
left["GVKEY"] = left["GVKEY"].astype(np.int64)
left["rid"] = left.index
left = left.sort_values("m", kind="mergesort")
tab["GVKEY"] = tab["GVKEY"].astype(np.int64)
mg = pd.merge_asof(left, tab, left_on="m", right_on="u", by="GVKEY", direction="backward")
val = np.where((mg["m"] < mg["bu"] + 6), mg["btv"], np.nan)
link["value"] = np.nan
link.loc[mg["rid"].values, "value"] = val
out = link[["cusip", "date", "value"]].copy()
out["value"] = out["value"].astype("float64")
import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
