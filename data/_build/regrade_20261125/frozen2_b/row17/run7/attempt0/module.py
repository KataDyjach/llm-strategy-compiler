import numpy as np
import pandas as pd
import os

IN = "/inputs/"
cols = ["GVKEY", "datadate", "fyearq", "fqtr", "rdq", "atq", "saleq", "cogsq"]

# ---------- load quarterly families ----------
main = pd.read_parquet(IN + "ccm_quarterly.parquet", columns=cols)
d1 = pd.read_parquet(IN + "ccm_quarterly_d1.parquet", columns=cols)
d1_keys = set(d1["GVKEY"].unique())
main = main[~main["GVKEY"].isin(d1_keys)]
q = pd.concat([main, d1], ignore_index=True)
q["order"] = np.arange(len(q))
q["datadate"] = pd.to_datetime(q["datadate"], errors="coerce")
q["rdq"] = pd.to_datetime(q["rdq"], errors="coerce")
q = q.dropna(subset=["datadate", "fyearq", "fqtr"])

# combine same GVKEY + quarter end: cogsq-observed records first, then file order
q["cprio"] = q["cogsq"].isna().astype(int)
q = q.sort_values(["GVKEY", "datadate", "cprio", "order"], kind="mergesort")
g = q.groupby(["GVKEY", "datadate"], sort=False)
comb = g[["atq", "saleq", "rdq"]].first()
comb["fyearq"] = g["fyearq"].first()   # fyearq/fqtr never missing after the discard
comb["fqtr"] = g["fqtr"].first()
comb = comb.reset_index()

comb["idx"] = 4 * comb["fyearq"].astype(np.int64) + comb["fqtr"].astype(np.int64)
comb = comb.sort_values(["GVKEY", "idx", "datadate"], kind="mergesort").reset_index(drop=True)

# positions: successive when labels collide
within = comb.groupby("GVKEY").cumcount().values
comb["tmp"] = comb["idx"].values - within
comb["pos"] = comb.groupby("GVKEY")["tmp"].cummax().values + within

atq = comb["atq"].where(comb["atq"] != 0)
comb["ratio"] = comb["saleq"] / atq
comb["ratio"] = comb["ratio"].replace([np.inf, -np.inf], np.nan)

# ---------- rolling vol on position grid ----------
vals = np.full(len(comb), np.nan)
gv = comb["GVKEY"].values
pos = comb["pos"].values
ratio = comb["ratio"].values
bounds = np.flatnonzero(np.r_[True, gv[1:] != gv[:-1], True])
for a, b in zip(bounds[:-1], bounds[1:]):
    p = pos[a:b]
    p0 = p[0]
    n = p[-1] - p0 + 1
    arr = np.full(n, np.nan)
    arr[p - p0] = ratio[a:b]
    s = pd.Series(arr)
    sd = s.rolling(80, min_periods=10).std()
    avg = sd.rolling(4, min_periods=4).mean().shift(1)
    vals[a:b] = avg.values[p - p0]
comb["value"] = vals

# ---------- usable month and 6-month validity ----------
def mnum(s):
    return (s.dt.year * 12 + s.dt.month - 1).astype(np.int64)

dd = comb["datadate"]
rd = comb["rdq"]
ok = rd.notna() & (rd >= dd)
u_rd = mnum(rd.fillna(dd))
u_def = mnum(dd) + 4
comb["u"] = np.where(ok, u_rd, u_def).astype(np.int64)

# suffix min of u over later-ranked records within gvkey
rev = comb["u"][::-1].groupby(comb["GVKEY"][::-1]).cummin()[::-1]
e = rev.groupby(comb["GVKEY"]).shift(-1)
e = e.fillna(1 << 40).astype(np.int64)
end = np.minimum(e.values, comb["u"].values + 6)
start = comb["u"].values

parts = []
for k in range(6):
    m = start + k < end
    if m.any():
        parts.append(pd.DataFrame({
            "gvkey": comb["GVKEY"].values[m],
            "mon": start[m] + k,
            "value": comb["value"].values[m]}))
exp = pd.concat(parts, ignore_index=True)
exp = exp.drop_duplicates(["gvkey", "mon"], keep="first")

# ---------- link to bonds ----------
link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
link["date"] = pd.to_datetime(link["date"]).astype("datetime64[ns]")
link = link.drop_duplicates(["cusip", "date"], keep="first").reset_index(drop=True)
link["mon"] = (link["date"].dt.year * 12 + link["date"].dt.month - 1).astype(np.int64)
link["gvkey"] = link["gvkey"].astype("Int64")
has = link["gvkey"].notna()
lk = link.loc[has, ["cusip", "mon", "gvkey"]].copy()
lk["gvkey"] = lk["gvkey"].astype(np.int64)
lk = lk.merge(exp, on=["gvkey", "mon"], how="left")

link["value"] = np.nan
link.loc[has, "value"] = lk["value"].values  # lk preserves left order (how='left')
out = pd.DataFrame({
    "cusip": link["cusip"].astype(str),
    "date": (link["date"] + pd.offsets.MonthEnd(0)).astype("datetime64[ns]"),
    "value": link["value"].astype("float64"),
})
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
