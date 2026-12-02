import numpy as np
import pandas as pd
import os

IN = "/inputs/"

def mon(s):
    return (s.dt.year.astype(np.int64) * 12 + s.dt.month.astype(np.int64) - 1).astype(np.int64)

# ---------- quarterly records ----------
qm = pd.read_parquet(IN + "ccm_quarterly.parquet",
                     columns=["GVKEY", "datadate", "fyearq", "fqtr", "rdq", "cogsq", "niq"])
qd = pd.read_parquet(IN + "ccm_quarterly_d1.parquet",
                     columns=["GVKEY", "datadate", "fyearq", "fqtr", "curncdq", "rdq", "cogsq", "niq"])
d1_gv = set(qd["GVKEY"].unique())
qm = qm[~qm["GVKEY"].isin(d1_gv)].copy()
qm["curncdq"] = "USD"
qm["ord"] = np.arange(len(qm))
qd["ord"] = np.arange(len(qd)) + len(qm)
q = pd.concat([qm, qd], ignore_index=True)
q["datadate"] = pd.to_datetime(q["datadate"], errors="coerce")
q["rdq"] = pd.to_datetime(q["rdq"], errors="coerce")
q = q.dropna(subset=["datadate", "fyearq", "fqtr"])
q["nocogs"] = q["cogsq"].isna().astype(int)
q = q.sort_values(["nocogs", "ord"], kind="mergesort")
g = q.groupby(["GVKEY", "datadate"], sort=False)
c = g.agg(niq=("niq", "first"), rdq=("rdq", "first"), cur=("curncdq", "first"),
          fy=("fyearq", "first"), fq=("fqtr", "first")).reset_index()
c["idx"] = 4 * c["fy"].astype(np.int64) + c["fq"].astype(np.int64)
c["GVKEY"] = c["GVKEY"].astype(np.int64)

dmon = mon(c["datadate"])
rvalid = c["rdq"].notna() & (c["rdq"] >= c["datadate"])
rm = mon(c["rdq"].fillna(pd.Timestamp("2000-01-01")))
c["u"] = np.where(rvalid, rm, dmon + 4).astype(np.int64)
c["dmon"] = dmon

# positions
c = c.sort_values(["GVKEY", "idx", "datadate"], kind="mergesort").reset_index(drop=True)
rank = c.groupby("GVKEY").cumcount().values.astype(np.int64)
c["pos"] = rank + pd.Series(c["idx"].values - rank).groupby(c["GVKEY"].values).cummax().values
days = ((c["datadate"] - pd.Timestamp("1970-01-01")).dt.days).astype(np.int64)
c["sortkey"] = c["idx"].astype(np.int64) * 1_000_000 + days + 100000

# 4-quarter sum
keyidx = c["GVKEY"].values * 100000 + c["pos"].values.astype(np.int64)
niq_s = pd.Series(c["niq"].values, index=keyidx)
niq_s = niq_s[~niq_s.index.duplicated()]
tot = np.zeros(len(c))
for o in range(4):
    tot = tot + niq_s.reindex(keyidx - o).values
c["sum4"] = tot

# FX
fx = pd.read_parquet(IN + "fx_monthly.parquet", columns=["datadate", "tocurm", "exratm"])
fx["m"] = mon(pd.to_datetime(fx["datadate"]))
fx["tocurm"] = fx["tocurm"].astype(str).str.strip().str.upper()
fx = fx.dropna(subset=["exratm"])
fx = fx.groupby(["m", "tocurm"], sort=False)["exratm"].first()
usd = fx.xs("USD", level="tocurm")
cur = c["cur"].astype("object")
cur = cur.map(lambda x: x.strip().upper() if isinstance(x, str) else None)
mm = c["dmon"].values
usd_v = pd.Series(usd).reindex(mm).values
idx_ = pd.MultiIndex.from_arrays([mm, cur.fillna("??").values])
cv = fx.reindex(idx_).values
fxr = usd_v / cv
isusd = (cur.fillna("??").values == "USD")
fxr = np.where(isusd, 1.0, fxr)
fxr = np.where(cur.isna().values, np.nan, fxr)
c["fx"] = fxr
c["val_num"] = c["sum4"] * c["fx"]

# ---------- panel ----------
link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
eq = pd.read_parquet(IN + "supplied_equity.parquet", columns=["cusip", "date", "mcap"])
link["ck"] = link["cusip"].astype(str).str.strip().str.upper()
eq["ck"] = eq["cusip"].astype(str).str.strip().str.upper()
link["t"] = mon(pd.to_datetime(link["date"]))
eq["t"] = mon(pd.to_datetime(eq["date"]))
eq = eq.drop_duplicates(["ck", "t"])[["ck", "t", "mcap"]]
p = link.merge(eq, on=["ck", "t"], how="left")
p = p.drop_duplicates(["ck", "t"]).reset_index(drop=True)
p["GVKEY"] = p["gvkey"].astype("Float64").astype("float64")

# newest usable quarter via cummax of sortkey ordered by usable month
cs = c[["GVKEY", "u", "sortkey"]].sort_values(["GVKEY", "u"], kind="mergesort").reset_index(drop=True)
cs["cm"] = cs.groupby("GVKEY")["sortkey"].cummax()
ul = p.loc[p["GVKEY"].notna(), ["GVKEY", "t"]].drop_duplicates()
ul["GVKEY"] = ul["GVKEY"].astype(np.int64)
ul["t"] = ul["t"].astype(np.int64)
ul = ul.sort_values("t").reset_index(drop=True)
r = cs[["GVKEY", "u", "cm"]].sort_values("u", kind="mergesort").reset_index(drop=True)
ul = pd.merge_asof(ul, r, left_on="t", right_on="u", by="GVKEY", allow_exact_matches=True)
ul = ul.dropna(subset=["cm"]).copy()
ul["sortkey"] = ul["cm"].astype(np.int64)
ul = ul.merge(c[["GVKEY", "sortkey", "u", "val_num"]].rename(columns={"u": "u2"}),
              on=["GVKEY", "sortkey"], how="left")
ok = ul["t"] <= ul["u2"] + 5
ul["num"] = np.where(ok, ul["val_num"], np.nan)
ul = ul[["GVKEY", "t", "num"]].copy()
ul["GVKEY"] = ul["GVKEY"].astype("float64")

p = p.merge(ul, on=["GVKEY", "t"], how="left")
mc = p["mcap"].astype(float)
den = np.where((mc.isna()) | (mc == 0), np.nan, mc / 1000.0)
with np.errstate(all="ignore"):
    val = p["num"].values.astype(float) / den
val = np.where(np.isfinite(val), val, np.nan)

date = (pd.to_datetime(p["date"]) + pd.offsets.MonthEnd(0)).astype("datetime64[ns]")
out = pd.DataFrame({"cusip": p["cusip"].astype(str), "date": date, "value": val.astype(np.float64)})
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
