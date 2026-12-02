import numpy as np
import pandas as pd
import os

IN = "/inputs/"

def midx(s):
    return (s.dt.year.astype("int64") * 12 + s.dt.month.astype("int64") - 1).astype("int64")

# ---------- quarterly data ----------
qc = ["GVKEY", "datadate", "fyearq", "fqtr", "rdq", "niq"]
q1 = pd.read_parquet(IN + "ccm_quarterly.parquet", columns=qc)
q1["cur"] = "USD"
q2 = pd.read_parquet(IN + "ccm_quarterly_d1.parquet", columns=qc + ["curncdq"])
q2["cur"] = "CAD"
q2 = q2.drop(columns=["curncdq"])
q = pd.concat([q1, q2], ignore_index=True)
q["datadate"] = pd.to_datetime(q["datadate"])
q["rdq"] = pd.to_datetime(q["rdq"], errors="coerce")
# collapse duplicates: first non-missing per column
q = q.groupby(["GVKEY", "datadate"], as_index=False, sort=True).first()

# FX: USD per CAD
fx = pd.read_parquet(IN + "fx_monthly.parquet", columns=["datadate", "tocurm", "exratm"])
fx = fx[fx["tocurm"].isin(["USD", "CAD"])]
fx = fx.drop_duplicates(["datadate", "tocurm"])
fxp = fx.pivot(index="datadate", columns="tocurm", values="exratm")
fxp["usd_per_cad"] = fxp["USD"] / fxp["CAD"]
fxp = fxp["usd_per_cad"].reset_index()
fxp["datadate"] = pd.to_datetime(fxp["datadate"])
q = q.merge(fxp, on="datadate", how="left")
rate = np.where(q["cur"] == "CAD", q["usd_per_cad"], 1.0)
q["ni_usd"] = q["niq"] * rate  # millions USD

# fiscal-quarter positions
q["fidx"] = q["fyearq"] * 4 + q["fqtr"]
q = q.sort_values(["GVKEY", "fidx", "datadate"])
q = q.drop_duplicates(["GVKEY", "fidx"], keep="last")
g = q.groupby("GVKEY")
ttm = q["ni_usd"].copy()
ok = pd.Series(True, index=q.index)
for k in (1, 2, 3):
    prev_f = g["fidx"].shift(k)
    prev_n = g["ni_usd"].shift(k)
    ok &= (prev_f == q["fidx"] - k)
    ttm = ttm + prev_n
q["ttm"] = np.where(ok, ttm, np.nan)

# usable month
dd_idx = midx(q["datadate"])
rd_ok = q["rdq"].notna() & (q["rdq"] >= q["datadate"])
rd_idx = midx(q["rdq"].fillna(q["datadate"]))
q["ue"] = np.where(rd_ok, rd_idx, dd_idx + 4).astype("int64")
q["ddn"] = q["datadate"].values.astype("datetime64[ns]").astype("int64")
q["GVKEY"] = q["GVKEY"].astype("int64")

q = q[["GVKEY", "ddn", "ue", "ttm"]].copy()

# events: newest datadate usable as of each usable month
ev = q.sort_values(["GVKEY", "ue", "ddn"]).copy()
ev["newest"] = ev.groupby("GVKEY")["ddn"].cummax().astype("int64")
ev = ev[["GVKEY", "ue", "newest"]].sort_values(["ue", "GVKEY"]).reset_index(drop=True)
ev["ue"] = ev["ue"].astype("int64")
qinfo = q.rename(columns={"ddn": "newest", "ue": "ue_new", "ttm": "ttm_new"})
qinfo = qinfo.drop_duplicates(["GVKEY", "newest"])

# ---------- bond-month panel ----------
eq = pd.read_parquet(IN + "supplied_equity.parquet", columns=["cusip", "date", "mcap"])
eq["cusip"] = eq["cusip"].astype(str).str.strip().str.upper()
eq["date"] = pd.to_datetime(eq["date"]).astype("datetime64[ns]")
eq["m"] = midx(eq["date"])

lk = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
lk["cusip"] = lk["cusip"].astype(str).str.strip().str.upper()
lk["m"] = midx(pd.to_datetime(lk["date"]))
lk = lk[["cusip", "m", "gvkey"]].drop_duplicates(["cusip", "m"])

p = eq.merge(lk, on=["cusip", "m"], how="left")
p = p.drop_duplicates(["cusip", "date"]).reset_index(drop=True)
p["GVKEY"] = p["gvkey"].astype("Int64")

has = p["GVKEY"].notna()
sub = p.loc[has, ["GVKEY", "m"]].copy()
sub["GVKEY"] = sub["GVKEY"].astype("int64")
sub["m"] = sub["m"].astype("int64")
sub["_i"] = sub.index.astype("int64")
sub = sub.sort_values("m").reset_index(drop=True)
ev["GVKEY"] = ev["GVKEY"].astype("int64")
res = pd.merge_asof(sub, ev, left_on="m", right_on="ue", by="GVKEY", direction="backward")
res = res.merge(qinfo, on=["GVKEY", "newest"], how="left")
valid = res["newest"].notna() & (res["m"] <= res["ue_new"] + 5)
res["ttm_v"] = np.where(valid, res["ttm_new"], np.nan)

p["ttm"] = np.nan
p.loc[res["_i"].values, "ttm"] = res["ttm_v"].values

mcap = p["mcap"].where(p["mcap"] > 0)
p["value"] = (p["ttm"] * 1000.0 / mcap).astype("float64")
p["value"] = p["value"].replace([np.inf, -np.inf], np.nan)

out = p[["cusip", "date", "value"]].copy()
out["date"] = pd.to_datetime(out["date"])
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
