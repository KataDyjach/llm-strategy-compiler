import numpy as np
import pandas as pd

IN = "/inputs/"


def mnum(s):
    d = pd.to_datetime(s, errors="coerce")
    return (d.dt.year * 12 + d.dt.month - 1)


link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
eq = pd.read_parquet(IN + "supplied_equity.parquet", columns=["cusip", "date", "mcap"])
link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
eq["cusip"] = eq["cusip"].astype(str).str.strip().str.upper()
link["m"] = link["date"].dt.year * 12 + link["date"].dt.month - 1
eq["m"] = eq["date"].dt.year * 12 + eq["date"].dt.month - 1
link = link.drop_duplicates(["cusip", "m"])
eq = eq.drop_duplicates(["cusip", "m"])

base = eq[["cusip", "date", "m", "mcap"]].merge(link[["cusip", "m", "gvkey"]], on=["cusip", "m"], how="left")
gv_set = set(base["gvkey"].dropna().astype("int64").unique())

cols = ["GVKEY", "datadate", "fyearq", "fqtr", "rdq", "niq"]
q1 = pd.read_parquet(IN + "ccm_quarterly.parquet", columns=cols)
q2 = pd.read_parquet(IN + "ccm_quarterly_d1.parquet", columns=cols)
q1["cad"] = False
q2["cad"] = True
q1 = q1[q1["GVKEY"].isin(gv_set)]
q2 = q2[q2["GVKEY"].isin(gv_set)]
q = pd.concat([q1, q2], ignore_index=True)
q["dd"] = pd.to_datetime(q["datadate"], errors="coerce")
q["rd"] = pd.to_datetime(q["rdq"], errors="coerce")
q = q.dropna(subset=["dd"])
q = q.sort_values(["GVKEY", "dd", "rd"], kind="stable")
q = q.groupby(["GVKEY", "dd", "cad"], as_index=False).first()
q = q.dropna(subset=["fyearq", "fqtr"])

# FX: USD per CAD
fx = pd.read_parquet(IN + "fx_monthly.parquet", columns=["datadate", "tocurm", "exratm"])
fx = fx[fx["tocurm"].isin(["USD", "CAD"])].copy()
fx["m"] = mnum(fx["datadate"])
fxp = fx.pivot_table(index="m", columns="tocurm", values="exratm", aggfunc="last")
fxp = fxp.reindex(range(int(fxp.index.min()), int(fxp.index.max()) + 1))
fxp["r"] = (fxp["USD"] / fxp["CAD"]).ffill()
rate = fxp["r"]

q["dm"] = q["dd"].dt.year * 12 + q["dd"].dt.month - 1
q["rate"] = 1.0
cadm = q["cad"]
q.loc[cadm, "rate"] = rate.reindex(q.loc[cadm, "dm"].values).values
q["ni"] = q["niq"] * q["rate"]
q["idx"] = q["fyearq"].astype("int64") * 4 + q["fqtr"].astype("int64")
q = q.sort_values(["GVKEY", "idx", "dd"]).drop_duplicates(["GVKEY", "idx"], keep="last")

# TTM
t = q[["GVKEY", "idx", "ni"]]
ttm = q["ni"].copy()
tmp = q[["GVKEY", "idx"]].copy()
tmp["ttm"] = q["ni"].values
for k in (1, 2, 3):
    s = t.copy()
    s["idx"] = s["idx"] + k
    s = s.rename(columns={"ni": "n%d" % k})
    tmp = tmp.merge(s, on=["GVKEY", "idx"], how="left")
tmp["ttm"] = tmp[["ttm", "n1", "n2", "n3"]].sum(axis=1, min_count=4)
q = q.merge(tmp[["GVKEY", "idx", "ttm"]], on=["GVKEY", "idx"], how="left")

# usable month
rd = q["rd"]
ok = rd.notna() & (rd >= q["dd"])
rm = rd.dt.year * 12 + rd.dt.month - 1
q["um"] = np.where(ok, rm, q["dm"] + 4).astype("int64")

parts = []
for off in range(12):
    p = q[["GVKEY", "dm", "ttm", "um"]].copy()
    p["m"] = p["um"] + off
    p["alive"] = off < 6
    parts.append(p)
ex = pd.concat(parts, ignore_index=True)
ex = ex.sort_values(["GVKEY", "m", "dm"], kind="stable").drop_duplicates(["GVKEY", "m"], keep="last")
ex = ex[ex["alive"]][["GVKEY", "m", "ttm"]].rename(columns={"GVKEY": "gvkey"})

base["gvkey"] = base["gvkey"].astype("float64")
ex["gvkey"] = ex["gvkey"].astype("float64")
res = base.merge(ex, on=["gvkey", "m"], how="left")
mc = res["mcap"].where(res["mcap"] > 0)
res["value"] = (res["ttm"] * 1000.0 / mc).astype("float64")
res.loc[res["gvkey"].isna(), "value"] = np.nan
res["value"] = res["value"].replace([np.inf, -np.inf], np.nan)
out = res[["cusip", "date", "value"]].drop_duplicates(["cusip", "date"])
out["date"] = pd.to_datetime(out["date"]).astype("datetime64[ns]")

import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
