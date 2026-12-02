import numpy as np
import pandas as pd

IN = "/inputs/"

# ---------- bond-month keys with gvkey ----------
link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
link["date"] = pd.to_datetime(link["date"]).astype("datetime64[ns]")
link["mend"] = (link["date"] + pd.offsets.MonthEnd(0)).astype("datetime64[ns]")
link["midx"] = link["mend"].dt.year * 12 + link["mend"].dt.month - 1
link = link.drop_duplicates(["cusip", "mend"], keep="first")

# ---------- quarterly data ----------
cols = ["GVKEY", "datadate", "fyearq", "fqtr", "rdq", "atq", "saleq"]
q = pd.concat([pd.read_parquet(IN + "ccm_quarterly.parquet", columns=cols),
               pd.read_parquet(IN + "ccm_quarterly_d1.parquet", columns=cols)],
              ignore_index=True)
q = q.rename(columns={"GVKEY": "gvkey"})
q = q[q["gvkey"].isin(link["gvkey"].dropna().unique())]
q["datadate"] = pd.to_datetime(q["datadate"], errors="coerce")
q["rdq"] = pd.to_datetime(q["rdq"], errors="coerce")
q = q.dropna(subset=["datadate"])
q["ratio"] = np.where(q["atq"] > 0, q["saleq"] / q["atq"], np.nan)
q["ratio"] = q["ratio"].replace([np.inf, -np.inf], np.nan)
q["ok"] = q["ratio"].notna().astype(int)
q["rdq_s"] = q["rdq"].fillna(pd.Timestamp("2262-01-01"))
# resolve duplicates: prefer complete rows, then earliest report date
q = q.sort_values(["gvkey", "datadate", "ok", "rdq_s"], ascending=[True, True, False, True])
q = q.drop_duplicates(["gvkey", "datadate"], keep="first")

q["dmidx"] = q["datadate"].dt.year * 12 + q["datadate"].dt.month - 1
rd_ok = q["rdq"].notna() & (q["rdq"] >= q["datadate"])
q["um"] = np.where(rd_ok, q["rdq"].dt.year * 12 + q["rdq"].dt.month - 1, q["dmidx"] + 4)
q["um"] = q["um"].astype(np.int64)
q["pos"] = q["fyearq"].astype(np.int64) * 4 + q["fqtr"].astype(np.int64)

# ---------- rolling std over 80 fiscal-quarter positions ----------
q = q.sort_values(["gvkey", "datadate"])
vol = pd.Series(np.nan, index=q.index)
for g, d in q.groupby("gvkey", sort=False):
    d2 = d.sort_values("datadate").drop_duplicates("pos", keep="last")
    s = pd.Series(d2["ratio"].values, index=d2["pos"].values)
    full = s.reindex(np.arange(s.index.min(), s.index.max() + 1))
    r = full.rolling(80, min_periods=10).std()
    # assign to every quarter row (including position duplicates)
    vol.loc[d.index] = r.reindex(d["pos"].values).values
q["vol"] = vol

# ---------- newest usable quarter, six-month validity ----------
q = q.sort_values(["gvkey", "um", "datadate"])
q["cm"] = q.groupby("gvkey")["datadate"].cummax()
q["prevcm"] = q.groupby("gvkey")["cm"].shift(1)
rec = q[q["prevcm"].isna() | (q["datadate"] > q["prevcm"])].copy()
rec = rec.drop_duplicates(["gvkey", "um"], keep="last")
rec = rec.sort_values(["gvkey", "um"])
rec["next_um"] = rec.groupby("gvkey")["um"].shift(-1)
rec["end"] = np.minimum(rec["um"] + 5, rec["next_um"].fillna(10**9) - 1)
rec = rec[rec["end"] >= rec["um"]]
n = (rec["end"] - rec["um"] + 1).astype(np.int64).values
rep = np.repeat(np.arange(len(rec)), n)
offs = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
act = pd.DataFrame({
    "gvkey": rec["gvkey"].values[rep],
    "midx": rec["um"].values[rep] + offs,
    "value": rec["vol"].values[rep],
})

# ---------- attach to bond-months ----------
lk = link.dropna(subset=["gvkey"]).copy()
lk["gvkey"] = lk["gvkey"].astype(np.int64)
out = link[["cusip", "mend", "midx"]].merge(
    lk[["cusip", "mend", "gvkey"]], on=["cusip", "mend"], how="left")
out = out.merge(act, on=["gvkey", "midx"], how="left")
res = pd.DataFrame({
    "cusip": out["cusip"].astype(str),
    "date": out["mend"].astype("datetime64[ns]"),
    "value": out["value"].astype("float64"),
})
res = res.drop_duplicates(["cusip", "date"], keep="first")

import os
os.makedirs("/output", exist_ok=True)
res.to_parquet("/output/result.parquet", index=False)
