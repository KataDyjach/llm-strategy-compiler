import numpy as np
import pandas as pd

IN = "/inputs/"

# ---------- quarterly data ----------
cols = ["GVKEY", "datadate", "fyearq", "fqtr", "rdq", "atq", "saleq"]
q1 = pd.read_parquet(IN + "ccm_quarterly.parquet", columns=cols)
q2 = pd.read_parquet(IN + "ccm_quarterly_d1.parquet", columns=cols)
q = pd.concat([q1, q2], ignore_index=True)
del q1, q2

q["gvkey"] = q["GVKEY"].astype("int64")
q["dd"] = pd.to_datetime(q["datadate"], errors="coerce")
q["rd"] = pd.to_datetime(q["rdq"], errors="coerce")
q = q.dropna(subset=["dd", "fyearq", "fqtr"])
at = q["atq"].where(q["atq"] > 0)
q["ratio"] = q["saleq"] / at
q["ratio"] = q["ratio"].replace([np.inf, -np.inf], np.nan)
q["has"] = q["ratio"].notna()

# dedupe on (gvkey, datadate): prefer a row with a defined ratio
q = q.sort_values(["gvkey", "dd", "has"], ascending=[True, True, False])
q = q.drop_duplicates(["gvkey", "dd"], keep="first")

# fiscal-quarter position
q["pos"] = q["fyearq"].astype("int64") * 4 + q["fqtr"].astype("int64")
q = q.sort_values(["gvkey", "pos", "dd"])
q = q.drop_duplicates(["gvkey", "pos"], keep="last")
q = q.sort_values(["gvkey", "pos"]).reset_index(drop=True)

# rolling std over 80 fiscal-quarter positions, min 10 observations
q["fd"] = pd.to_datetime(q["pos"].astype("int64"), unit="D")
r = (q.set_index("fd").groupby("gvkey")["ratio"]
       .rolling("80D", min_periods=10).std())
q["vol"] = r.values

# usable month index
dd_m = q["dd"].dt.year * 12 + q["dd"].dt.month - 1
rd_m = q["rd"].dt.year * 12 + q["rd"].dt.month - 1
ok = q["rd"].notna() & (q["rd"] >= q["dd"])
q["m0"] = np.where(ok, rd_m, dd_m + 4).astype("int64")

# keep only quarters that are newer (by position) than all quarters usable earlier
qs = q[["gvkey", "pos", "m0", "vol"]].sort_values(["gvkey", "m0", "pos"]).reset_index(drop=True)
qs["cmax_prev"] = qs.groupby("gvkey")["pos"].transform(lambda s: s.cummax().shift(1))
qs = qs[qs["cmax_prev"].isna() | (qs["pos"] > qs["cmax_prev"])]
qs = qs[["gvkey", "m0", "vol"]].sort_values("m0").reset_index(drop=True)

# ---------- link / observation keys ----------
lk = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
lk["cusip"] = lk["cusip"].astype(str).str.strip().str.upper()
lk["date"] = pd.to_datetime(lk["date"]).dt.to_period("M").dt.to_timestamp() + pd.offsets.MonthEnd(0)
lk = lk.drop_duplicates(["cusip", "date"], keep="first").reset_index(drop=True)
lk["tm"] = (lk["date"].dt.year * 12 + lk["date"].dt.month - 1).astype("int64")

valid = lk["gvkey"].notna()
obs = lk.loc[valid, ["cusip", "date", "tm", "gvkey"]].copy()
obs["gvkey"] = obs["gvkey"].astype("int64")
obs = obs.sort_values("tm")
m = pd.merge_asof(obs, qs, left_on="tm", right_on="m0", by="gvkey", direction="backward")
m.loc[(m["tm"] - m["m0"]) > 5, "vol"] = np.nan  # six calendar months incl. first usable
m.loc[m["m0"].isna(), "vol"] = np.nan

res = lk[["cusip", "date"]].merge(m[["cusip", "date", "vol"]], on=["cusip", "date"], how="left")
res = res.rename(columns={"vol": "value"})
res["value"] = res["value"].astype("float64")
res["cusip"] = res["cusip"].astype(str)
res["date"] = pd.to_datetime(res["date"]).astype("datetime64[ns]")
res = res.drop_duplicates(["cusip", "date"])

import os
os.makedirs("/output", exist_ok=True)
res[["cusip", "date", "value"]].to_parquet("/output/result.parquet", index=False)
