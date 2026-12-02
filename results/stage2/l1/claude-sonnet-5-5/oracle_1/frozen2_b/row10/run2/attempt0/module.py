import numpy as np
import pandas as pd

LINK = "/inputs/link.parquet"
MON = "/inputs/crsp_monthly.parquet"
DLY = "/inputs/crsp_daily.parquet"
IDX = "/inputs/crsp_index_daily.parquet"

# ---- link
link = pd.read_parquet(LINK, columns=["cusip", "date", "permno"])
link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
link["date"] = pd.to_datetime(link["date"]).values.astype("datetime64[M]")
link = link.drop_duplicates(["cusip", "date"], keep="first").reset_index(drop=True)
link["me"] = (link["date"].values.astype("datetime64[M]") + 1).astype("datetime64[D]") - np.timedelta64(1, "D")
link["me"] = link["me"].astype("datetime64[ns]")

# ---- monthly existence
mon = pd.read_parquet(MON, columns=["PERMNO", "MthCalDt"])
mon["ym"] = pd.to_datetime(mon["MthCalDt"]).values.astype("datetime64[M]").astype("int64")
mon_keys = np.unique(mon["PERMNO"].values.astype("int64") * 100000 + mon["ym"].values)
del mon

# ---- daily differences
idx = pd.read_parquet(IDX, columns=["dlycaldt", "vwretd"])
idx["d"] = pd.to_datetime(idx["dlycaldt"])
idx = idx.dropna(subset=["vwretd"]).drop_duplicates("d").set_index("d")["vwretd"]

d = pd.read_parquet(DLY, columns=["PERMNO", "DlyCalDt", "DlyRet"])
d["d"] = pd.to_datetime(d["DlyCalDt"])
d = d.drop(columns="DlyCalDt")
d["m"] = d["d"].map(idx) if False else idx.reindex(d["d"]).values
d["x"] = d["DlyRet"].values - d["m"].values
d = d.dropna(subset=["x"])
d = d.drop_duplicates(["PERMNO", "d"], keep="first")
d["day"] = d["d"].values.astype("datetime64[D]").astype("int64")
d = d.sort_values(["PERMNO", "day"], kind="mergesort")
perm = d["PERMNO"].values.astype("int64")
day = d["day"].values.astype("int64")
x = d["x"].values.astype("float64")
del d
BIG = 1_000_000
key = perm * BIG + day
x = x - x.mean()
c1 = np.concatenate([[0.0], np.cumsum(x)])
c2 = np.concatenate([[0.0], np.cumsum(x * x)])

# ---- queries
lk = link.dropna(subset=["permno"]).copy()
q_perm = lk["permno"].astype("int64").values
q_me = lk["me"].values.astype("datetime64[D]").astype("int64")
q_ym = lk["date"].values.astype("datetime64[M]").astype("int64")
target = q_me - 1

has_mon = np.isin(q_perm * 100000 + q_ym, mon_keys)

pos = np.searchsorted(key, q_perm * BIG + target, side="right") - 1
valid = pos >= 0
pos_c = np.where(valid, pos, 0)
valid &= perm[pos_c] == q_perm
end_day = np.where(valid, day[pos_c], 0)
valid &= (target - end_day) <= 10
start = np.searchsorted(key, q_perm * BIG + (end_day - 180), side="right")
n = pos_c - start + 1
valid &= (n >= 2) & has_mon
n_s = np.where(valid, n, 2)
s1 = c1[pos_c + 1] - c1[np.where(valid, start, 0)]
s2 = c2[pos_c + 1] - c2[np.where(valid, start, 0)]
var = (s2 - s1 * s1 / n_s) / (n_s - 1)
var = np.maximum(var, 0.0)
vol = np.sqrt(252.0) * np.sqrt(var)
vol = np.where(valid, vol, np.nan)

lk["value"] = vol
out = link[["cusip", "me"]].merge(
    lk[["cusip", "me", "value"]], on=["cusip", "me"], how="left")
out = out.rename(columns={"me": "date"})
out["date"] = pd.to_datetime(out["date"]).astype("datetime64[ns]")
out["value"] = out["value"].astype("float64")
out = out.drop_duplicates(["cusip", "date"])

import os
os.makedirs("/output", exist_ok=True)
out[["cusip", "date", "value"]].to_parquet("/output/result.parquet", index=False)
