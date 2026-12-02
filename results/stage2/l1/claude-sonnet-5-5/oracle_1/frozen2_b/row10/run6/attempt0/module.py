import numpy as np
import pandas as pd

link = pd.read_parquet("/inputs/link.parquet", columns=["cusip", "date", "permno"])
link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
link["date"] = pd.to_datetime(link["date"]).astype("datetime64[ns]")
link["me"] = link["date"].dt.to_period("M").dt.to_timestamp("M").astype("datetime64[ns]")
link["month"] = link["date"].dt.to_period("M")

# monthly observation existence
mon = pd.read_parquet("/inputs/crsp_monthly.parquet", columns=["PERMNO", "MthCalDt"])
mon["month"] = pd.to_datetime(mon["MthCalDt"]).dt.to_period("M")
mon = mon[["PERMNO", "month"]].drop_duplicates()
mon["PERMNO"] = mon["PERMNO"].astype("int64")
mon["has_m"] = True

# daily data
d = pd.read_parquet("/inputs/crsp_daily.parquet", columns=["PERMNO", "DlyCalDt", "DlyRet"])
idx = pd.read_parquet("/inputs/crsp_index_daily.parquet", columns=["dlycaldt", "vwretd"])
idx = idx.drop_duplicates("dlycaldt")
d = d.merge(idx, left_on="DlyCalDt", right_on="dlycaldt", how="left")
d["diff"] = d["DlyRet"] - d["vwretd"]
d = d[d["diff"].notna()]
d["day"] = pd.to_datetime(d["DlyCalDt"]).values.astype("datetime64[D]").astype("int64")
d = d.drop_duplicates(["PERMNO", "day"], keep="first")
d = d.sort_values(["PERMNO", "day"], kind="mergesort")
perm = d["PERMNO"].values.astype("int64")
day = d["day"].values.astype("int64")
x = d["diff"].values.astype("float64")
key = perm * 1_000_000 + day
S1 = np.concatenate([[0.0], np.cumsum(x)])
S2 = np.concatenate([[0.0], np.cumsum(x * x)])

# unique permno-month pairs
valid = link["permno"].notna()
pairs = link.loc[valid, ["permno", "month", "me"]].copy()
pairs["permno"] = pairs["permno"].astype("int64")
pairs = pairs.drop_duplicates(["permno", "month"])
pairs = pairs.merge(mon, left_on=["permno", "month"], right_on=["PERMNO", "month"], how="left")
pairs["has_m"] = pairs["has_m"].fillna(False).astype(bool)

p = pairs["permno"].values
me_day = pairs["me"].values.astype("datetime64[D]").astype("int64")
limit = me_day - 1  # latest allowed day: strictly before month end
ie = np.searchsorted(key, p * 1_000_000 + limit, side="right") - 1
ie_c = np.clip(ie, 0, len(key) - 1)
ok = (ie >= 0) & (perm[ie_c] == p)
end_day = np.where(ok, day[ie_c], -10**9)
ok &= end_day >= (me_day - 1 - 10)
ok &= pairs["has_m"].values
start_key = p * 1_000_000 + (end_day - 180)
istart = np.searchsorted(key, start_key, side="right")  # days > end-180
n = ie_c - istart + 1
ok &= n >= 2
n_safe = np.where(ok, n, 2)
s1 = S1[ie_c + 1] - S1[np.clip(istart, 0, len(x))]
s2 = S2[ie_c + 1] - S2[np.clip(istart, 0, len(x))]
ss = np.maximum(s2 - s1 * s1 / n_safe, 0.0)
vol = np.sqrt(252.0) * np.sqrt(ss / (n_safe - 1))
vol = np.where(ok, vol, np.nan)
pairs["value"] = vol

out = link[["cusip", "date", "permno", "month", "me"]].copy()
out["permno"] = out["permno"].astype("Int64")
pm = pairs[["permno", "month", "value"]]
out["permno_i"] = out["permno"].fillna(-1).astype("int64")
out = out.merge(pm.rename(columns={"permno": "permno_i"}), on=["permno_i", "month"], how="left")
res = pd.DataFrame({"cusip": out["cusip"].astype(str),
                    "date": out["me"].astype("datetime64[ns]"),
                    "value": out["value"].astype("float64")})
res = res.drop_duplicates(["cusip", "date"]).reset_index(drop=True)

import os
os.makedirs("/output", exist_ok=True)
res.to_parquet("/output/result.parquet", index=False)
