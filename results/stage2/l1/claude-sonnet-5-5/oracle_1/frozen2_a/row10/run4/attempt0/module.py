import numpy as np
import pandas as pd

link = pd.read_parquet("/inputs/link.parquet", columns=["cusip", "date", "permno"])
link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
link["date"] = pd.to_datetime(link["date"]).astype("datetime64[ns]")
link["mend"] = (link["date"] + pd.offsets.MonthEnd(0)).astype("datetime64[ns]")

daily = pd.read_parquet("/inputs/crsp_daily.parquet", columns=["PERMNO", "DlyCalDt", "DlyRet"])
daily = daily.dropna(subset=["DlyRet"])
daily["d"] = pd.to_datetime(daily["DlyCalDt"]).values.astype("datetime64[D]").astype(np.int64)
daily = daily.drop_duplicates(subset=["PERMNO", "d"])
daily = daily.sort_values(["PERMNO", "d"])

idx = pd.read_parquet("/inputs/crsp_index_daily.parquet", columns=["dlycaldt", "vwretd"])
idx = idx.dropna(subset=["vwretd"])
cal = np.unique(pd.to_datetime(idx["dlycaldt"]).values.astype("datetime64[D]").astype(np.int64))

# unique (permno, month end) keys
keys = link.dropna(subset=["permno"])[["permno", "mend"]].drop_duplicates()
keys["permno"] = keys["permno"].astype("int64")
mend_d = keys["mend"].values.astype("datetime64[D]").astype(np.int64)
# window end: latest market trading day strictly before the calendar month end
pos = np.searchsorted(cal, mend_d, side="left") - 1
valid = pos >= 0
wend = np.where(valid, cal[np.clip(pos, 0, len(cal) - 1)], 0)
keys["wend"] = wend
keys["valid"] = valid
keys["vol"] = np.nan

permnos = daily["PERMNO"].values
dd = daily["d"].values
rr = daily["DlyRet"].values.astype(float)
bounds = np.flatnonzero(np.r_[True, permnos[1:] != permnos[:-1], True])
start = {permnos[bounds[i]]: (bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1)}

vol = np.full(len(keys), np.nan)
kp = keys["permno"].values
kw = keys["wend"].values
kv = keys["valid"].values
order = np.argsort(kp, kind="stable")
kps = kp[order]
kb = np.flatnonzero(np.r_[True, kps[1:] != kps[:-1], True])
for i in range(len(kb) - 1):
    rows = order[kb[i]:kb[i + 1]]
    p = kps[kb[i]]
    if p not in start:
        continue
    a, b = start[p]
    d = dd[a:b]
    r = rr[a:b]
    r = r - r.mean()
    c1 = np.r_[0.0, np.cumsum(r)]
    c2 = np.r_[0.0, np.cumsum(r * r)]
    we = kw[rows]
    hi = np.searchsorted(d, we, side="right")
    lo = np.searchsorted(d, we - 180, side="right")
    n = hi - lo
    s1 = c1[hi] - c1[lo]
    s2 = c2[hi] - c2[lo]
    with np.errstate(invalid="ignore", divide="ignore"):
        var = (s2 - s1 * s1 / n) / (n - 1)
    var = np.where((n >= 2) & kv[rows], np.maximum(var, 0.0), np.nan)
    vol[rows] = np.sqrt(var) * np.sqrt(252.0)

keys["value"] = vol
out = link[["cusip", "mend", "permno"]].merge(
    keys[["permno", "mend", "value"]].assign(permno=lambda x: x["permno"].astype("Int64")),
    on=["permno", "mend"], how="left")
out = out.rename(columns={"mend": "date"})[["cusip", "date", "value"]]
out["value"] = out["value"].astype("float64")
out = out.drop_duplicates(subset=["cusip", "date"])
out["date"] = out["date"].astype("datetime64[ns]")

import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
