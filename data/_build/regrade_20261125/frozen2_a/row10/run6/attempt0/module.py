import numpy as np
import pandas as pd

link = pd.read_parquet("/inputs/link.parquet", columns=["cusip", "date", "permno"])
link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
link["date"] = pd.to_datetime(link["date"]).astype("datetime64[ns]")
link = link.dropna(subset=["permno"]).copy()
link["permno"] = link["permno"].astype("int64")
link["mend"] = (link["date"].dt.to_period("M").dt.to_timestamp("M")).astype("datetime64[ns]")
link = link.drop_duplicates(["cusip", "mend"])

d = pd.read_parquet("/inputs/crsp_daily.parquet", columns=["PERMNO", "DlyCalDt", "DlyRet"])
d = d.dropna(subset=["DlyRet"])
d["dt"] = pd.to_datetime(d["DlyCalDt"]).astype("datetime64[ns]")
d = d.drop_duplicates(["PERMNO", "dt"]).sort_values(["PERMNO", "dt"])
d = d[np.isfinite(d["DlyRet"].values)]
pm = d["PERMNO"].values
days = d["dt"].values.astype("datetime64[D]").astype("int64")
ret = d["DlyRet"].values.astype("float64")
bounds = np.flatnonzero(np.diff(pm)) + 1
starts = np.r_[0, bounds]
ends = np.r_[bounds, len(pm)]
pos = {int(pm[s]): (s, e) for s, e in zip(starts, ends)}

pairs = link[["permno", "mend"]].drop_duplicates()
vals = np.full(len(pairs), np.nan)
pp = pairs["permno"].values
me = pairs["mend"].values.astype("datetime64[D]").astype("int64")
order = np.argsort(pp, kind="stable")
i = 0
n = len(pairs)
while i < n:
    j = i
    while j < n and pp[order[j]] == pp[order[i]]:
        j += 1
    idx = order[i:j]
    p = int(pp[order[i]])
    if p in pos:
        s, e = pos[p]
        dd = days[s:e]
        r = ret[s:e]
        r = r - r.mean()
        c1 = np.r_[0.0, np.cumsum(r)]
        c2 = np.r_[0.0, np.cumsum(r * r)]
        m = me[idx]
        hi = np.searchsorted(dd, m, side="left")  # count of days < month end
        valid = hi > 0
        hi_c = np.where(valid, hi, 1)
        wend = dd[hi_c - 1]
        lo = np.searchsorted(dd, wend - 180, side="right")
        cnt = hi - lo
        ok = valid & (cnt >= 2)
        s1 = c1[hi] - c1[np.minimum(lo, hi)]
        s2 = c2[hi] - c2[np.minimum(lo, hi)]
        cn = np.where(ok, cnt, 2)
        var = (s2 - s1 * s1 / cn) / (cn - 1)
        var = np.maximum(var, 0.0)
        v = np.sqrt(var * 252.0)
        vals[idx] = np.where(ok, v, np.nan)
    i = j

pairs = pairs.copy()
pairs["value"] = vals
out = link[["cusip", "mend", "permno"]].merge(pairs, on=["permno", "mend"], how="left")
out = out.rename(columns={"mend": "date"})[["cusip", "date", "value"]]
out["date"] = out["date"].astype("datetime64[ns]")
out["value"] = out["value"].astype("float64")
out = out.drop_duplicates(["cusip", "date"])

import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
