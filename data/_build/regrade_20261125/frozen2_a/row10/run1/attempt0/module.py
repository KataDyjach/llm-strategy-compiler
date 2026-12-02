import numpy as np
import pandas as pd

link = pd.read_parquet("/inputs/link.parquet", columns=["cusip", "date", "permno"])
link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
link["date"] = pd.to_datetime(link["date"]).astype("datetime64[ns]")
link["me"] = (link["date"] + pd.offsets.MonthEnd(0)).astype("datetime64[ns]")
link = link.drop_duplicates(["cusip", "me"], keep="first").reset_index(drop=True)

d = pd.read_parquet("/inputs/crsp_daily.parquet", columns=["PERMNO", "DlyCalDt", "DlyRet"])
d = d.dropna(subset=["DlyRet"])
d["dt"] = pd.to_datetime(d["DlyCalDt"]).astype("datetime64[ns]")
d = d.drop_duplicates(["PERMNO", "dt"])
d = d.sort_values(["PERMNO", "dt"])

permno = link["permno"].to_numpy(dtype="float64", na_value=np.nan) if str(link["permno"].dtype) == "Int64" else link["permno"].to_numpy(dtype="float64")
vals = np.full(len(link), np.nan)
me_i8 = link["me"].to_numpy().astype("datetime64[ns]").astype("int64")
DAY = 86400 * 10**9

valid = ~np.isnan(permno)
idx_by_p = pd.Series(np.arange(len(link))[valid]).groupby(permno[valid]).apply(lambda s: s.to_numpy())

for p, g in d.groupby("PERMNO", sort=False):
    if p not in idx_by_p.index:
        continue
    rows = idx_by_p[p]
    t = g["dt"].to_numpy().astype("datetime64[ns]").astype("int64")
    r = g["DlyRet"].to_numpy(dtype="float64")
    r = r - r.mean()
    c1 = np.concatenate([[0.0], np.cumsum(r)])
    c2 = np.concatenate([[0.0], np.cumsum(r * r)])
    me = me_i8[rows]
    end = np.searchsorted(t, me, side="left") - 1  # last obs strictly before month end
    ok = end >= 0
    endc = np.where(ok, end, 0)
    tend = t[endc]
    start = np.searchsorted(t, tend - 180 * DAY, side="right")  # obs strictly after end-180d
    n = endc + 1 - start
    ok &= n >= 2
    nn = np.where(ok, n, 2)
    s1 = c1[endc + 1] - c1[start]
    s2 = c2[endc + 1] - c2[start]
    var = (s2 - s1 * s1 / nn) / (nn - 1)
    var = np.maximum(var, 0.0)
    out = np.sqrt(var * 252.0)
    out[~ok] = np.nan
    vals[rows] = out

res = pd.DataFrame({"cusip": link["cusip"], "date": link["me"], "value": vals.astype("float64")})
import os
os.makedirs("/output", exist_ok=True)
res.to_parquet("/output/result.parquet", index=False)
