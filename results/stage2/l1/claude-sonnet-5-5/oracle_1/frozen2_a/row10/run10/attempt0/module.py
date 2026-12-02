import numpy as np
import pandas as pd
import os

link = pd.read_parquet("/inputs/link.parquet", columns=["cusip", "date", "permno"])
link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
link["date"] = pd.to_datetime(link["date"]).astype("datetime64[ns]")
link["me"] = (link["date"] + pd.offsets.MonthEnd(0)).astype("datetime64[ns]")
link["permno"] = link["permno"].astype("Int64")

daily = pd.read_parquet("/inputs/crsp_daily.parquet", columns=["PERMNO", "DlyCalDt", "DlyRet"])
daily = daily.dropna(subset=["DlyRet"])
daily["d"] = pd.to_datetime(daily["DlyCalDt"]).astype("datetime64[ns]")
daily = daily.drop_duplicates(subset=["PERMNO", "d"])
daily = daily.sort_values(["PERMNO", "d"])

# unique (permno, month end) needed
pairs = link.dropna(subset=["permno"])[["permno", "me"]].drop_duplicates()
pairs["permno"] = pairs["permno"].astype("int64")

res_parts = []
dgroups = {k: v for k, v in daily.groupby("PERMNO", sort=False)}
DAY = np.timedelta64(1, "D")
for pno, grp in pairs.groupby("permno"):
    g = dgroups.get(pno)
    if g is None:
        continue
    dates = g["d"].values
    r = g["DlyRet"].values.astype(float)
    x = r - r.mean()
    c1 = np.concatenate([[0.0], np.cumsum(x)])
    c2 = np.concatenate([[0.0], np.cumsum(x * x)])
    me = grp["me"].values
    # last usable day strictly before month end
    hi = np.searchsorted(dates, me, side="left")  # count of dates < me
    valid = hi > 0
    hi_c = np.where(valid, hi, 1)
    end = dates[hi_c - 1]
    start = end - 180 * DAY
    lo = np.searchsorted(dates, start, side="right")  # dates > start
    n = hi_c - lo
    ok = valid & (n >= 2)
    s1 = c1[hi_c] - c1[lo]
    s2 = c2[hi_c] - c2[lo]
    nn = np.where(ok, n, 2).astype(float)
    var = (s2 - s1 * s1 / nn) / (nn - 1)
    var = np.maximum(var, 0.0)
    vol = np.sqrt(var * 252.0)
    vol = np.where(ok, vol, np.nan)
    res_parts.append(pd.DataFrame({"permno": pno, "me": me, "value": vol}))

if res_parts:
    res = pd.concat(res_parts, ignore_index=True)
else:
    res = pd.DataFrame({"permno": [], "me": [], "value": []})

link["permno_i"] = link["permno"].astype("float64")
link2 = link.copy()
link2["permno"] = link2["permno"].astype("float64")
res["permno"] = res["permno"].astype("float64")
out = link2.merge(res, on=["permno", "me"], how="left")
out = out[["cusip", "me", "value"]].rename(columns={"me": "date"})
out["value"] = out["value"].astype("float64")
out = out.drop_duplicates(subset=["cusip", "date"])
out["date"] = out["date"].astype("datetime64[ns]")

os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
