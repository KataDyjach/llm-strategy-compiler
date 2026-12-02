import numpy as np
import pandas as pd

link = pd.read_parquet("/inputs/link.parquet", columns=["cusip", "date", "permno"])
link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
link["date"] = pd.to_datetime(link["date"]).astype("datetime64[ns]")
link["me"] = (link["date"] + pd.offsets.MonthEnd(0)).astype("datetime64[ns]")

# monthly observation requirement
mon = pd.read_parquet("/inputs/crsp_monthly.parquet", columns=["PERMNO", "MthCalDt", "MthRet"])
mon = mon[mon["MthRet"].notna()]
mon["me"] = (pd.to_datetime(mon["MthCalDt"]) + pd.offsets.MonthEnd(0)).astype("datetime64[ns]")
mon = mon[["PERMNO", "me"]].drop_duplicates()
mon["has_m"] = True

pm = link[["permno", "me"]].dropna().drop_duplicates()
pm["permno"] = pm["permno"].astype("int64")
pm = pm.merge(mon.rename(columns={"PERMNO": "permno"}), on=["permno", "me"], how="left")
pm = pm[pm["has_m"].notna()][["permno", "me"]].reset_index(drop=True)

# daily market-adjusted returns
idx = pd.read_parquet("/inputs/crsp_index_daily.parquet", columns=["dlycaldt", "vwretd"])
idx["d"] = pd.to_datetime(idx["dlycaldt"]).astype("datetime64[ns]")
idx = idx.drop_duplicates("d").set_index("d")["vwretd"]

dly = pd.read_parquet("/inputs/crsp_daily.parquet", columns=["PERMNO", "DlyCalDt", "DlyRet"])
dly["d"] = pd.to_datetime(dly["DlyCalDt"]).astype("datetime64[ns]")
dly = dly[dly["PERMNO"].isin(pm["permno"].unique())]
dly["x"] = dly["DlyRet"].values - dly["d"].map(idx).values
dly = dly[dly["x"].notna()]
dly = dly.drop_duplicates(["PERMNO", "d"], keep="first")
dly = dly.sort_values(["PERMNO", "d"], kind="mergesort")

DAY = np.int64(86400 * 10**9)
res = []
dp = dly["PERMNO"].values
dd = dly["d"].values.astype("datetime64[ns]").astype("int64") // DAY
dx = dly["x"].values
bounds = np.flatnonzero(np.diff(dp)) + 1
starts = np.r_[0, bounds]
ends = np.r_[bounds, len(dp)]
pm_g = {k: v for k, v in pm.groupby("permno")}
for s, e in zip(starts, ends):
    p = dp[s]
    if p not in pm_g:
        continue
    g = pm_g[p]
    days = dd[s:e]
    x = dx[s:e]
    x = x - x.mean()
    c1 = np.r_[0.0, np.cumsum(x)]
    c2 = np.r_[0.0, np.cumsum(x * x)]
    me = g["me"].values.astype("datetime64[ns]").astype("int64") // DAY
    ie = np.searchsorted(days, me, side="left") - 1  # last day strictly before month end
    ok = ie >= 0
    ie_c = np.where(ok, ie, 0)
    wend = days[ie_c]
    ok &= wend >= (me - 1 - 10)
    st = np.searchsorted(days, wend - 180, side="right")  # days > wend-180
    n = ie_c + 1 - st
    ok &= n >= 2
    n_c = np.where(n > 0, n, 1)
    s1 = c1[ie_c + 1] - c1[st]
    s2 = c2[ie_c + 1] - c2[st]
    ss = s2 - s1 * s1 / n_c
    var = np.maximum(ss, 0) / np.maximum(n_c - 1, 1)
    vol = np.sqrt(252.0) * np.sqrt(var)
    vol = np.where(ok, vol, np.nan)
    res.append(pd.DataFrame({"permno": p, "me": g["me"].values, "value": vol}))

if res:
    vol_df = pd.concat(res, ignore_index=True)
else:
    vol_df = pd.DataFrame({"permno": pd.Series(dtype="int64"),
                           "me": pd.Series(dtype="datetime64[ns]"),
                           "value": pd.Series(dtype="float64")})

out = link[["cusip", "me", "permno"]].copy()
out["permno"] = out["permno"].astype("Int64")
vol_df["permno"] = vol_df["permno"].astype("Int64")
out = out.merge(vol_df, on=["permno", "me"], how="left")
out = out.rename(columns={"me": "date"})[["cusip", "date", "value"]]
out["value"] = out["value"].astype("float64")
out = out.drop_duplicates(["cusip", "date"], keep="first").reset_index(drop=True)
out["date"] = out["date"].astype("datetime64[ns]")

import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
