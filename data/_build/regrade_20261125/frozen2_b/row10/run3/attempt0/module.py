import numpy as np
import pandas as pd

link = pd.read_parquet("/inputs/link.parquet", columns=["cusip", "date", "permno"])
link["cusip"] = link["cusip"].astype("string").str.strip().str.upper()
link = link.dropna(subset=["permno"]).copy()
link["permno"] = link["permno"].astype("int64")
link["date"] = pd.to_datetime(link["date"]).astype("datetime64[ns]")
link["me"] = (link["date"] + pd.offsets.MonthEnd(0)).astype("datetime64[ns]")
link["ym"] = link["date"].dt.year * 12 + link["date"].dt.month

# monthly observations
mon = pd.read_parquet("/inputs/crsp_monthly.parquet", columns=["PERMNO", "MthCalDt"])
md = pd.to_datetime(mon["MthCalDt"])
mon["ym"] = md.dt.year * 12 + md.dt.month
mon = mon[["PERMNO", "ym"]].drop_duplicates()
mon = mon.rename(columns={"PERMNO": "permno"})
mon["has_m"] = True
mon["permno"] = mon["permno"].astype("int64")

# daily
idx = pd.read_parquet("/inputs/crsp_index_daily.parquet", columns=["dlycaldt", "vwretd"])
idx["date"] = pd.to_datetime(idx["dlycaldt"])
idx = idx.dropna(subset=["vwretd"]).drop_duplicates("date")[["date", "vwretd"]]

dly = pd.read_parquet("/inputs/crsp_daily.parquet", columns=["PERMNO", "DlyCalDt", "DlyRet"])
dly["date"] = pd.to_datetime(dly["DlyCalDt"])
dly = dly.drop(columns="DlyCalDt")
dly = dly.merge(idx, on="date", how="left")
dly["x"] = dly["DlyRet"] - dly["vwretd"]
dly = dly.dropna(subset=["x"])
dly = dly.drop_duplicates(["PERMNO", "date"], keep="first")
dly = dly.sort_values(["PERMNO", "date"], kind="mergesort")

# months needed per permno
need = link[["permno", "me", "ym"]].drop_duplicates()
need = need.merge(mon, on=["permno", "ym"], how="left")
need = need[need["has_m"].notna()]
need_g = {k: v["me"].values for k, v in need.groupby("permno")}

DAY = np.timedelta64(1, "D")
res_p, res_me, res_v = [], [], []
for p, g in dly.groupby("PERMNO", sort=False):
    if p not in need_g:
        continue
    d = g["date"].values.astype("datetime64[D]")
    x = g["x"].values.astype(float)
    x = x - x.mean()
    cs = np.concatenate([[0.0], np.cumsum(x)])
    cs2 = np.concatenate([[0.0], np.cumsum(x * x)])
    mes = np.unique(need_g[p]).astype("datetime64[D]")
    limit = mes - DAY
    i_end = np.searchsorted(d, limit, side="right") - 1
    ok = i_end >= 0
    ie = np.where(ok, i_end, 0)
    wend = d[ie]
    ok &= wend >= (limit - 10 * DAY)
    i_start = np.searchsorted(d, wend - 180 * DAY, side="right")
    n = ie - i_start + 1
    ok &= n >= 2
    n_s = np.where(ok, n, 2)
    s1 = cs[ie + 1] - cs[i_start]
    s2 = cs2[ie + 1] - cs2[i_start]
    ss = np.maximum(s2 - s1 * s1 / n_s, 0.0)
    vol = np.sqrt(252.0) * np.sqrt(ss / (n_s - 1))
    vol = np.where(ok, vol, np.nan)
    res_p.append(np.full(len(mes), p))
    res_me.append(mes.astype("datetime64[ns]"))
    res_v.append(vol)

if res_p:
    vol_df = pd.DataFrame({"permno": np.concatenate(res_p),
                           "me": np.concatenate(res_me),
                           "value": np.concatenate(res_v)})
else:
    vol_df = pd.DataFrame({"permno": [], "me": pd.to_datetime([]), "value": []})

out = link[["cusip", "permno", "me"]].merge(vol_df, on=["permno", "me"], how="left")
out = out.rename(columns={"me": "date"})
out = out.drop_duplicates(["cusip", "date"], keep="first")
out["value"] = out["value"].astype("float64")
out["cusip"] = out["cusip"].astype(str)
out["date"] = out["date"].astype("datetime64[ns]")
out = out[["cusip", "date", "value"]]

import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
