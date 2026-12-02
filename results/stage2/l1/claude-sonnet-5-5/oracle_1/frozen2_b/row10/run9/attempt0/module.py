import numpy as np
import pandas as pd

link = pd.read_parquet("/inputs/link.parquet", columns=["cusip", "date", "permno"])
link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
link["date"] = pd.to_datetime(link["date"]).astype("datetime64[ns]")
link["permno"] = link["permno"].astype("Int64")
link = link.drop_duplicates(["cusip", "date"], keep="first")
link["month_end"] = (link["date"] + pd.offsets.MonthEnd(0)).astype("datetime64[ns]")
link["ym"] = link["date"].dt.year * 12 + link["date"].dt.month - 1

# monthly CRSP observation existence
mon = pd.read_parquet("/inputs/crsp_monthly.parquet", columns=["PERMNO", "MthCalDt"])
d = pd.to_datetime(mon["MthCalDt"])
mon["ym"] = d.dt.year * 12 + d.dt.month - 1
mon_keys = mon[["PERMNO", "ym"]].drop_duplicates()
mon_keys["has_m"] = True
mon_keys = mon_keys.rename(columns={"PERMNO": "permno"})
mon_keys["permno"] = mon_keys["permno"].astype("int64")

# daily differences
idx = pd.read_parquet("/inputs/crsp_index_daily.parquet", columns=["dlycaldt", "vwretd"])
idx["d"] = pd.to_datetime(idx["dlycaldt"]).astype("datetime64[ns]")
idx = idx.drop_duplicates("d", keep="first")[["d", "vwretd"]]

dly = pd.read_parquet("/inputs/crsp_daily.parquet", columns=["PERMNO", "DlyCalDt", "DlyRet"])
dly["d"] = pd.to_datetime(dly["DlyCalDt"]).astype("datetime64[ns]")
dly = dly.drop(columns=["DlyCalDt"])
dly = dly.merge(idx, on="d", how="left")
dly["diff"] = dly["DlyRet"] - dly["vwretd"]
dly = dly[dly["diff"].notna()]
dly = dly.drop_duplicates(["PERMNO", "d"], keep="first")
dly = dly.sort_values(["PERMNO", "d"])
del idx

# targets
tg = link.dropna(subset=["permno"]).copy()
tg["permno"] = tg["permno"].astype("int64")
tg = tg.merge(mon_keys, on=["permno", "ym"], how="left")
tg = tg[tg["has_m"].notna()]
pm = tg[["permno", "month_end"]].drop_duplicates()

DAY = np.timedelta64(1, "D")
res_rows = []
pm_groups = {k: v["month_end"].values for k, v in pm.groupby("permno")}
dl_perm = dly["PERMNO"].values
dl_d = dly["d"].values
dl_x = dly["diff"].values
bounds = np.flatnonzero(np.diff(dl_perm)) + 1
starts = np.concatenate([[0], bounds])
ends = np.concatenate([bounds, [len(dl_perm)]])
sqrt252 = np.sqrt(252.0)
out_p, out_m, out_v = [], [], []
for s, e in zip(starts, ends):
    p = int(dl_perm[s])
    if p not in pm_groups:
        continue
    dd = dl_d[s:e]
    xx = dl_x[s:e]
    mes = pm_groups[p]
    # latest trading day strictly before month end
    pos = np.searchsorted(dd, mes, side="left") - 1
    for me, k in zip(mes, pos):
        v = np.nan
        if k >= 0:
            we = dd[k]
            if (me - DAY - we) <= np.timedelta64(10, "D"):
                lo = np.searchsorted(dd, we - np.timedelta64(180, "D"), side="right")
                n = k + 1 - lo
                if n >= 2:
                    v = sqrt252 * np.std(xx[lo:k + 1], ddof=1)
        out_p.append(p)
        out_m.append(me)
        out_v.append(v)

vol = pd.DataFrame({"permno": out_p, "month_end": pd.to_datetime(out_m), "value": out_v})
vol["month_end"] = vol["month_end"].astype("datetime64[ns]")

res = link[["cusip", "month_end", "permno"]].merge(vol, on=["permno", "month_end"], how="left")
res = res.rename(columns={"month_end": "date"})
res["value"] = res["value"].astype("float64")
res = res[["cusip", "date", "value"]].drop_duplicates(["cusip", "date"], keep="first")

import os
os.makedirs("/output", exist_ok=True)
res.to_parquet("/output/result.parquet", index=False)
