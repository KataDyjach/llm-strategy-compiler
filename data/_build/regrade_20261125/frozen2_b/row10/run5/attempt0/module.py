import numpy as np
import pandas as pd

link = pd.read_parquet("/inputs/link.parquet", columns=["cusip", "date", "permno"])
link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
link["date"] = pd.to_datetime(link["date"]).astype("datetime64[ns]")
link["me"] = link["date"] + pd.offsets.MonthEnd(0)
link = link.drop_duplicates(["cusip", "me"], keep="first")

# monthly CRSP existence
mon = pd.read_parquet("/inputs/crsp_monthly.parquet", columns=["PERMNO", "MthCalDt"])
mon["me"] = pd.to_datetime(mon["MthCalDt"]) + pd.offsets.MonthEnd(0)
mon_keys = mon[["PERMNO", "me"]].drop_duplicates().rename(columns={"PERMNO": "permno"})
mon_keys["has_m"] = True
del mon

# daily
idx = pd.read_parquet("/inputs/crsp_index_daily.parquet", columns=["dlycaldt", "vwretd"])
idx["d"] = pd.to_datetime(idx["dlycaldt"])
idx = idx.dropna(subset=["vwretd"]).drop_duplicates("d", keep="first")
idx = idx[["d", "vwretd"]]

dly = pd.read_parquet("/inputs/crsp_daily.parquet", columns=["PERMNO", "DlyCalDt", "DlyRet"])
dly["d"] = pd.to_datetime(dly["DlyCalDt"])
dly = dly.merge(idx, on="d", how="left")
dly["diff"] = dly["DlyRet"] - dly["vwretd"]
dly = dly.dropna(subset=["diff"])
dly = dly.drop_duplicates(["PERMNO", "d"], keep="first")
dly = dly.sort_values(["PERMNO", "d"])
perm_arr = dly["PERMNO"].to_numpy()
day_arr = (dly["d"].to_numpy().astype("datetime64[D]").astype("int64"))
val_arr = dly["diff"].to_numpy(dtype=float)
del dly

# group boundaries
uniq, starts = np.unique(perm_arr, return_index=True)
ends = np.append(starts[1:], len(perm_arr))
bounds = {p: (s, e) for p, s, e in zip(uniq, starts, ends)}

# keys to compute
keys = link.dropna(subset=["permno"]).copy()
keys["permno"] = keys["permno"].astype("int64")
keys = keys.merge(mon_keys, on=["permno", "me"], how="left")
keys = keys[keys["has_m"].fillna(False).astype(bool)]
pm = keys[["permno", "me"]].drop_duplicates()

res = {}
for p, grp in pm.groupby("permno"):
    if p not in bounds:
        continue
    s, e = bounds[p]
    dd = day_arr[s:e]
    vv = val_arr[s:e]
    for me in grp["me"]:
        med = np.datetime64(me, "D").astype("int64")
        lim = med - 1  # day before month end
        hi = np.searchsorted(dd, med, side="left")  # days < month end
        if hi == 0:
            continue
        we = dd[hi - 1]
        if we < lim - 10:
            continue
        lo = np.searchsorted(dd, we - 180, side="right")  # > we-180
        n = hi - lo
        if n < 2:
            continue
        x = vv[lo:hi]
        res[(p, me)] = np.sqrt(252.0) * np.std(x, ddof=1)

r = pd.DataFrame(
    [(k[0], k[1], v) for k, v in res.items()], columns=["permno", "me", "value"]
)
out = link[["cusip", "me", "permno"]].merge(r, on=["permno", "me"], how="left")
out = out.rename(columns={"me": "date"})
out = out[["cusip", "date", "value"]]
out["value"] = out["value"].astype("float64")
out["date"] = out["date"].astype("datetime64[ns]")
out = out.drop_duplicates(["cusip", "date"])

import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
