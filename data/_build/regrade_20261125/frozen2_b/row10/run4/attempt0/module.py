import numpy as np
import pandas as pd

link = pd.read_parquet("/inputs/link.parquet", columns=["cusip", "date", "permno"])
link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
link["date"] = pd.to_datetime(link["date"]).astype("datetime64[ns]")
link["me"] = (link["date"].dt.to_period("M").dt.to_timestamp("M")).astype("datetime64[ns]")
link = link.drop_duplicates(["cusip", "me"], keep="first").reset_index(drop=True)

# monthly observations
mon = pd.read_parquet("/inputs/crsp_monthly.parquet", columns=["PERMNO", "MthCalDt"])
mon["ym"] = pd.to_datetime(mon["MthCalDt"]).dt.to_period("M")
mon_keys = set(zip(mon["PERMNO"].astype("int64").values, mon["ym"].astype("int64").values))
del mon

# daily data
idx = pd.read_parquet("/inputs/crsp_index_daily.parquet", columns=["dlycaldt", "vwretd"])
idx["d"] = pd.to_datetime(idx["dlycaldt"])
idx = idx.drop_duplicates("d", keep="first")[["d", "vwretd"]]

dly = pd.read_parquet("/inputs/crsp_daily.parquet", columns=["PERMNO", "DlyCalDt", "DlyRet"])
dly["d"] = pd.to_datetime(dly["DlyCalDt"])
dly = dly.drop(columns="DlyCalDt").merge(idx, on="d", how="left")
dly["diff"] = dly["DlyRet"] - dly["vwretd"]
dly = dly[dly["diff"].notna()]
dly = dly.drop_duplicates(["PERMNO", "d"], keep="first")
dly = dly.sort_values(["PERMNO", "d"], kind="mergesort")
perm_arr = dly["PERMNO"].values.astype("int64")
day_arr = dly["d"].values.astype("datetime64[D]").astype("int64")
diff_arr = dly["diff"].values.astype("float64")
del dly

# index of each permno's slice
uperm, start = np.unique(perm_arr, return_index=True)
end_pos = np.append(start[1:], len(perm_arr))
slice_of = {int(p): (s, e) for p, s, e in zip(uperm, start, end_pos)}

# unique (permno, month-end) pairs needed
lk = link[link["permno"].notna()].copy()
lk["permno"] = lk["permno"].astype("int64")
pairs = lk[["permno", "me"]].drop_duplicates().reset_index(drop=True)
pairs["ym"] = pairs["me"].dt.to_period("M").astype("int64")
me_days = pairs["me"].values.astype("datetime64[D]").astype("int64")
pm = pairs["permno"].values
ymv = pairs["ym"].values

vals = np.full(len(pairs), np.nan)
sq252 = np.sqrt(252.0)
for i in range(len(pairs)):
    p = int(pm[i])
    if (p, int(ymv[i])) not in mon_keys:
        continue
    sl = slice_of.get(p)
    if sl is None:
        continue
    s, e = sl
    days = day_arr[s:e]
    me = me_days[i]
    j = np.searchsorted(days, me - 1, side="right") - 1  # last day <= me-1
    if j < 0:
        continue
    wend = days[j]
    if (me - 1) - wend > 10:
        continue
    lo = np.searchsorted(days, wend - 180, side="right")  # days > wend-180
    x = diff_arr[s + lo: s + j + 1]
    n = len(x)
    if n < 2:
        continue
    m = x.mean()
    var = ((x - m) ** 2).sum() / (n - 1)
    vals[i] = sq252 * np.sqrt(var)

pairs["value"] = vals
out = link.merge(
    pairs.assign(permno=pairs["permno"].astype("int64"))[["permno", "me", "value"]]
    .rename(columns={"permno": "permno_"}),
    left_on=[link["permno"].astype("Int64"), "me"],
    right_on=[pairs["permno"].astype("Int64").rename("key_0") if False else "permno_", "me"],
    how="left",
) if False else None

lk2 = link.copy()
lk2["permno"] = lk2["permno"].astype("Int64")
pairs2 = pairs[["permno", "me", "value"]].copy()
pairs2["permno"] = pairs2["permno"].astype("Int64")
out = lk2.merge(pairs2, on=["permno", "me"], how="left")
res = pd.DataFrame({
    "cusip": out["cusip"].astype(str),
    "date": out["me"].astype("datetime64[ns]"),
    "value": out["value"].astype("float64"),
})
res = res.drop_duplicates(["cusip", "date"], keep="first")

import os
os.makedirs("/output", exist_ok=True)
res.to_parquet("/output/result.parquet", index=False)
