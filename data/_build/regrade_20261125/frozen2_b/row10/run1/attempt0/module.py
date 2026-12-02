import numpy as np
import pandas as pd

link = pd.read_parquet("/inputs/link.parquet", columns=["cusip", "date", "permno"])
link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
link["date"] = pd.to_datetime(link["date"]).astype("datetime64[ns]")
link["me"] = link["date"] + pd.offsets.MonthEnd(0)
link = link.drop_duplicates(["cusip", "me"]).reset_index(drop=True)

# monthly observation existence
mon = pd.read_parquet("/inputs/crsp_monthly.parquet", columns=["PERMNO", "MthCalDt"])
mon["me"] = pd.to_datetime(mon["MthCalDt"]).astype("datetime64[ns]") + pd.offsets.MonthEnd(0)
mon_keys = set(zip(mon["PERMNO"].astype("int64").tolist(), mon["me"].values.astype("int64").tolist()))
del mon

# daily market-adjusted returns
idx = pd.read_parquet("/inputs/crsp_index_daily.parquet", columns=["dlycaldt", "vwretd"])
idx["d"] = pd.to_datetime(idx["dlycaldt"]).astype("datetime64[ns]")
idx = idx.dropna(subset=["vwretd"]).drop_duplicates("d")[["d", "vwretd"]]

dly = pd.read_parquet("/inputs/crsp_daily.parquet", columns=["PERMNO", "DlyCalDt", "DlyRet"])
dly["d"] = pd.to_datetime(dly["DlyCalDt"]).astype("datetime64[ns]")
dly = dly.drop(columns="DlyCalDt").merge(idx, on="d", how="left")
dly["diff"] = dly["DlyRet"] - dly["vwretd"]
dly = dly.dropna(subset=["diff"])
dly = dly.drop_duplicates(["PERMNO", "d"], keep="first")
dly = dly.sort_values(["PERMNO", "d"], kind="stable")
perm = dly["PERMNO"].values.astype("int64")
dday = dly["d"].values.astype("datetime64[D]").astype("int64")  # days since epoch
dval = dly["diff"].values.astype("float64")
del dly

bounds = {}
if len(perm):
    starts = np.r_[0, np.flatnonzero(np.diff(perm)) + 1]
    ends = np.r_[starts[1:], len(perm)]
    for s, e in zip(starts, ends):
        bounds[int(perm[s])] = (s, e)

pairs = link.dropna(subset=["permno"])[["permno", "me"]].drop_duplicates()
res = {}
sq = np.sqrt(252.0)
for p, me in zip(pairs["permno"].astype("int64").tolist(), pairs["me"].values):
    me_i = int(me.astype("int64"))
    if (p, me_i) not in mon_keys:
        continue
    b = bounds.get(p)
    if b is None:
        continue
    s, e = b
    med = int(me.astype("datetime64[D]").astype("int64"))
    days = dday[s:e]
    k = np.searchsorted(days, med, side="left")  # first index >= month end
    if k == 0:
        continue
    wend = days[k - 1]  # latest day strictly before month end
    if wend < med - 11:  # within ten days of the day before month end
        continue
    lo = np.searchsorted(days, wend - 180, side="right")  # > wend-180
    x = dval[s + lo:s + k]
    if len(x) < 2:
        continue
    res[(p, me_i)] = sq * np.sqrt(((x - x.mean()) ** 2).sum() / (len(x) - 1))

vals = np.full(len(link), np.nan)
pm = link["permno"]
pv = pm.fillna(-1).astype("int64").values
mev = link["me"].values.astype("int64")
for i in range(len(link)):
    if pv[i] >= 0:
        v = res.get((int(pv[i]), int(mev[i])))
        if v is not None:
            vals[i] = v

out = pd.DataFrame({"cusip": link["cusip"].astype(str),
                    "date": link["me"].astype("datetime64[ns]"),
                    "value": vals.astype("float64")})
import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
