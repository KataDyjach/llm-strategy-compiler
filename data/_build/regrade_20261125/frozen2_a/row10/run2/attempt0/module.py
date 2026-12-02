import os
import numpy as np
import pandas as pd

link = pd.read_parquet("/inputs/link.parquet", columns=["cusip", "date", "permno"])
link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
link["date"] = pd.to_datetime(link["date"]).astype("datetime64[ns]")
link["me"] = (link["date"].dt.to_period("M").dt.to_timestamp("M")).astype("datetime64[ns]")
link = link.drop_duplicates(["cusip", "me"]).reset_index(drop=True)

# trading calendar from the market index
idx = pd.read_parquet("/inputs/crsp_index_daily.parquet", columns=["dlycaldt"])
tdays = np.sort(pd.to_datetime(idx["dlycaldt"]).dt.normalize().unique()).astype("datetime64[D]")

daily = pd.read_parquet("/inputs/crsp_daily.parquet", columns=["PERMNO", "DlyCalDt", "DlyRet"])
daily = daily.dropna(subset=["DlyRet"])
daily["d"] = pd.to_datetime(daily["DlyCalDt"]).dt.normalize()
daily = daily.drop_duplicates(["PERMNO", "d"]).sort_values(["PERMNO", "d"])
perm = daily["PERMNO"].to_numpy()
dd = daily["d"].to_numpy().astype("datetime64[D]")
rr = daily["DlyRet"].to_numpy(dtype=float)
del daily

bounds = {}
if len(perm):
    chg = np.flatnonzero(np.diff(perm)) + 1
    starts = np.r_[0, chg]
    ends = np.r_[chg, len(perm)]
    for s, e in zip(starts, ends):
        bounds[perm[s]] = (s, e)

pm = link.dropna(subset=["permno"])[["permno", "me"]].drop_duplicates()
pm["permno"] = pm["permno"].astype("int64")

# window end per month end: latest trading day strictly before month end
mes = pm["me"].drop_duplicates().to_numpy().astype("datetime64[D]")
pos = np.searchsorted(tdays, mes, side="left") - 1
end_map = {}
for m, p in zip(mes, pos):
    end_map[m] = tdays[p] if p >= 0 else None

res = []
for p, grp in pm.groupby("permno"):
    if p not in bounds:
        continue
    s, e = bounds[p]
    d = dd[s:e]
    r = rr[s:e]
    for me in grp["me"].to_numpy().astype("datetime64[D]"):
        end = end_map[me]
        if end is None:
            continue
        start = end - np.timedelta64(180, "D")
        i0 = np.searchsorted(d, start, side="right")
        i1 = np.searchsorted(d, end, side="right")
        if i1 - i0 >= 2:
            v = np.std(r[i0:i1], ddof=1) * np.sqrt(252.0)
            res.append((p, me, v))

vol = pd.DataFrame(res, columns=["permno", "me", "value"])
vol["me"] = pd.to_datetime(vol["me"]).astype("datetime64[ns]")
vol["permno"] = vol["permno"].astype("int64")

out = link.copy()
out["permno"] = out["permno"].astype("float64")
vol["permno"] = vol["permno"].astype("float64")
out = out.merge(vol, on=["permno", "me"], how="left")
out = out[["cusip", "me", "value"]].rename(columns={"me": "date"})
out["value"] = out["value"].astype("float64")
out["date"] = out["date"].astype("datetime64[ns]")

os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
