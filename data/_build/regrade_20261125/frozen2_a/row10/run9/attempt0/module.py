import numpy as np
import pandas as pd

link = pd.read_parquet("/inputs/link.parquet", columns=["cusip", "date", "permno"])
link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
link["date"] = pd.to_datetime(link["date"]).astype("datetime64[ns]")
link["me"] = (link["date"] + pd.offsets.MonthEnd(0)).astype("datetime64[ns]")
link = link.drop_duplicates(["cusip", "me"], keep="first").reset_index(drop=True)

daily = pd.read_parquet("/inputs/crsp_daily.parquet", columns=["PERMNO", "DlyCalDt", "DlyRet"])
daily = daily.dropna(subset=["DlyRet"])
daily = daily[np.isfinite(daily["DlyRet"].values)]
daily["d"] = (pd.to_datetime(daily["DlyCalDt"]).values.astype("datetime64[D]")
              .astype(np.int64))
daily = daily.drop_duplicates(["PERMNO", "d"])
daily = daily.sort_values(["PERMNO", "d"]).reset_index(drop=True)
M = 1_000_000
key = daily["PERMNO"].values.astype(np.int64) * M + daily["d"].values
r = daily["DlyRet"].values.astype(np.float64)
c1 = np.concatenate([[0.0], np.cumsum(r)])
c2 = np.concatenate([[0.0], np.cumsum(r * r)])

idx = pd.read_parquet("/inputs/crsp_index_daily.parquet", columns=["dlycaldt"])
cal = np.unique(pd.to_datetime(idx["dlycaldt"]).values.astype("datetime64[D]").astype(np.int64))

me_unique = np.sort(link["me"].unique())
me_days = me_unique.astype("datetime64[D]").astype(np.int64)
# latest trading day strictly before month end
pos = np.searchsorted(cal, me_days, side="left") - 1
end_days = np.where(pos >= 0, cal[np.clip(pos, 0, None)], -10**9)
emap = pd.DataFrame({"me": me_unique, "end": end_days})
link = link.merge(emap, on="me", how="left")

vals = np.full(len(link), np.nan)
ok = link["permno"].notna().values & (link["end"].values > -10**8)
pm = link["permno"].values
pm = np.where(ok, pm, 0).astype(np.int64)
end = link["end"].values.astype(np.int64)
start = end - 180
lo = np.searchsorted(key, pm * M + start, side="right")
hi = np.searchsorted(key, pm * M + end, side="right")
n = (hi - lo).astype(np.float64)
s1 = c1[hi] - c1[lo]
s2 = c2[hi] - c2[lo]
good = ok & (n >= 2)
nn = np.where(good, n, 2.0)
var = (s2 - s1 * s1 / nn) / (nn - 1)
var = np.maximum(var, 0.0)
vol = np.sqrt(var) * np.sqrt(252.0)
vals = np.where(good, vol, np.nan)

out = pd.DataFrame({"cusip": link["cusip"].astype(str),
                    "date": link["me"].astype("datetime64[ns]"),
                    "value": vals.astype(np.float64)})
import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
