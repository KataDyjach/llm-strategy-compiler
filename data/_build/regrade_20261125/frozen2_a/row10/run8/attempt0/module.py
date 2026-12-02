import numpy as np
import pandas as pd

# ---------- link ----------
link = pd.read_parquet("/inputs/link.parquet", columns=["cusip", "date", "permno"])
link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
link["date"] = pd.to_datetime(link["date"]).astype("datetime64[ns]")
link["mend"] = (link["date"] + pd.offsets.MonthEnd(0)).astype("datetime64[ns]")
link = link.drop_duplicates(["cusip", "mend"], keep="first").reset_index(drop=True)

# ---------- trading calendar ----------
idx = pd.read_parquet("/inputs/crsp_index_daily.parquet", columns=["dlycaldt"])
cal = np.sort(pd.to_datetime(idx["dlycaldt"]).astype("datetime64[ns]").unique())
cal_days = cal.astype("datetime64[D]").astype(np.int64)

# ---------- daily returns ----------
d = pd.read_parquet("/inputs/crsp_daily.parquet", columns=["PERMNO", "DlyCalDt", "DlyRet"])
d = d.dropna(subset=["DlyRet"])
d["day"] = pd.to_datetime(d["DlyCalDt"]).values.astype("datetime64[D]").astype(np.int64)
d = d.drop_duplicates(["PERMNO", "day"])
d = d.sort_values(["PERMNO", "day"])
perm = d["PERMNO"].to_numpy(np.int64)
day = d["day"].to_numpy(np.int64)
r = d["DlyRet"].to_numpy(np.float64)
# centre returns to improve numerical stability of sums of squares
r = r - r.mean()
key = perm * 100000 + day  # day numbers < 100000 (up to year ~2243)
cs = np.concatenate([[0.0], np.cumsum(r)])
cs2 = np.concatenate([[0.0], np.cumsum(r * r)])

# ---------- window ends and computation ----------
pm = link[["permno", "mend"]].dropna().drop_duplicates()
pm["permno"] = pm["permno"].astype(np.int64)
mend_day = pm["mend"].values.astype("datetime64[D]").astype(np.int64)
# latest trading day strictly before the calendar month end
pos = np.searchsorted(cal_days, mend_day, side="left") - 1
valid = pos >= 0
end = np.where(valid, cal_days[np.clip(pos, 0, None)], 0)
start = end - 180  # observations strictly after this date
p = pm["permno"].to_numpy(np.int64)
lo = np.searchsorted(key, p * 100000 + start, side="right")
hi = np.searchsorted(key, p * 100000 + end, side="right")
n = (hi - lo).astype(np.float64)
s = cs[hi] - cs[lo]
s2 = cs2[hi] - cs2[lo]
with np.errstate(invalid="ignore", divide="ignore"):
    var = (s2 - s * s / n) / (n - 1)
var = np.where(var < 0, 0.0, var)
vol = np.sqrt(var) * np.sqrt(252.0)
vol = np.where((n >= 2) & valid, vol, np.nan)
pm["value"] = vol

out = link.merge(pm[["permno", "mend", "value"]], on=["permno", "mend"], how="left")
res = pd.DataFrame({
    "cusip": out["cusip"].astype(str),
    "date": out["mend"].astype("datetime64[ns]"),
    "value": out["value"].astype(np.float64),
})

import os
os.makedirs("/output", exist_ok=True)
res.to_parquet("/output/result.parquet", index=False)
