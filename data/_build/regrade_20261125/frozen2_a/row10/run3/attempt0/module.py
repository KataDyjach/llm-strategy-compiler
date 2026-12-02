import numpy as np
import pandas as pd

IN = "/inputs/"

# ---- link ----
link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "permno"])
link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
link["date"] = pd.to_datetime(link["date"]).astype("datetime64[ns]")
link["month"] = link["date"].dt.to_period("M")
link = link.drop_duplicates(["cusip", "month"], keep="first").reset_index(drop=True)
me = link["month"].dt.to_timestamp("D", how="end").dt.normalize()
link["me"] = me.astype("datetime64[ns]")

# ---- daily returns ----
d = pd.read_parquet(IN + "crsp_daily.parquet", columns=["PERMNO", "DlyCalDt", "DlyRet"])
d = d.dropna(subset=["DlyRet"])
d["day"] = (pd.to_datetime(d["DlyCalDt"]).astype("datetime64[ns]").astype("int64")
            // 86_400_000_000_000).astype("int64")
d = d.drop_duplicates(["PERMNO", "day"])
d["key"] = d["PERMNO"].astype("int64") * 100000 + d["day"]
d = d.sort_values("key")
keys = d["key"].to_numpy()
r = d["DlyRet"].to_numpy(dtype="float64")
c1 = np.concatenate([[0.0], np.cumsum(r)])
c2 = np.concatenate([[0.0], np.cumsum(r * r)])

# ---- market trading calendar ----
idx = pd.read_parquet(IN + "crsp_index_daily.parquet", columns=["dlycaldt"])
cal = np.unique((pd.to_datetime(idx["dlycaldt"]).astype("datetime64[ns]").astype("int64")
                 // 86_400_000_000_000).astype("int64"))
dcal = np.unique(d["day"].to_numpy())
cal = np.unique(np.concatenate([cal, dcal])) if len(cal) == 0 else cal

me_day = (link["me"].astype("int64") // 86_400_000_000_000).to_numpy()
pos = np.searchsorted(cal, me_day, side="left") - 1  # latest day strictly < month end
valid_end = pos >= 0
end_day = np.where(valid_end, cal[np.clip(pos, 0, len(cal) - 1)], 0)

perm = link["permno"]
has = perm.notna().to_numpy() & valid_end
p = perm.fillna(0).astype("int64").to_numpy()

lo = np.searchsorted(keys, p * 100000 + (end_day - 180 + 1), side="left")
hi = np.searchsorted(keys, p * 100000 + end_day, side="right")
n = hi - lo
s1 = c1[hi] - c1[lo]
s2 = c2[hi] - c2[lo]
with np.errstate(invalid="ignore", divide="ignore"):
    var = (s2 - s1 * s1 / n) / (n - 1)
var = np.maximum(var, 0.0)
vol = np.sqrt(var) * np.sqrt(252.0)
ok = has & (n >= 2)
vol = np.where(ok, vol, np.nan)

out = pd.DataFrame({
    "cusip": link["cusip"].astype(str),
    "date": link["me"].astype("datetime64[ns]"),
    "value": vol.astype("float64"),
})
import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
