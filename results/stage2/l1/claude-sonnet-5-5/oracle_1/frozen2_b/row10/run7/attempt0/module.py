import numpy as np
import pandas as pd

K = 100000  # days multiplier for composite key

link = pd.read_parquet("/inputs/link.parquet", columns=["cusip", "date", "permno"])
link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
link["date"] = pd.to_datetime(link["date"]).astype("datetime64[ns]")
me = (link["date"] + pd.offsets.MonthEnd(0)).astype("datetime64[ns]")
link["me"] = me

# monthly observation existence
mon = pd.read_parquet("/inputs/crsp_monthly.parquet", columns=["PERMNO", "MthCalDt"])
mon["ym"] = pd.to_datetime(mon["MthCalDt"]).dt.year * 12 + pd.to_datetime(mon["MthCalDt"]).dt.month
mon_keys = np.unique(mon["PERMNO"].astype("int64").values * 10000 + mon["ym"].values)
del mon

# daily
idx = pd.read_parquet("/inputs/crsp_index_daily.parquet", columns=["dlycaldt", "vwretd"])
idx["d"] = pd.to_datetime(idx["dlycaldt"])
idx = idx.drop_duplicates("d").set_index("d")["vwretd"]

d = pd.read_parquet("/inputs/crsp_daily.parquet", columns=["PERMNO", "DlyCalDt", "DlyRet"])
d["d"] = pd.to_datetime(d["DlyCalDt"])
d["mkt"] = d["d"].map(idx)
d["diff"] = d["DlyRet"] - d["mkt"]
d = d[d["diff"].notna()]
d = d.drop_duplicates(["PERMNO", "d"], keep="first")
d = d.sort_values(["PERMNO", "d"], kind="mergesort")
perm = d["PERMNO"].values.astype(np.int64)
days = (d["d"].values.astype("datetime64[D]").astype(np.int64))
x = d["diff"].values.astype(np.float64)
del d
# demean per permno for numerical stability
s = pd.Series(x).groupby(perm).transform("mean").values
x = x - s
key = perm * K + days
c1 = np.concatenate([[0.0], np.cumsum(x)])
c2 = np.concatenate([[0.0], np.cumsum(x * x)])

lp = link["permno"]
valid = lp.notna().values
pm = lp.fillna(-1).astype("int64").values
me_days = link["me"].values.astype("datetime64[D]").astype(np.int64)

res = np.full(len(link), np.nan)
# monthly observation
ym = link["me"].dt.year.values * 12 + link["me"].dt.month.values
has_mon = np.isin(pm * 10000 + ym, mon_keys) & valid

target = pm * K + (me_days - 1)
hi = np.searchsorted(key, target, side="right") - 1  # last index <= target
ok = has_mon & (hi >= 0)
hi_c = np.where(hi >= 0, hi, 0)
ok &= (perm[hi_c] == pm)
end_days = days[hi_c]
ok &= end_days >= (me_days - 1 - 10)
lo = np.searchsorted(key, pm * K + (end_days - 180), side="right")
n = hi - lo + 1
ok &= n >= 2
n_s = np.where(ok, n, 2)
lo_c = np.where(ok, lo, 0)
hi1 = np.where(ok, hi + 1, 2)
S1 = c1[hi1] - c1[lo_c]
S2 = c2[hi1] - c2[lo_c]
var = (S2 - S1 * S1 / n_s) / (n_s - 1)
var = np.clip(var, 0, None)
vol = np.sqrt(252.0) * np.sqrt(var)
res[ok] = vol[ok]

out = pd.DataFrame({"cusip": link["cusip"].values,
                    "date": link["me"].values,
                    "value": res})
out = out.drop_duplicates(["cusip", "date"], keep="first")
import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
