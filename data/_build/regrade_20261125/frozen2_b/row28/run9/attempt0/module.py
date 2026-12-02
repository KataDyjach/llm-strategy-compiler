import numpy as np
import pandas as pd

df = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "ret_vw", "tret"])
df["cusip"] = df["cusip"].astype(object)
df = df[df["cusip"].notna()].copy()
df["cusip"] = df["cusip"].astype(str)
df["key"] = df["cusip"].str.strip().str.upper()
df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
df["cr"] = df["ret_vw"].astype("float64") - df["tret"].astype("float64")

orig = df.drop_duplicates("key").set_index("key")["cusip"]

# month index (calendar month periods)
df["m"] = df["date"].dt.year * 12 + df["date"].dt.month - 1
df = df.drop_duplicates(["key", "m"], keep="last")
mmin, mmax = int(df["m"].min()), int(df["m"].max())
nm = mmax - mmin + 1
keys, kidx = np.unique(df["key"].values, return_inverse=True)
mat = np.full((len(keys), nm), np.nan)
mat[kidx, df["m"].values - mmin] = df["cr"].values

W = 36
pad = np.full((len(keys), W - 1), np.nan)
full = np.concatenate([pad, mat], axis=1)

out_vals = np.full((len(keys), nm), np.nan)
for j in range(nm):
    win = full[:, j:j + W]
    cur = win[:, -1]
    cnt = np.sum(~np.isnan(win), axis=1)
    ok = (~np.isnan(cur)) & (cnt >= 12)
    if not ok.any():
        continue
    sub = np.sort(win[ok], axis=1)  # NaN sorted last
    out_vals[ok, j] = sub[:, 1]

ii, jj = np.nonzero(~np.isnan(out_vals))
months = mmin + jj
dates = pd.to_datetime(
    pd.PeriodIndex.from_ordinals(months - 1970 * 12, freq="M").to_timestamp(how="end").normalize()
    if False else
    [pd.Timestamp(year=int(m // 12), month=int(m % 12) + 1, day=1) + pd.offsets.MonthEnd(0) for m in months]
)
res = pd.DataFrame({
    "cusip": orig.reindex(keys[ii]).values,
    "date": np.asarray(dates, dtype="datetime64[ns]"),
    "value": out_vals[ii, jj].astype("float64"),
})
# include missing-valued keys omitted (treated as missing)
import os
os.makedirs("/output", exist_ok=True)
res.to_parquet("/output/result.parquet", index=False)
