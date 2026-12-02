import numpy as np
import pandas as pd

df = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "ret_vw"])
df["cusip"] = df["cusip"].astype(object)
df = df[df["cusip"].notna()].copy()
df["cusip"] = df["cusip"].astype(str).str.strip().str.upper()
df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
df["ret_vw"] = df["ret_vw"].astype("float64")
df["m"] = df["date"].dt.to_period("M")

# one row per bond-month
df = df.drop_duplicates(["cusip", "m"], keep="last").reset_index(drop=True)

# wide calendar grid (contiguous months) so the window is in calendar months
mmin, mmax = df["m"].min(), df["m"].max()
months = pd.period_range(mmin, mmax, freq="M")
mi = (df["m"].astype("int64") - mmin.ordinal).to_numpy()
codes, uniques = pd.factorize(df["cusip"])

wide = np.full((len(months), len(uniques)), np.nan)
valid = df["ret_vw"].notna().to_numpy() & np.isfinite(df["ret_vw"].to_numpy())
wide[mi[valid], codes[valid]] = df["ret_vw"].to_numpy()[valid]

w = pd.DataFrame(wide)
sd = w.rolling(window=24, min_periods=12).std(ddof=1).to_numpy()

df["value"] = sd[mi, codes]
out = df[["cusip", "date", "value"]].copy()
out["value"] = out["value"].astype("float64")

import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
