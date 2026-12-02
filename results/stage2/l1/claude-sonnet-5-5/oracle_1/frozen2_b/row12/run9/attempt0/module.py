import numpy as np
import pandas as pd

df = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "ret_vw"])
df["cusip"] = df["cusip"].astype(object)
df = df[df["cusip"].notna()].copy()
df["cusip"] = df["cusip"].astype(str)
df["key"] = df["cusip"].str.strip().str.upper()
df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
df["m"] = df["date"].dt.year * 12 + (df["date"].dt.month - 1)
df["ret"] = df["ret_vw"].astype("float64")
df = df.drop_duplicates(["key", "m"], keep="last").reset_index(drop=True)

# integer bond id
codes, _ = pd.factorize(df["key"])
df["id"] = codes.astype(np.int64)
m0 = df["m"].min()
span = int(df["m"].max() - m0 + 1)
idx = df["id"].values * span + (df["m"].values - m0)
s = pd.Series(df["ret"].values, index=idx)

total = np.zeros(len(df))
ok = np.ones(len(df), dtype=bool)
for k in range(1, 6):
    lag_idx = df["id"].values * span + (df["m"].values - m0 - k)
    valid_pos = (df["m"].values - m0 - k) >= 0
    vals = s.reindex(lag_idx).values
    vals = np.where(valid_pos, vals, np.nan)
    ok &= ~np.isnan(vals)
    total += np.nan_to_num(vals)

ok &= df["ret"].notna().values
value = np.where(ok, total, np.nan)

out = pd.DataFrame({
    "cusip": df["cusip"].astype(str).values,
    "date": df["date"].values.astype("datetime64[ns]"),
    "value": value.astype("float64"),
})
import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
