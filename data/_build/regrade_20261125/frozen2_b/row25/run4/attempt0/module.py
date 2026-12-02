import pandas as pd, numpy as np
import os

df = pd.read_parquet("/inputs/supplied_oas.parquet", columns=["cusip", "date", "oas"])
df["cusip"] = df["cusip"].astype(str).str.strip().str.upper()
df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
df = df.dropna(subset=["cusip", "date"])
df = df.drop_duplicates(["cusip", "date"], keep="last")

cur = df[["cusip", "date", "oas"]].copy()
lag = df[["cusip", "date", "oas"]].copy()
# the observation at date d is the t-6 value for month end d + 6 months
lag["date"] = (lag["date"] + pd.offsets.MonthEnd(0) + pd.DateOffset(months=6)) + pd.offsets.MonthEnd(0)
lag = lag.rename(columns={"oas": "oas_lag"})

m = cur.merge(lag, on=["cusip", "date"], how="left")
ok = m["oas"].notna() & m["oas_lag"].notna()
val = np.full(len(m), np.nan)
a = np.log(np.maximum(m.loc[ok, "oas_lag"].to_numpy(float), 1e-4))
b = np.log(np.maximum(m.loc[ok, "oas"].to_numpy(float), 1e-4))
val[ok.to_numpy()] = a - b
m["value"] = val

out = m[["cusip", "date", "value"]].copy()
out["value"] = out["value"].astype("float64")
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
