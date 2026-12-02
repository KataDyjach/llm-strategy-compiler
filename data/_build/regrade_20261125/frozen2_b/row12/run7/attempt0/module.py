import numpy as np
import pandas as pd
import os

df = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "ret_vw"])
df["cusip"] = df["cusip"].astype(object).astype(str).str.strip().str.upper()
df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
df["ret_vw"] = df["ret_vw"].astype("float64")
df["m"] = df["date"].dt.year * 12 + df["date"].dt.month - 1

# one row per bond-month
df = df.drop_duplicates(["cusip", "m"], keep="last").reset_index(drop=True)

base = df[["cusip", "date", "m", "ret_vw"]].copy()
total = np.zeros(len(base))
valid = base["ret_vw"].notna().to_numpy()  # observed return at t

for k in range(1, 6):
    lag = df[["cusip", "m", "ret_vw"]].copy()
    lag["m"] = lag["m"] + k
    lag = lag.rename(columns={"ret_vw": "r_lag"})
    merged = base[["cusip", "m"]].merge(lag, on=["cusip", "m"], how="left")
    r = merged["r_lag"].to_numpy()
    valid &= ~np.isnan(r)
    total = total + np.where(np.isnan(r), 0.0, r)

value = np.where(valid, total, np.nan)
out = pd.DataFrame({
    "cusip": base["cusip"].astype(str),
    "date": base["date"].astype("datetime64[ns]"),
    "value": value.astype("float64"),
})
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
