import os
import numpy as np
import pandas as pd

df = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "ret_vw"])
df["cusip"] = df["cusip"].astype(object).astype(str).str.strip().str.upper()
df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
df["ret_vw"] = df["ret_vw"].astype("float64")
df = df.drop_duplicates(["cusip", "date"], keep="last").reset_index(drop=True)

# integer month index
df["m"] = df["date"].dt.year * 12 + df["date"].dt.month

base = df[["cusip", "m", "ret_vw"]]
prod = np.ones(len(df))
valid = np.ones(len(df), dtype=bool)
keys = df[["cusip", "m"]]
for k in range(1, 6):
    lag = base.copy()
    lag["m"] = lag["m"] + k  # return at m-k aligned to month m
    lag = lag.rename(columns={"ret_vw": "r"})
    mg = keys.merge(lag, on=["cusip", "m"], how="left")
    r = mg["r"].to_numpy()
    valid &= ~np.isnan(r)
    prod *= (1.0 + np.where(np.isnan(r), 0.0, r))

value = np.where(valid, prod - 1.0, np.nan)
out = pd.DataFrame({"cusip": df["cusip"].astype(str),
                    "date": df["date"],
                    "value": value.astype("float64")})

os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
