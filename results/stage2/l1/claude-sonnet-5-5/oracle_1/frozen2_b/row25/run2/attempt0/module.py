import numpy as np
import pandas as pd

df = pd.read_parquet("/inputs/supplied_oas.parquet", columns=["cusip", "date", "oas"])
df["cusip"] = df["cusip"].astype(str).str.strip().str.upper()
df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
df = df[df["oas"].notna() & np.isfinite(df["oas"])]
df = df.drop_duplicates(["cusip", "date"], keep="last")

df["lo"] = np.log(np.maximum(df["oas"].astype(float), 1e-4))

# calendar month index
df["m"] = df["date"].dt.year * 12 + df["date"].dt.month
past = df[["cusip", "m", "lo"]].copy()
past["m"] = past["m"] + 6          # value at t-6 aligned to month t
past = past.rename(columns={"lo": "lo_lag"})

out = df.merge(past, on=["cusip", "m"], how="left")
out["value"] = (out["lo_lag"] - out["lo"]).astype("float64")

res = out[["cusip", "date", "value"]].copy()
res["cusip"] = res["cusip"].astype(str)
res["date"] = res["date"].astype("datetime64[ns]")

import os
os.makedirs("/output", exist_ok=True)
res.to_parquet("/output/result.parquet", index=False)
