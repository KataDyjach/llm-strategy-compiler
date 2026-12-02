import pandas as pd, numpy as np

df = pd.read_parquet("/inputs/supplied_oas.parquet", columns=["cusip", "date", "oas"])
df["cusip"] = df["cusip"].astype(str).str.strip().str.upper()
df["date"] = pd.to_datetime(df["date"]).dt.to_period("M")
# log only for positive, finite OAS; otherwise treated as unobserved
oas = df["oas"].where(np.isfinite(df["oas"]) & (df["oas"] > 0))
df["lo"] = np.log(oas)
df = df.dropna(subset=["lo"])
df = df.drop_duplicates(["cusip", "date"], keep="last")

lag = df[["cusip", "date", "lo"]].copy()
lag["date"] = lag["date"] + 6
lag = lag.rename(columns={"lo": "lo_lag"})

m = df.merge(lag, on=["cusip", "date"], how="left")
m["value"] = (m["lo_lag"] - m["lo"]).astype("float64")  # log(OAS_{t-6}) - log(OAS_t)
m["date"] = m["date"].dt.to_timestamp(how="end").dt.normalize().astype("datetime64[ns]")
out = m[["cusip", "date", "value"]]

import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
