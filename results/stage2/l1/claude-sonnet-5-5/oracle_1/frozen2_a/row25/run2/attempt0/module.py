import numpy as np
import pandas as pd
import os

df = pd.read_parquet("/inputs/supplied_oas.parquet", columns=["cusip", "date", "oas"])
df["cusip"] = df["cusip"].astype(str).str.strip().str.upper()
df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
df["oas"] = df["oas"].astype("float64")
# log only defined for positive, finite OAS
df.loc[~(df["oas"] > 0) | ~np.isfinite(df["oas"]), "oas"] = np.nan
df = df.drop_duplicates(["cusip", "date"], keep="last").reset_index(drop=True)
df["logoas"] = np.log(df["oas"])

# lagged value at exactly six calendar months earlier (month ends)
lag = df[["cusip", "date", "logoas"]].copy()
lag["date"] = (lag["date"] + pd.offsets.MonthEnd(6)).astype("datetime64[ns]")
lag = lag.rename(columns={"logoas": "log_lag"})

out = df.merge(lag, on=["cusip", "date"], how="left")
out["value"] = (out["log_lag"] - out["logoas"]).astype("float64")
out = out[["cusip", "date", "value"]]
out["date"] = out["date"].astype("datetime64[ns]")

os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
