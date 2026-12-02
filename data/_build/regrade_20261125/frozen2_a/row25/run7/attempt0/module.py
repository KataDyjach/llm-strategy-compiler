import os
import numpy as np
import pandas as pd

df = pd.read_parquet("/inputs/supplied_oas.parquet", columns=["cusip", "date", "oas"])
df["cusip"] = df["cusip"].astype(object).astype(str).str.strip().str.upper()
df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
df = df.dropna(subset=["cusip", "date"])
df = df.drop_duplicates(["cusip", "date"], keep="last")

# log OAS only defined for positive, finite values
oas = df["oas"].astype(float)
df["logoas"] = np.where(oas > 0, np.log(oas.where(oas > 0)), np.nan)
df.loc[~np.isfinite(df["logoas"]), "logoas"] = np.nan

# lagged value: OAS observed exactly 6 calendar months earlier
lag = df[["cusip", "date", "logoas"]].copy()
lag["date"] = (lag["date"] + pd.offsets.MonthEnd(0) + pd.offsets.MonthEnd(6)).astype("datetime64[ns]")
lag = lag.rename(columns={"logoas": "log_lag"})

out = df[["cusip", "date", "logoas"]].merge(lag, on=["cusip", "date"], how="left")
# log(OAS_{t-6}) - log(OAS_t)
out["value"] = (out["log_lag"] - out["logoas"]).astype("float64")
out = out[["cusip", "date", "value"]]
out["cusip"] = out["cusip"].astype(str)

os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
