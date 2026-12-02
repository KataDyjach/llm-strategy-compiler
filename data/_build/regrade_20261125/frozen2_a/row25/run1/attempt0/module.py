import numpy as np
import pandas as pd

df = pd.read_parquet("/inputs/supplied_oas.parquet", columns=["cusip", "date", "oas"])
df["cusip"] = df["cusip"].astype(str).str.strip().str.upper()
df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
df["oas"] = df["oas"].astype("float64")

# one row per bond-month (keep last if duplicated)
df = df.drop_duplicates(["cusip", "date"], keep="last")

# log is defined only for positive, finite OAS
oas = df["oas"].where(np.isfinite(df["oas"]) & (df["oas"] > 0))
df["logoas"] = np.log(oas)

# calendar month index
df["m"] = df["date"].dt.year * 12 + df["date"].dt.month

lag = df[["cusip", "m", "logoas"]].copy()
lag["m"] = lag["m"] + 6
lag = lag.rename(columns={"logoas": "log_lag"})

out = df.merge(lag, on=["cusip", "m"], how="left")
# log(OAS six months ago) - log(OAS current)
out["value"] = (out["log_lag"] - out["logoas"]).astype("float64")
out.loc[~np.isfinite(out["value"]), "value"] = np.nan

res = out[["cusip", "date", "value"]].copy()
res["cusip"] = res["cusip"].astype(str)
res = res.drop_duplicates(["cusip", "date"])

import os
os.makedirs("/output", exist_ok=True)
res.to_parquet("/output/result.parquet", index=False)
