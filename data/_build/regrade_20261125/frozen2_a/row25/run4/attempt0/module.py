import pandas as pd
import numpy as np
import os

df = pd.read_parquet("/inputs/supplied_oas.parquet", columns=["cusip", "date", "oas"])
df["cusip"] = df["cusip"].astype(str).str.strip().str.upper()
df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
df["oas"] = df["oas"].astype("float64")

# one observation per bond-month (keep last)
df = df.drop_duplicates(["cusip", "date"], keep="last").reset_index(drop=True)

# log OAS only defined for positive, finite OAS
ok = np.isfinite(df["oas"]) & (df["oas"] > 0)
df["logoas"] = np.where(ok, np.log(df["oas"].where(ok, 1.0)), np.nan)

# month index for exact calendar-month matching
df["m"] = df["date"].dt.year * 12 + df["date"].dt.month

lag = df[["cusip", "m", "logoas"]].copy()
lag["m"] = lag["m"] + 6  # value at m-6 aligned to month m
lag = lag.rename(columns={"logoas": "logoas_lag"})

out = df.merge(lag, on=["cusip", "m"], how="left")
# log(OAS six months earlier) - log(current OAS)
out["value"] = (out["logoas_lag"] - out["logoas"]).astype("float64")
out.loc[~np.isfinite(out["value"]), "value"] = np.nan

res = out[["cusip", "date", "value"]].copy()
res["cusip"] = res["cusip"].astype(str)
res["date"] = res["date"].astype("datetime64[ns]")

os.makedirs("/output", exist_ok=True)
res.to_parquet("/output/result.parquet", index=False)
