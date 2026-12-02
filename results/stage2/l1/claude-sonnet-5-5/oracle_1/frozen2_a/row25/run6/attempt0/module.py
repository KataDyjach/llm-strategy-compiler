import numpy as np
import pandas as pd

df = pd.read_parquet("/inputs/supplied_oas.parquet", columns=["cusip", "date", "oas"])
df["cusip"] = df["cusip"].astype(str).str.strip().str.upper()
df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
# one observation per bond-month
df = df.drop_duplicates(["cusip", "date"], keep="last")
# log is defined only for positive, finite OAS
oas = df["oas"].where(np.isfinite(df["oas"]) & (df["oas"] > 0))
df["logoas"] = np.log(oas)

# the lagged OAS is the one observed exactly six calendar months earlier
lag = df[["cusip", "date", "logoas"]].copy()
lag["date"] = (lag["date"] + pd.offsets.MonthEnd(6)).astype("datetime64[ns]")
lag = lag.rename(columns={"logoas": "loglag"})

m = df[["cusip", "date", "logoas"]].merge(lag, on=["cusip", "date"], how="left")
m["value"] = (m["loglag"] - m["logoas"]).astype("float64")

out = m[["cusip", "date", "value"]].copy()
out["cusip"] = out["cusip"].astype(str)
import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
