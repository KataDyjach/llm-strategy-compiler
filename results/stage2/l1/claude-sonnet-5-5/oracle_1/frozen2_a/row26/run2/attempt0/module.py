import numpy as np
import pandas as pd
from scipy.stats import norm

oas = pd.read_parquet("/inputs/supplied_oas.parquet", columns=["cusip", "date", "oas"])
d2d = pd.read_parquet("/inputs/supplied_d2d.parquet", columns=["cusip", "date", "d2d", "pd_naive"])

def prep(df):
    df = df.copy()
    df["cusip"] = df["cusip"].astype(str).str.strip().str.upper()
    df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
    return df

oas = prep(oas)
d2d = prep(d2d)

# at most one row per bond-month
oas = oas.drop_duplicates(["cusip", "date"], keep="last")
d2d = d2d.drop_duplicates(["cusip", "date"], keep="last")

df = oas.merge(d2d, on=["cusip", "date"], how="left")

# default probability: supplied pd_naive, fall back to cdf(-d2d) if missing
pdv = df["pd_naive"].astype(float)
alt = pd.Series(norm.cdf(-df["d2d"].astype(float).values), index=df.index)
pdv = pdv.where(pdv.notna(), alt)
pdv = pdv.where(pdv > 0)  # zero/negative probability -> undefined

ratio = df["oas"].astype(float) / pdv
val = np.sign(ratio) * np.log1p(np.abs(ratio))
val = val.replace([np.inf, -np.inf], np.nan)

out = pd.DataFrame({
    "cusip": df["cusip"].astype(str),
    "date": df["date"].astype("datetime64[ns]"),
    "value": val.astype("float64"),
})

import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
