import numpy as np
import pandas as pd
import os
from scipy.stats import norm

os.makedirs("/output", exist_ok=True)

oas = pd.read_parquet("/inputs/supplied_oas.parquet", columns=["cusip", "date", "oas"])
d2d = pd.read_parquet("/inputs/supplied_d2d.parquet", columns=["cusip", "date", "d2d", "pd_naive"])

def prep(df):
    df = df.copy()
    df["cusip"] = df["cusip"].astype(str).str.strip().str.upper()
    df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
    df = df.drop_duplicates(["cusip", "date"], keep="last")
    return df

oas = prep(oas)
d2d = prep(d2d)

df = oas.merge(d2d, on=["cusip", "date"], how="left")

# default probability: supplied pd_naive, fall back to Phi(-d2d) if missing
pdv = df["pd_naive"].astype(float)
alt = pd.Series(norm.cdf(-df["d2d"].astype(float).values), index=df.index)
pdv = pdv.where(pdv.notna(), alt)
# undefined if pd is not strictly positive
pdv = pdv.where(pdv > 0)

ratio = df["oas"].astype(float) / pdv
val = np.sign(ratio) * np.log1p(np.abs(ratio))
val = val.replace([np.inf, -np.inf], np.nan)

out = pd.DataFrame({
    "cusip": df["cusip"].astype(str),
    "date": df["date"].astype("datetime64[ns]"),
    "value": val.astype("float64"),
})
out.to_parquet("/output/result.parquet", index=False)
