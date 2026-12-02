import numpy as np
import pandas as pd
from scipy.stats import norm

oas = pd.read_parquet("/inputs/supplied_oas.parquet", columns=["cusip", "date", "oas"])
d2d = pd.read_parquet("/inputs/supplied_d2d.parquet", columns=["cusip", "date", "d2d", "pd_naive"])

def prep(df):
    df = df.copy()
    df["cusip"] = df["cusip"].astype(str).str.strip().str.upper()
    df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
    return df.drop_duplicates(["cusip", "date"], keep="last")

oas = prep(oas)
d2d = prep(d2d)

df = oas.merge(d2d, on=["cusip", "date"], how="inner")

pdn = df["pd_naive"].astype(float)
# fall back to the normal CDF of -d2d if the supplied pd is missing
alt = pd.Series(norm.cdf(-df["d2d"].astype(float).values), index=df.index)
pdn = pdn.where(pdn.notna(), alt)
pdn = pdn.where(pdn > 0)

ratio = df["oas"].astype(float) / pdn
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
