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
oas = oas.drop_duplicates(["cusip", "date"], keep="last")
d2d = d2d.drop_duplicates(["cusip", "date"], keep="last")

# outer join so every bond-month appears; undefined -> NaN
df = oas.merge(d2d, on=["cusip", "date"], how="outer")

o = df["oas"].astype(float).to_numpy()
d = df["d2d"].astype(float).to_numpy()
p = df["pd_naive"].astype(float).to_numpy()
# default probability: supplied pd_naive, fall back to normal cdf of -d2d
with np.errstate(all="ignore"):
    p_calc = norm.cdf(-d)
p = np.where(np.isfinite(p), p, p_calc)

valid = np.isfinite(o) & np.isfinite(d) & np.isfinite(p)
with np.errstate(all="ignore"):
    ratio = o / (0.05 + p)
    val = np.sign(ratio) * np.log1p(np.abs(ratio))
val = np.where(valid & np.isfinite(val), val, np.nan)

out = pd.DataFrame({
    "cusip": df["cusip"].astype(str),
    "date": df["date"].astype("datetime64[ns]"),
    "value": val.astype("float64"),
})

import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
