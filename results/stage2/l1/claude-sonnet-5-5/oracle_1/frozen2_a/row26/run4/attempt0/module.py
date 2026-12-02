import numpy as np
import pandas as pd
from scipy.special import ndtr

oas = pd.read_parquet("/inputs/supplied_oas.parquet", columns=["cusip", "date", "oas"])
d2d = pd.read_parquet("/inputs/supplied_d2d.parquet", columns=["cusip", "date", "d2d", "pd_naive"])

def prep(df):
    df = df.copy()
    df["cusip"] = df["cusip"].astype(str).str.strip().str.upper()
    df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
    return df.drop_duplicates(["cusip", "date"], keep="last")

oas = prep(oas)
d2d = prep(d2d)

df = oas.merge(d2d, on=["cusip", "date"], how="left")

p = df["pd_naive"].to_numpy(dtype=float).copy()
dd = df["d2d"].to_numpy(dtype=float)
miss = np.isnan(p) & ~np.isnan(dd)
p[miss] = ndtr(-dd[miss])
p[~(p > 0)] = np.nan  # ratio undefined for zero/negative/missing PD

o = df["oas"].to_numpy(dtype=float)
with np.errstate(divide="ignore", invalid="ignore"):
    r = o / p
    val = np.sign(r) * np.log1p(np.abs(r))
val[~np.isfinite(val)] = np.nan

out = pd.DataFrame({
    "cusip": df["cusip"].astype(str),
    "date": df["date"].astype("datetime64[ns]"),
    "value": val.astype("float64"),
})

import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
