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

o = df["oas"].to_numpy(float)
d = df["d2d"].to_numpy(float)
p = df["pd_naive"].to_numpy(float)
# use supplied pd_naive; fall back to the normal cdf of -d2d if it is not finite
with np.errstate(invalid="ignore"):
    p_calc = ndtr(-d)
p = np.where(np.isfinite(p), p, p_calc)

ok = np.isfinite(o) & np.isfinite(d) & np.isfinite(p)
with np.errstate(all="ignore"):
    r = o / (0.05 + p)
    val = np.sign(r) * np.log1p(np.abs(r))
val = np.where(ok & np.isfinite(val), val, np.nan)

out = pd.DataFrame({
    "cusip": df["cusip"].astype(str),
    "date": df["date"],
    "value": val.astype("float64"),
})

import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
