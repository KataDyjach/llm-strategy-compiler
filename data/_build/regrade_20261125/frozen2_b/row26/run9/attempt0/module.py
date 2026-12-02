import numpy as np
import pandas as pd
from scipy.stats import norm

def prep(df):
    df = df.copy()
    df["cusip"] = df["cusip"].astype(str).str.strip().str.upper()
    df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
    return df.drop_duplicates(["cusip", "date"], keep="last")

oas = prep(pd.read_parquet("/inputs/supplied_oas.parquet", columns=["cusip", "date", "oas"]))
d2d = prep(pd.read_parquet("/inputs/supplied_d2d.parquet", columns=["cusip", "date", "d2d"]))

df = oas.merge(d2d, on=["cusip", "date"], how="outer")
o = df["oas"].to_numpy(float)
d = df["d2d"].to_numpy(float)
ok = np.isfinite(o) & np.isfinite(d)
val = np.full(len(df), np.nan)
pdv = norm.cdf(-d[ok])
ratio = o[ok] / (0.05 + pdv)
val[ok] = np.sign(ratio) * np.log1p(np.abs(ratio))
val[~np.isfinite(val)] = np.nan

out = pd.DataFrame({"cusip": df["cusip"].astype(str),
                    "date": df["date"].astype("datetime64[ns]"),
                    "value": val.astype("float64")})
import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
