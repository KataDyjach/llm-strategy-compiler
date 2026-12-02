import numpy as np
import pandas as pd
from scipy.stats import norm
import os

oas = pd.read_parquet("/inputs/supplied_oas.parquet", columns=["cusip", "date", "oas"])
d2d = pd.read_parquet("/inputs/supplied_d2d.parquet", columns=["cusip", "date", "d2d", "pd_naive"])

def prep(df):
    df = df.copy()
    df["cusip"] = df["cusip"].astype(str).str.strip().str.upper()
    df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
    return df

oas = prep(oas).drop_duplicates(["cusip", "date"], keep="last")
d2d = prep(d2d).drop_duplicates(["cusip", "date"], keep="last")

df = oas.merge(d2d, on=["cusip", "date"], how="outer")

o = df["oas"].to_numpy(dtype=float)
d = df["d2d"].to_numpy(dtype=float)
p = df["pd_naive"].to_numpy(dtype=float)

ok = np.isfinite(o) & np.isfinite(d)
pd_calc = np.full(len(df), np.nan)
pd_calc[np.isfinite(d)] = norm.cdf(-d[np.isfinite(d)])
pdv = np.where(np.isfinite(p), p, pd_calc)

val = np.full(len(df), np.nan)
m = ok & np.isfinite(pdv)
ratio = o[m] / (0.05 + pdv[m])
val[m] = np.sign(ratio) * np.log1p(np.abs(ratio))
val[~np.isfinite(val)] = np.nan

out = pd.DataFrame({"cusip": df["cusip"].astype(str),
                    "date": df["date"].astype("datetime64[ns]"),
                    "value": val.astype("float64")})
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
