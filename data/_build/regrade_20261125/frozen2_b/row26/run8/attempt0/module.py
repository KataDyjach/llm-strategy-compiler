import numpy as np
import pandas as pd
from scipy.stats import norm
import os

def prep(df):
    df = df.copy()
    df["cusip"] = df["cusip"].astype(str).str.strip().str.upper()
    df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
    # normalize to calendar month end
    df["date"] = (df["date"].dt.to_period("M").dt.to_timestamp("M")).astype("datetime64[ns]")
    return df.drop_duplicates(["cusip", "date"], keep="last")

oas = prep(pd.read_parquet("/inputs/supplied_oas.parquet", columns=["cusip", "date", "oas"]))
d2d = prep(pd.read_parquet("/inputs/supplied_d2d.parquet", columns=["cusip", "date", "d2d"]))

m = oas.merge(d2d, on=["cusip", "date"], how="outer")
o = m["oas"].to_numpy(float)
d = m["d2d"].to_numpy(float)
ok = np.isfinite(o) & np.isfinite(d)
pdv = np.full(len(m), np.nan)
pdv[ok] = norm.cdf(-d[ok])
ratio = o / (0.05 + pdv)
val = np.sign(ratio) * np.log1p(np.abs(ratio))
val[~ok] = np.nan
val[~np.isfinite(val)] = np.nan

out = pd.DataFrame({"cusip": m["cusip"].astype(str),
                    "date": m["date"].astype("datetime64[ns]"),
                    "value": val.astype("float64")})
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
