import numpy as np
import pandas as pd
from scipy.special import ndtr

def prep(df):
    df = df.copy()
    df["cusip"] = df["cusip"].astype(str).str.strip().str.upper()
    df["date"] = pd.to_datetime(df["date"]).dt.as_unit("ns")
    return df

oas = prep(pd.read_parquet("/inputs/supplied_oas.parquet", columns=["cusip", "date", "oas"]))
d2d = prep(pd.read_parquet("/inputs/supplied_d2d.parquet", columns=["cusip", "date", "d2d"]))

oas = oas.drop_duplicates(["cusip", "date"], keep="last")
d2d = d2d.drop_duplicates(["cusip", "date"], keep="last")

m = oas.merge(d2d, on=["cusip", "date"], how="outer")
o = m["oas"].to_numpy(dtype=float)
d = m["d2d"].to_numpy(dtype=float)
ok = np.isfinite(o) & np.isfinite(d)

val = np.full(len(m), np.nan)
dd = np.where(ok, d, 0.0)
pdv = ndtr(-dd)
ratio = np.where(ok, o, 0.0) / (0.05 + pdv)
res = np.sign(ratio) * np.log1p(np.abs(ratio))
val[ok] = res[ok]
val[~np.isfinite(val)] = np.nan

out = pd.DataFrame({"cusip": m["cusip"].astype(str),
                    "date": pd.to_datetime(m["date"]),
                    "value": val.astype("float64")})
import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
