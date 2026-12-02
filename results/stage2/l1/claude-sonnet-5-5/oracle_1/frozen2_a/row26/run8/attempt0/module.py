import numpy as np
import pandas as pd
from scipy.special import ndtr

o = pd.read_parquet("/inputs/supplied_oas.parquet", columns=["cusip", "date", "oas"])
d = pd.read_parquet("/inputs/supplied_d2d.parquet", columns=["cusip", "date", "d2d", "pd_naive"])

def prep(df):
    df = df.copy()
    df["cusip"] = df["cusip"].astype(str).str.strip().str.upper()
    df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
    return df

o = prep(o)
d = prep(d)
o = o.drop_duplicates(["cusip", "date"], keep="last")
d = d.drop_duplicates(["cusip", "date"], keep="last")

m = o.merge(d, on=["cusip", "date"], how="left")

# default probability: recompute from d2d when available (avoids underflow/rounding), else supplied
pdv = m["pd_naive"].to_numpy(dtype=float).copy()
dd = m["d2d"].to_numpy(dtype=float)
ok = np.isfinite(dd)
pdv[ok] = ndtr(-dd[ok])

oas = m["oas"].to_numpy(dtype=float)
with np.errstate(divide="ignore", invalid="ignore"):
    ratio = np.where(pdv > 0, oas / pdv, np.nan)
    val = np.sign(ratio) * np.log1p(np.abs(ratio))
val = np.where(np.isfinite(val), val, np.nan)

out = pd.DataFrame({
    "cusip": m["cusip"].astype(str),
    "date": m["date"].astype("datetime64[ns]"),
    "value": val.astype("float64"),
})

import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
