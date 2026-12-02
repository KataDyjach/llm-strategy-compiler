import numpy as np
import pandas as pd
from scipy.stats import norm

oas = pd.read_parquet("/inputs/supplied_oas.parquet", columns=["cusip", "date", "oas"])
d2d = pd.read_parquet("/inputs/supplied_d2d.parquet", columns=["cusip", "date", "d2d"])

for df in (oas, d2d):
    df["cusip"] = df["cusip"].astype(str).str.strip().str.upper()
    df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")

# at most one row per key
oas = oas.drop_duplicates(["cusip", "date"], keep="last")
d2d = d2d.drop_duplicates(["cusip", "date"], keep="last")

m = oas.merge(d2d, on=["cusip", "date"], how="outer")

o = m["oas"].to_numpy(dtype=float)
d = m["d2d"].to_numpy(dtype=float)
ok = np.isfinite(o) & np.isfinite(d)

val = np.full(len(m), np.nan)
pdef = norm.cdf(-d[ok])
ratio = o[ok] / (0.05 + pdef)
val[ok] = np.sign(ratio) * np.log1p(np.abs(ratio))
val[~np.isfinite(val)] = np.nan

out = pd.DataFrame({
    "cusip": m["cusip"].astype(str),
    "date": m["date"].astype("datetime64[ns]"),
    "value": val.astype("float64"),
})

import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
