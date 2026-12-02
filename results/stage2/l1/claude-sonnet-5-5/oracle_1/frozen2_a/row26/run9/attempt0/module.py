import numpy as np
import pandas as pd
from scipy.stats import norm

oas = pd.read_parquet("/inputs/supplied_oas.parquet", columns=["cusip", "date", "oas"])
d2d = pd.read_parquet("/inputs/supplied_d2d.parquet", columns=["cusip", "date", "d2d", "pd_naive"])

for df in (oas, d2d):
    df["cusip"] = df["cusip"].astype(str).str.strip().str.upper()
    df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")

oas = oas.drop_duplicates(["cusip", "date"], keep="last")
d2d = d2d.drop_duplicates(["cusip", "date"], keep="last")

m = oas.merge(d2d, on=["cusip", "date"], how="outer")

pdv = m["pd_naive"].astype(float)
# fall back to recomputing from d2d if pd_naive is missing
alt = pd.Series(norm.cdf(-m["d2d"].astype(float).values), index=m.index)
pdv = pdv.where(pdv.notna(), alt)
pdv = pdv.where(pdv > 0)

ratio = m["oas"].astype(float) / pdv
val = np.sign(ratio) * np.log1p(np.abs(ratio))
val = val.replace([np.inf, -np.inf], np.nan)

out = pd.DataFrame({
    "cusip": m["cusip"].astype(str),
    "date": m["date"].astype("datetime64[ns]"),
    "value": val.astype("float64"),
})

import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
