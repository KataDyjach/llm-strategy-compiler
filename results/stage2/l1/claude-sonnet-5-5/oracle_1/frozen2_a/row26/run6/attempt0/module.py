import numpy as np
import pandas as pd
from scipy.stats import norm
import os

o = pd.read_parquet("/inputs/supplied_oas.parquet", columns=["cusip", "date", "oas"])
d = pd.read_parquet("/inputs/supplied_d2d.parquet", columns=["cusip", "date", "d2d", "pd_naive"])

for df in (o, d):
    df["cusip"] = df["cusip"].astype(str).str.strip().str.upper()
    df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")

o = o.drop_duplicates(["cusip", "date"], keep="last")
d = d.drop_duplicates(["cusip", "date"], keep="last")

m = o.merge(d, on=["cusip", "date"], how="left")

# default probability: use supplied pd_naive, fall back to normal cdf of -d2d
pdv = m["pd_naive"].astype(float)
alt = pd.Series(norm.cdf(-m["d2d"].astype(float).values), index=m.index)
pdv = pdv.where(pdv.notna(), alt)
# if supplied pd is non-positive (underflow) but d2d available, recompute
bad = (pdv <= 0) & m["d2d"].notna()
pdv = pdv.where(~bad, alt)
pdv = pdv.where(pdv > 0)

ratio = m["oas"].astype(float) / pdv
val = np.sign(ratio) * np.log1p(np.abs(ratio))
val = val.replace([np.inf, -np.inf], np.nan)

out = pd.DataFrame({
    "cusip": m["cusip"].astype(str),
    "date": m["date"].astype("datetime64[ns]"),
    "value": val.astype("float64"),
})
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
