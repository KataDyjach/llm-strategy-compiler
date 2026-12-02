import os
import numpy as np
import pandas as pd

def prep(df):
    df = df.copy()
    df["cusip"] = df["cusip"].astype(str).str.strip().str.upper()
    df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
    df = df.drop_duplicates(["cusip", "date"], keep="last")
    return df

oas = prep(pd.read_parquet("/inputs/supplied_oas.parquet", columns=["cusip", "date", "oas"]))
d2d = prep(pd.read_parquet("/inputs/supplied_d2d.parquet", columns=["cusip", "date", "pd_naive"]))

m = oas.merge(d2d, on=["cusip", "date"], how="outer")
pdv = m["pd_naive"].to_numpy(dtype=float)
o = m["oas"].to_numpy(dtype=float)

with np.errstate(divide="ignore", invalid="ignore"):
    ratio = np.where(pdv > 0, o / pdv, np.nan)
    val = np.sign(ratio) * np.log1p(np.abs(ratio))
val = np.where(np.isfinite(val), val, np.nan)

out = pd.DataFrame({
    "cusip": m["cusip"].astype(str),
    "date": m["date"].astype("datetime64[ns]"),
    "value": val.astype("float64"),
})
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
