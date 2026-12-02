import numpy as np
import pandas as pd

df = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "ret_vw"])
df["cusip"] = df["cusip"].astype(object).astype(str).str.strip().str.upper()
df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
df["ret_vw"] = df["ret_vw"].astype("float64")
df["m"] = df["date"].dt.year * 12 + (df["date"].dt.month - 1)
df = df.drop_duplicates(["cusip", "m"], keep="last").reset_index(drop=True)

codes, uniq = pd.factorize(df["cusip"])
df["c"] = codes
mmin, mmax = int(df["m"].min()), int(df["m"].max())
nm = mmax - mmin + 1
nc = len(uniq)

mat = np.full((nm, nc), np.nan)
r = df["ret_vw"].to_numpy()
mat[df["m"].to_numpy() - mmin, codes] = r

w = pd.DataFrame(mat)
sd = w.rolling(window=24, min_periods=12).std(ddof=1).to_numpy()

vals = sd[df["m"].to_numpy() - mmin, codes]
out = pd.DataFrame({
    "cusip": df["cusip"].astype(str),
    "date": df["date"].astype("datetime64[ns]"),
    "value": vals.astype("float64"),
})

import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
