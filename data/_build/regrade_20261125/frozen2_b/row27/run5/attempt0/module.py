import numpy as np
import pandas as pd

df = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "ret_vw"])
df["cusip"] = df["cusip"].astype(object).astype(str).str.strip().str.upper()
df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
df["ret_vw"] = df["ret_vw"].astype("float64")
df.loc[~np.isfinite(df["ret_vw"]), "ret_vw"] = np.nan

# calendar-month index
df["m"] = df["date"].dt.year * 12 + df["date"].dt.month
df = df.drop_duplicates(["cusip", "m"], keep="last").reset_index(drop=True)

codes, uniques = pd.factorize(df["cusip"])
mmin, mmax = int(df["m"].min()), int(df["m"].max())
T = mmax - mmin + 1
N = len(uniques)
mat = np.full((T, N), np.nan)
mi = (df["m"].values - mmin).astype(int)
mat[mi, codes] = df["ret_vw"].values

W = pd.DataFrame(mat)
sd = W.rolling(window=24, min_periods=12).std(ddof=1).values

vals = sd[mi, codes]
obs = ~np.isnan(df["ret_vw"].values)
vals = np.where(obs, vals, np.nan)

out = pd.DataFrame({
    "cusip": df["cusip"].astype(str).values,
    "date": df["date"].values.astype("datetime64[ns]"),
    "value": vals.astype("float64"),
})

import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
