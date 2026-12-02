import numpy as np
import pandas as pd

df = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "ret_vw"])
df["cusip"] = df["cusip"].astype(object).astype(str).str.strip().str.upper()
df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
df["ret_vw"] = df["ret_vw"].astype("float64")
df.loc[~np.isfinite(df["ret_vw"]), "ret_vw"] = np.nan

# month index (calendar months)
df["m"] = df["date"].dt.year * 12 + df["date"].dt.month - 1
# one value per bond-month: keep last
df = df.drop_duplicates(["cusip", "m"], keep="last").reset_index(drop=True)

codes, uniq = pd.factorize(df["cusip"])
df["c"] = codes
mmin, mmax = int(df["m"].min()), int(df["m"].max())
nm = mmax - mmin + 1
nc = len(uniq)

W = np.full((nm, nc), np.nan)
W[df["m"].values - mmin, df["c"].values] = df["ret_vw"].values

wide = pd.DataFrame(W)
sd = wide.rolling(24, min_periods=12).std(ddof=1).values

vals = sd[df["m"].values - mmin, df["c"].values]
vals = np.where(df["ret_vw"].notna().values, vals, np.nan)

out = pd.DataFrame({
    "cusip": df["cusip"].astype(str).values,
    "date": df["date"].values.astype("datetime64[ns]"),
    "value": vals.astype("float64"),
})

import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
