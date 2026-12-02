import numpy as np
import pandas as pd

df = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "ret_vw"])
df["cusip"] = df["cusip"].astype(object).astype(str).str.strip().str.upper()
df["date"] = pd.to_datetime(df["date"]).dt.to_period("M")
df["ret"] = df["ret_vw"].astype("float64")
df.loc[~np.isfinite(df["ret"]), "ret"] = np.nan
df = df.drop(columns="ret_vw")

# one value per bond-month: prefer non-missing return
df = df.sort_values(["cusip", "date", "ret"], na_position="first")
df = df.drop_duplicates(["cusip", "date"], keep="last")

codes, uniq = pd.factorize(df["cusip"])
m0 = df["date"].min().ordinal
m1 = df["date"].max().ordinal
tidx = (df["date"].map(lambda p: p.ordinal).values - m0).astype(int)
T = m1 - m0 + 1
N = len(uniq)

wide = np.full((T, N), np.nan)
wide[tidx, codes] = df["ret"].values
w = pd.DataFrame(wide)
sd = w.rolling(window=24, min_periods=12).std(ddof=1).values

vals = sd[tidx, codes]
out = pd.DataFrame({
    "cusip": df["cusip"].values,
    "date": df["date"].dt.to_timestamp(how="end").dt.normalize().values.astype("datetime64[ns]"),
    "value": vals.astype("float64"),
})
import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
