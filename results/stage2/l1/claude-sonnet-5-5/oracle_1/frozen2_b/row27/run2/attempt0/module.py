import numpy as np
import pandas as pd
import os

df = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "ret_vw"])
df["cusip"] = df["cusip"].astype(object).astype(str).str.strip().str.upper()
df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
df["ret_vw"] = df["ret_vw"].astype("float64")
df.loc[~np.isfinite(df["ret_vw"]), "ret_vw"] = np.nan
df["m"] = df["date"].dt.year * 12 + df["date"].dt.month - 1
df = df.drop_duplicates(["cusip", "date"], keep="last")

codes, uniq = pd.factorize(df["cusip"])
m0 = int(df["m"].min())
m1 = int(df["m"].max())
nm = m1 - m0 + 1
mi = (df["m"].values - m0).astype(int)

mat = np.full((nm, len(uniq)), np.nan)
mat[mi, codes] = df["ret_vw"].values

wide = pd.DataFrame(mat)
sd = wide.rolling(24, min_periods=12).std(ddof=1).values
# require observed return in month t
sd[np.isnan(mat)] = np.nan

val = sd[mi, codes]
out = pd.DataFrame({
    "cusip": df["cusip"].values.astype(str),
    "date": df["date"].values,
    "value": val.astype("float64"),
})
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
