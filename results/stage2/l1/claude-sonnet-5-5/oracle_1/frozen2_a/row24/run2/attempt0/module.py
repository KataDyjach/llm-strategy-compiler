import numpy as np
import pandas as pd
import os

df = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "ret_vw"])
df["cusip_raw"] = df["cusip"].astype(object).astype(str)
df["key"] = df["cusip_raw"].str.strip().str.upper()
df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
df["ret"] = df["ret_vw"].astype("float64")
df.loc[~np.isfinite(df["ret"]), "ret"] = np.nan
df = df.drop(columns=["cusip", "ret_vw"])

# one row per bond-month
df = df.drop_duplicates(["key", "date"], keep="last").reset_index(drop=True)

# calendar month index
per = df["date"].dt.to_period("M")
df["m"] = (per.dt.year * 12 + per.dt.month).astype("int64")
mmin, mmax = int(df["m"].min()), int(df["m"].max())
nm = mmax - mmin + 1

codes, uniques = pd.factorize(df["key"])
mi = (df["m"].values - mmin)

mat = np.full((nm, len(uniques)), np.nan, dtype="float64")
mat[mi, codes] = df["ret"].values

piv = pd.DataFrame(mat)
sk = piv.rolling(window=60, min_periods=12).skew()
skv = sk.values
vals = skv[mi, codes]

out = pd.DataFrame({
    "cusip": df["cusip_raw"].astype(str).values,
    "date": df["date"].values.astype("datetime64[ns]"),
    "value": vals.astype("float64"),
})
out.loc[~np.isfinite(out["value"]), "value"] = np.nan
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
