import numpy as np
import pandas as pd
import os

df = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "ret_vw"])
df["cusip"] = df["cusip"].astype(object)
df = df[df["cusip"].notna()].copy()
df["cusip"] = df["cusip"].astype(str)
df["key"] = df["cusip"].str.strip().str.upper()
df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
df["ret_vw"] = df["ret_vw"].astype("float64")
df["m"] = df["date"].dt.year * 12 + (df["date"].dt.month - 1)

# one row per bond-month
df = df.drop_duplicates(["key", "m"], keep="last").reset_index(drop=True)

mmin, mmax = int(df["m"].min()), int(df["m"].max())
nm = mmax - mmin + 1
codes, uniq = pd.factorize(df["key"])
nb = len(uniq)

wide = np.full((nm, nb), np.nan, dtype="float64")
wide[df["m"].values - mmin, codes] = df["ret_vw"].values
wide[~np.isfinite(wide)] = np.nan

roll = pd.DataFrame(wide).rolling(window=60, min_periods=12).skew()
sk = roll.values
sk[~np.isfinite(sk)] = np.nan

df["value"] = sk[df["m"].values - mmin, codes]
out = df[["cusip", "date", "value"]].copy()
out["value"] = out["value"].astype("float64")
out["cusip"] = out["cusip"].astype(str)

os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
