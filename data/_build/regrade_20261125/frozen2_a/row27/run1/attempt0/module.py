import numpy as np
import pandas as pd

df = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "ret_vw"])
df["cusip"] = df["cusip"].astype(object).astype(str).str.strip().str.upper()
df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]") + pd.offsets.MonthEnd(0)
df["ret_vw"] = df["ret_vw"].astype("float64")
df.loc[~np.isfinite(df["ret_vw"]), "ret_vw"] = np.nan
df = df.drop_duplicates(["cusip", "date"], keep="last").reset_index(drop=True)

# month index
mi = df["date"].dt.year * 12 + df["date"].dt.month
m0, m1 = int(mi.min()), int(mi.max())
df["mi"] = (mi - m0).astype(int)
T = m1 - m0 + 1

codes, uniq = pd.factorize(df["cusip"])
N = len(uniq)
W = np.full((T, N), np.nan)
W[df["mi"].values, codes] = df["ret_vw"].values

wide = pd.DataFrame(W)
sd = wide.rolling(window=24, min_periods=12).std(ddof=1).values
df["value"] = sd[df["mi"].values, codes]

import os
os.makedirs("/output", exist_ok=True)
out = df[["cusip", "date", "value"]].copy()
out["value"] = out["value"].astype("float64")
out.to_parquet("/output/result.parquet", index=False)
