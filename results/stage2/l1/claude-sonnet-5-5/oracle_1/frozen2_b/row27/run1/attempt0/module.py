import numpy as np
import pandas as pd

df = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "ret_vw"])
df["cusip"] = df["cusip"].astype(object).astype(str).str.strip().str.upper()
df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
df["ret_vw"] = df["ret_vw"].astype("float64")
df.loc[~np.isfinite(df["ret_vw"]), "ret_vw"] = np.nan
df["m"] = df["date"].dt.year * 12 + df["date"].dt.month - 1
df = df.drop_duplicates(["cusip", "m"], keep="last").reset_index(drop=True)

codes, uniq = pd.factorize(df["cusip"])
m0, m1 = int(df["m"].min()), int(df["m"].max())
nm = m1 - m0 + 1
mi = (df["m"].values - m0).astype(np.int64)

mat = np.full((nm, len(uniq)), np.nan)
mat[mi, codes] = df["ret_vw"].values

roll = pd.DataFrame(mat).rolling(window=24, min_periods=12).std(ddof=1).values
vals = roll[mi, codes]
vals = np.where(np.isnan(df["ret_vw"].values), np.nan, vals)

out = pd.DataFrame({
    "cusip": df["cusip"].astype(str),
    "date": df["date"].astype("datetime64[ns]"),
    "value": vals.astype("float64"),
})
import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
