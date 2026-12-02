import numpy as np
import pandas as pd

df = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "ret_vw"])
df["cusip"] = df["cusip"].astype(object).astype(str).str.strip().str.upper()
df["date"] = pd.to_datetime(df["date"]).values.astype("datetime64[ns]")
df["date"] = pd.to_datetime(df["date"]) + pd.offsets.MonthEnd(0)
df["ret_vw"] = df["ret_vw"].astype("float64")
df.loc[~np.isfinite(df["ret_vw"]), "ret_vw"] = np.nan
df = df.drop_duplicates(["cusip", "date"], keep="last").reset_index(drop=True)

df["m"] = df["date"].dt.year * 12 + df["date"].dt.month
mmin, mmax = int(df["m"].min()), int(df["m"].max())
codes, uniq = pd.factorize(df["cusip"])
nb = len(uniq)
nm = mmax - mmin + 1
mat = np.full((nm, nb), np.nan)
mi = (df["m"].values - mmin)
mat[mi, codes] = df["ret_vw"].values

roll = pd.DataFrame(mat).rolling(window=24, min_periods=12).std(ddof=1).values
vals = roll[mi, codes]

out = pd.DataFrame({
    "cusip": df["cusip"].astype(str).values,
    "date": df["date"].values.astype("datetime64[ns]"),
    "value": vals.astype("float64"),
})
import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
