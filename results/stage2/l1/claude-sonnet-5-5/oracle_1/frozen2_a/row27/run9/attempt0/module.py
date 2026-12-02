import numpy as np
import pandas as pd
import os

df = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "ret_vw"])
df["cusip"] = df["cusip"].astype(object).astype(str).str.strip().str.upper()
df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
df["ret_vw"] = df["ret_vw"].astype("float64")
df = df.replace({"ret_vw": {np.inf: np.nan, -np.inf: np.nan}})
df = df.drop_duplicates(["cusip", "date"], keep="last")

# put each date on its month-end period
df["per"] = df["date"].dt.to_period("M")
pmin, pmax = df["per"].min(), df["per"].max()
periods = pd.period_range(pmin, pmax, freq="M")
cus_codes, cus_uni = pd.factorize(df["cusip"])
row = (df["per"].astype("int64") - pmin.ordinal).to_numpy()

wide = np.full((len(periods), len(cus_uni)), np.nan)
wide[row, cus_codes] = df["ret_vw"].to_numpy()
w = pd.DataFrame(wide)
vol = w.rolling(window=24, min_periods=12).std(ddof=1).to_numpy()

df["value"] = vol[row, cus_codes]
out = pd.DataFrame({
    "cusip": df["cusip"].astype(str).to_numpy(),
    "date": df["date"].to_numpy().astype("datetime64[ns]"),
    "value": df["value"].astype("float64").to_numpy(),
})
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
