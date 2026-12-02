import pandas as pd
import numpy as np
import os

df = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "ret_vw"])
df["cusip"] = df["cusip"].astype(object)
df = df[df["cusip"].notna()].copy()
df["cusip"] = df["cusip"].astype(str)
df["key"] = df["cusip"].str.strip().str.upper()
df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
df["m"] = df["date"].dt.year * 12 + (df["date"].dt.month - 1)
df["ret"] = df["ret_vw"].astype("float64")
df.loc[~np.isfinite(df["ret"]), "ret"] = np.nan

# one row per bond-month
df = df.drop_duplicates(["key", "m"], keep="last").reset_index(drop=True)

# base: all bond-months present
base = df[["cusip", "key", "date", "m"]].copy()
gross = np.ones(len(base))
ok = np.ones(len(base), dtype=bool)
lookup = df[["key", "m", "ret"]]
for k in range(1, 6):
    q = pd.DataFrame({"key": base["key"].values, "m": base["m"].values - k})
    r = q.merge(lookup, on=["key", "m"], how="left")["ret"].values
    ok &= ~np.isnan(r)
    gross = gross * (1.0 + np.nan_to_num(r, nan=0.0))
val = np.where(ok, gross - 1.0, np.nan)

out = pd.DataFrame({
    "cusip": base["cusip"].astype(str).values,
    "date": base["date"].values.astype("datetime64[ns]"),
    "value": val.astype("float64"),
})
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
