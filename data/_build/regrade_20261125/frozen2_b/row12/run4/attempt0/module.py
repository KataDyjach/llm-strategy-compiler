import numpy as np
import pandas as pd

df = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "ret_vw"])
df["cusip"] = df["cusip"].astype(object)
df = df[df["cusip"].notna()].copy()
df["cusip"] = df["cusip"].astype(str)
df["key"] = df["cusip"].str.strip().str.upper()
df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
df["ret"] = df["ret_vw"].astype("float64")
df.loc[~np.isfinite(df["ret"]), "ret"] = np.nan
df["m"] = df["date"].dt.year * 12 + df["date"].dt.month

df = df.drop_duplicates(["key", "m"], keep="last").reset_index(drop=True)

base = df[["key", "m", "ret"]]
acc = np.zeros(len(df))
ok = df["ret"].notna().to_numpy()  # require return at t
for k in range(1, 6):
    sh = base.copy()
    sh["m"] = sh["m"] + k  # return of month m-k appears at month m
    sh = sh.rename(columns={"ret": "r"})
    r = df[["key", "m"]].merge(sh, on=["key", "m"], how="left")["r"].to_numpy()
    ok &= ~np.isnan(r)
    acc = acc + np.nan_to_num(r)

value = np.where(ok, acc, np.nan)
out = pd.DataFrame({
    "cusip": df["cusip"].astype(str),
    "date": df["date"].astype("datetime64[ns]"),
    "value": value.astype("float64"),
})

import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
