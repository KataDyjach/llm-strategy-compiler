import numpy as np
import pandas as pd

df = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "ret_vw"])
df["cusip"] = df["cusip"].astype(object).astype(str).str.strip().str.upper()
df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
df["ret_vw"] = df["ret_vw"].astype("float64")
df = df.dropna(subset=["cusip", "date"])
df = df.drop_duplicates(["cusip", "date"], keep="last").reset_index(drop=True)

df["m"] = df["date"].dt.year * 12 + df["date"].dt.month
s = df.set_index(["cusip", "m"])["ret_vw"]

total = np.zeros(len(df))
ok = df["ret_vw"].notna().values  # require observed return at t
for k in range(1, 6):
    idx = pd.MultiIndex.from_arrays([df["cusip"].values, (df["m"] - k).values])
    v = s.reindex(idx).values
    ok &= ~np.isnan(v)
    total = total + np.nan_to_num(v)

val = np.where(ok, total, np.nan)
out = pd.DataFrame({"cusip": df["cusip"].astype(str),
                    "date": df["date"].astype("datetime64[ns]"),
                    "value": val.astype("float64")})

import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
