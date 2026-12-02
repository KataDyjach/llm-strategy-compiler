import pandas as pd
import numpy as np

df = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "ret_vw"])
df["cusip"] = df["cusip"].astype(object).astype(str).str.strip().str.upper()
df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
df["ret_vw"] = df["ret_vw"].astype("float64")
df = df.drop_duplicates(["cusip", "date"], keep="last").reset_index(drop=True)
df["mi"] = df["date"].dt.year * 12 + df["date"].dt.month

s = df.set_index(["cusip", "mi"])["ret_vw"]
total = np.zeros(len(df))
for k in range(1, 6):
    idx = pd.MultiIndex.from_arrays([df["cusip"].values, (df["mi"] - k).values])
    total = total + s.reindex(idx).to_numpy()  # NaN propagates -> requires all five
total = np.where(df["ret_vw"].notna().to_numpy(), total, np.nan)

out = pd.DataFrame({"cusip": df["cusip"].astype(str),
                    "date": df["date"],
                    "value": total.astype("float64")})
import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
