import numpy as np
import pandas as pd

df = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "ret_vw"])
df["cusip"] = df["cusip"].astype(object).astype(str).str.strip().str.upper()
df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
df["ret_vw"] = df["ret_vw"].astype("float64")
df = df.drop_duplicates(["cusip", "date"], keep="last").reset_index(drop=True)

codes, _ = pd.factorize(df["cusip"])
m = (df["date"].dt.year * 12 + df["date"].dt.month - 1).to_numpy().astype(np.int64)
key = codes.astype(np.int64) * 100000 + m

lr = np.log1p(df["ret_vw"].to_numpy())
lr[~np.isfinite(lr)] = np.nan  # ret <= -1 or missing -> undefined

order = np.argsort(key)
skey = key[order]
slr = lr[order]

total = np.zeros(len(df))
for k in range(1, 6):
    q = key - k
    pos = np.searchsorted(skey, q)
    pos_c = np.clip(pos, 0, len(skey) - 1)
    found = skey[pos_c] == q
    v = np.where(found, slr[pos_c], np.nan)
    total = total + v  # NaN propagates -> require all five months

value = np.expm1(total)
out = pd.DataFrame({"cusip": df["cusip"].astype(str), "date": df["date"],
                    "value": value.astype("float64")})
import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
