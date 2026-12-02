import numpy as np
import pandas as pd
import os

df = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "ret_vw"])
df["cusip"] = df["cusip"].astype(object).map(lambda x: str(x).strip().upper() if x is not None else None)
df = df[df["cusip"].notna()]
df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
df["date"] = df["date"] + pd.offsets.MonthEnd(0)
df["ret"] = df["ret_vw"].astype("float64")
df = df.drop(columns="ret_vw")

# one row per bond-month (prefer observed return)
df = df.sort_values(["cusip", "date", "ret"], na_position="first")
df = df.drop_duplicates(["cusip", "date"], keep="last").reset_index(drop=True)

codes, uniques = pd.factorize(df["cusip"])
m = (df["date"].dt.year * 12 + df["date"].dt.month).to_numpy().astype(np.int64)
key = codes.astype(np.int64) * 100000 + m
ret = df["ret"].to_numpy()

obs = pd.Series(ret, index=key)
obs = obs[~np.isnan(obs.to_numpy())]

total = np.zeros(len(df))
ok = np.ones(len(df), dtype=bool)
for k in range(1, 6):
    v = obs.reindex(key - k).to_numpy()
    ok &= ~np.isnan(v)
    total += np.nan_to_num(v)

ok &= ~np.isnan(ret)  # require observed return at t
value = np.where(ok, total, np.nan)

out = pd.DataFrame({
    "cusip": df["cusip"].astype(str),
    "date": df["date"].astype("datetime64[ns]"),
    "value": value.astype("float64"),
})
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
