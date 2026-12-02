import numpy as np
import pandas as pd
import os

df = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "ret_vw"])
df["cusip"] = df["cusip"].astype(object)
df = df[df["cusip"].notna()].copy()
df["cusip"] = df["cusip"].astype(str).str.strip().str.upper()
df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
df["ret_vw"] = df["ret_vw"].astype("float64")
df = df.drop_duplicates(["cusip", "date"], keep="last").reset_index(drop=True)

df["m"] = df["date"].dt.year * 12 + df["date"].dt.month - 1
valid = df["ret_vw"].notna() & (df["ret_vw"] > -1)
lg = pd.Series(np.where(valid, np.log1p(df["ret_vw"].where(valid, 0.0)), np.nan), index=df.index)
base = pd.DataFrame({"cusip": df["cusip"], "m": df["m"], "lg": lg})

acc = df[["cusip", "m"]].copy()
acc["s"] = 0.0
ok = pd.Series(True, index=df.index)
key = pd.MultiIndex.from_arrays([base["cusip"], base["m"]])
lookup = base.set_index(["cusip", "m"])["lg"]
for k in range(1, 6):
    idx = pd.MultiIndex.from_arrays([df["cusip"], df["m"] - k])
    v = lookup.reindex(idx).to_numpy()
    ok &= ~np.isnan(v)
    acc["s"] += np.nan_to_num(v)

val = np.where(ok, np.expm1(acc["s"].to_numpy()), np.nan)
out = pd.DataFrame({"cusip": df["cusip"].astype(str), "date": df["date"], "value": val.astype("float64")})
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
