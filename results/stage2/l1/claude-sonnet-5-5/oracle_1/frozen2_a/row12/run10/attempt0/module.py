import pandas as pd, numpy as np
import os

df = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "ret_vw"])
df["cusip"] = df["cusip"].astype(object)
df = df[df["cusip"].notna()].copy()
df["cusip"] = df["cusip"].astype(str).str.strip().str.upper()
df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
df["m"] = df["date"].dt.year * 12 + df["date"].dt.month
df["ret_vw"] = df["ret_vw"].astype("float64")
df.loc[~np.isfinite(df["ret_vw"]), "ret_vw"] = np.nan

# one row per bond-month
df = df.drop_duplicates(["cusip", "date"], keep="last").reset_index(drop=True)

df["lr"] = np.log1p(df["ret_vw"].where(df["ret_vw"] > -1))
src = df[["cusip", "m", "lr"]]

total = np.zeros(len(df))
ok = np.ones(len(df), dtype=bool)
for k in range(1, 6):
    q = df[["cusip", "m"]].copy()
    q["m"] = q["m"] - k
    q = q.merge(src, on=["cusip", "m"], how="left")
    v = q["lr"].values
    ok &= ~np.isnan(v)
    total += np.nan_to_num(v)

val = np.where(ok, np.expm1(total), np.nan)
out = pd.DataFrame({"cusip": df["cusip"].astype(str), "date": df["date"],
                    "value": val.astype("float64")})
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
