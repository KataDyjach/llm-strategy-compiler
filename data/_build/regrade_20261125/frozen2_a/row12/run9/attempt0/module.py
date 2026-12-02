import pandas as pd, numpy as np

df = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "ret_vw"])
df["cusip"] = df["cusip"].astype(object)
df = df[df["cusip"].notna()].copy()
df["cusip"] = df["cusip"].astype(str).str.strip().str.upper()
df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
df["ret_vw"] = df["ret_vw"].astype("float64")
df["m"] = df["date"].dt.year * 12 + df["date"].dt.month

# one row per bond-month (keep last observation)
df = df.drop_duplicates(["cusip", "m"], keep="last").reset_index(drop=True)

base = df[["cusip", "date", "m"]].copy()
logsum = np.zeros(len(base))
ok = np.ones(len(base), dtype=bool)
for k in range(1, 6):
    lag = df[["cusip", "m", "ret_vw"]].copy()
    lag["m"] = lag["m"] + k  # return of month t-k appears at month t
    lag = lag.rename(columns={"ret_vw": "r"})
    mm = base[["cusip", "m"]].merge(lag, on=["cusip", "m"], how="left")
    r = mm["r"].to_numpy()
    ok &= np.isfinite(r) & (r > -1)
    logsum += np.log1p(np.where(np.isfinite(r) & (r > -1), r, 0.0))

val = np.where(ok, np.expm1(logsum), np.nan)
out = pd.DataFrame({"cusip": base["cusip"].astype(str), "date": base["date"],
                    "value": val.astype("float64")})
import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
