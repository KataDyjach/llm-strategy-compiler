import numpy as np
import pandas as pd

df = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "ret_vw"])
df["cusip"] = df["cusip"].astype(object).astype(str).str.strip().str.upper()
df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
df["ret_vw"] = df["ret_vw"].astype("float64")
df = df.drop_duplicates(["cusip", "date"], keep="last").reset_index(drop=True)
df["m"] = df["date"].dt.year * 12 + df["date"].dt.month

base = df[["cusip", "date", "m"]].copy()
r = df[["cusip", "m", "ret_vw"]].dropna(subset=["ret_vw"])
r = r[r["ret_vw"] > -1.0] if False else r

prod = np.ones(len(base))
ok = np.ones(len(base), dtype=bool)
for k in range(1, 6):
    lag = r.copy()
    lag["m"] = lag["m"] + k  # return of month (m_new - k) is assigned to m_new
    lag = lag.rename(columns={"ret_vw": "r"})
    mg = base[["cusip", "m"]].merge(lag, on=["cusip", "m"], how="left")
    v = mg["r"].to_numpy(dtype="float64")
    ok &= ~np.isnan(v)
    prod *= (1.0 + np.where(np.isnan(v), 0.0, v))

val = np.where(ok, prod - 1.0, np.nan)
out = pd.DataFrame({"cusip": base["cusip"].astype(str), "date": base["date"],
                    "value": val.astype("float64")})
import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
