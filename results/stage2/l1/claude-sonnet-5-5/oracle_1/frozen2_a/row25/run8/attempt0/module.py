import pandas as pd, numpy as np, os

df = pd.read_parquet("/inputs/supplied_oas.parquet", columns=["cusip", "date", "oas"])
df["cusip"] = df["cusip"].astype(str).str.strip().str.upper()
df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
df["oas"] = df["oas"].astype("float64")
# month index for exact calendar-month matching
df["m"] = df["date"].dt.year * 12 + df["date"].dt.month
df = df.drop_duplicates(["cusip", "date"], keep="last").reset_index(drop=True)

# log only defined for positive, finite OAS; otherwise treated as unobserved
ok = np.isfinite(df["oas"]) & (df["oas"] > 0)
df["lo"] = np.where(ok, np.log(df["oas"].where(ok, 1.0)), np.nan)

lag = df[["cusip", "m", "lo"]].copy()
lag["m"] = lag["m"] + 6          # value observed at m-6 is attached to month m
lag = lag.rename(columns={"lo": "lo_lag"})

out = df.merge(lag, on=["cusip", "m"], how="left")
out["value"] = (out["lo_lag"] - out["lo"]).astype("float64")  # log OAS(t-6) - log OAS(t)
out = out[["cusip", "date", "value"]]
out = out.drop_duplicates(["cusip", "date"])

os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
