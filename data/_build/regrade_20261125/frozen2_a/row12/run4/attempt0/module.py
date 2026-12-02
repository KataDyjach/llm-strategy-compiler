import pandas as pd, numpy as np

df = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "ret_vw"])
df["cusip"] = df["cusip"].astype(object)
df = df[df["cusip"].notna()].copy()
df["cusip"] = df["cusip"].astype(str)
df["key"] = df["cusip"].str.strip().str.upper()
df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
df["m"] = df["date"].dt.year * 12 + df["date"].dt.month
df["ret"] = df["ret_vw"].astype("float64")
df = df.drop_duplicates(["key", "m"], keep="last").reset_index(drop=True)

# integer bond id for lookups
codes, _ = pd.factorize(df["key"])
df["id"] = codes.astype("int64")
M0 = df["m"].min()
nm = df["m"].max() - M0 + 1
lin = df["id"].values * (nm + 10) + (df["m"].values - M0 + 5)
ser = pd.Series(df["ret"].values, index=lin)

prod = np.ones(len(df))
ok = np.ones(len(df), dtype=bool)
for k in range(1, 6):
    tgt = lin - k
    r = ser.reindex(tgt).values
    ok &= ~np.isnan(r)
    prod *= (1.0 + np.nan_to_num(r))
val = np.where(ok, prod - 1.0, np.nan)

out = pd.DataFrame({
    "cusip": df["cusip"].astype(str),
    "date": df["date"],
    "value": val.astype("float64"),
})
import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
