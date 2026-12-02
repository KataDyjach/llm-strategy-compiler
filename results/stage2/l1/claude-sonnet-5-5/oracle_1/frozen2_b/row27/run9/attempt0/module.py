import numpy as np
import pandas as pd
import os

df = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "ret_vw"])
df["cusip"] = df["cusip"].astype(object).astype(str).str.strip().str.upper()
df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
df["ret_vw"] = df["ret_vw"].astype("float64")
df.loc[~np.isfinite(df["ret_vw"]), "ret_vw"] = np.nan

# month index (calendar months)
df["m"] = df["date"].dt.year * 12 + df["date"].dt.month
# one row per bond-month: keep last observed return
df = df.sort_values(["cusip", "m"])
df = df.dropna(subset=["ret_vw"])
df = df.drop_duplicates(["cusip", "m"], keep="last")

codes, uniq = pd.factorize(df["cusip"])
mmin, mmax = int(df["m"].min()), int(df["m"].max())
nm = mmax - mmin + 1
mat = np.full((len(uniq), nm), np.nan)
mi = df["m"].values - mmin
mat[codes, mi] = df["ret_vw"].values

# rolling over calendar months (columns), window 24, min 12 observations
wide = pd.DataFrame(mat.T)
sd = wide.rolling(window=24, min_periods=12).std(ddof=1).values.T
sd[np.isnan(mat)] = np.nan  # require observed return in month t

out = pd.DataFrame({
    "cusip": uniq[codes],
    "m": df["m"].values,
})
out["value"] = sd[codes, mi]
# month-end dates
yr = (out["m"] - 1) // 12
mo = (out["m"] - 1) % 12 + 1
out["date"] = (pd.to_datetime(dict(year=yr, month=mo, day=1)) + pd.offsets.MonthEnd(0)).astype("datetime64[ns]")
res = out[["cusip", "date", "value"]].copy()
res["cusip"] = res["cusip"].astype(str)
res["value"] = res["value"].astype("float64")

os.makedirs("/output", exist_ok=True)
res.to_parquet("/output/result.parquet", index=False)
