import numpy as np
import pandas as pd

def clean_cusip(s):
    return s.astype(str).str.strip().str.upper()

oas = pd.read_parquet("/inputs/supplied_oas.parquet", columns=["cusip", "date", "oas"])
oas["cusip"] = clean_cusip(oas["cusip"])
oas["date"] = pd.to_datetime(oas["date"]).astype("datetime64[ns]") + pd.offsets.MonthEnd(0)
oas["oas"] = oas["oas"].astype("float64")
oas = oas.drop_duplicates(["cusip", "date"], keep="last")

panel = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date"])
panel["cusip"] = clean_cusip(panel["cusip"])
panel["date"] = pd.to_datetime(panel["date"]).astype("datetime64[ns]") + pd.offsets.MonthEnd(0)
panel = panel.drop_duplicates()

keys = pd.concat([panel[["cusip", "date"]], oas[["cusip", "date"]]]).drop_duplicates()

cur = oas[["cusip", "date", "oas"]].rename(columns={"oas": "oas_t"})
lag = oas[["cusip", "date", "oas"]].copy()
lag["date"] = lag["date"] + pd.offsets.MonthEnd(6)
lag = lag.rename(columns={"oas": "oas_l"})

df = keys.merge(cur, on=["cusip", "date"], how="left").merge(lag, on=["cusip", "date"], how="left")
FLOOR = 0.0001
val = np.log(np.maximum(df["oas_l"].to_numpy(), FLOOR)) - np.log(np.maximum(df["oas_t"].to_numpy(), FLOOR))
# np.maximum propagates NaN, so missing at either date gives NaN
val = np.where(np.isfinite(val), val, np.nan)
df["value"] = val.astype("float64")

out = df[["cusip", "date", "value"]].copy()
out["cusip"] = out["cusip"].astype(str)
out["date"] = out["date"].astype("datetime64[ns]")

import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
