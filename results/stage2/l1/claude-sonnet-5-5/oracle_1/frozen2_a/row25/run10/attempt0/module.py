import pandas as pd, numpy as np

o = pd.read_parquet("/inputs/supplied_oas.parquet", columns=["cusip", "date", "oas"])
o["cusip"] = o["cusip"].astype(str).str.strip().str.upper()
o["date"] = pd.to_datetime(o["date"]).astype("datetime64[ns]")
o["oas"] = o["oas"].astype("float64")
# log only for positive, finite OAS
o.loc[~(o["oas"] > 0) | ~np.isfinite(o["oas"]), "oas"] = np.nan
o = o.dropna(subset=["oas"])
o = o.drop_duplicates(["cusip", "date"], keep="last")
o["logoas"] = np.log(o["oas"])

# month index for exact calendar-month matching
o["m"] = o["date"].dt.year * 12 + o["date"].dt.month
lag = o[["cusip", "m", "logoas"]].copy()
lag["m"] = lag["m"] + 6
lag = lag.rename(columns={"logoas": "log_lag"})
r = o.merge(lag, on=["cusip", "m"], how="left")
r["value"] = (r["log_lag"] - r["logoas"]).astype("float64")

res = r[["cusip", "date", "value"]].copy()
res["cusip"] = res["cusip"].astype(str)
res["date"] = res["date"].astype("datetime64[ns]")
res = res.drop_duplicates(["cusip", "date"])

import os
os.makedirs("/output", exist_ok=True)
res.to_parquet("/output/result.parquet", index=False)
