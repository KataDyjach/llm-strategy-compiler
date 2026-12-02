import pandas as pd, numpy as np

o = pd.read_parquet("/inputs/supplied_oas.parquet", columns=["cusip", "date", "oas"])
o["cusip"] = o["cusip"].astype(str).str.strip().str.upper()
o["date"] = pd.to_datetime(o["date"]).astype("datetime64[ns]")
o["oas"] = o["oas"].astype("float64")
o = o.drop_duplicates(["cusip", "date"], keep="last").reset_index(drop=True)

# OAS must be observed and positive for a log to be defined
o.loc[~np.isfinite(o["oas"]) | (o["oas"] <= 0), "oas"] = np.nan
o["logoas"] = np.log(o["oas"])

# lagged value: exact calendar month, six months earlier
per = o["date"].dt.to_period("M")
cur = pd.DataFrame({"cusip": o["cusip"], "per": per, "date": o["date"], "cur": o["logoas"]})
lag = pd.DataFrame({"cusip": o["cusip"], "per": per + 6, "lagv": o["logoas"]})
m = cur.merge(lag, on=["cusip", "per"], how="left")
m["value"] = (m["lagv"] - m["cur"]).astype("float64")   # log(OAS_{t-6}) - log(OAS_t)

out = m[["cusip", "date", "value"]].copy()
out["cusip"] = out["cusip"].astype(str)
out["date"] = out["date"].astype("datetime64[ns]")
out = out.drop_duplicates(["cusip", "date"])

import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
