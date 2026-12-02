import pandas as pd, numpy as np

o = pd.read_parquet("/inputs/supplied_oas.parquet", columns=["cusip", "date", "oas"])
o["cusip"] = o["cusip"].astype(str).str.strip().str.upper()
o["date"] = pd.to_datetime(o["date"]).astype("datetime64[ns]")
# valid OAS must be positive and finite for log
o.loc[~(o["oas"] > 0) | ~np.isfinite(o["oas"]), "oas"] = np.nan
o = o.dropna(subset=["oas"])
o = o.drop_duplicates(["cusip", "date"], keep="last")
o["lg"] = np.log(o["oas"])

# calendar month index
o["m"] = o["date"].dt.year * 12 + o["date"].dt.month
prev = o[["cusip", "m", "lg"]].copy()
prev["m"] = prev["m"] + 6
prev = prev.rename(columns={"lg": "lg_prev"})
r = o.merge(prev, on=["cusip", "m"], how="left")
r["value"] = (r["lg_prev"] - r["lg"]).astype("float64")  # log(OAS_{t-6}) - log(OAS_t)

out = r[["cusip", "date", "value"]].copy()
out["value"] = out["value"].astype("float64")
import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
