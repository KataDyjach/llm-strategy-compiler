import pandas as pd
import numpy as np
import os

panel = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date"])
panel["cusip"] = panel["cusip"].astype(object).astype(str).str.strip().str.upper()
panel["date"] = pd.to_datetime(panel["date"]).astype("datetime64[ns]")
panel = panel.drop_duplicates(["cusip", "date"], keep="first").reset_index(drop=True)

fisd = pd.read_parquet("/inputs/fisd_issue.parquet", columns=["complete_cusip", "coupon"])
fisd["cusip"] = fisd["complete_cusip"].astype(object).astype(str).str.strip().str.upper()
fisd = fisd[fisd["complete_cusip"].notna()]
# first matching issue record in file order
fisd = fisd.drop_duplicates("cusip", keep="first")[["cusip", "coupon"]]

m = panel.merge(fisd, on="cusip", how="left")
m["value"] = m["coupon"].astype("float64")
out = m[["cusip", "date", "value"]]

os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
