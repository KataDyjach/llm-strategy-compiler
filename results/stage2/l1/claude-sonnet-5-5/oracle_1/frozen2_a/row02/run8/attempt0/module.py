import pandas as pd
import numpy as np
import os

panel = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date"])
panel["cusip"] = panel["cusip"].astype(str).str.strip().str.upper()
panel["date"] = pd.to_datetime(panel["date"]).astype("datetime64[ns]")
panel = panel.drop_duplicates(["cusip", "date"])

fisd = pd.read_parquet("/inputs/fisd_issue.parquet",
                       columns=["complete_cusip", "coupon", "coupon_type", "offering_date"])
fisd["cusip"] = fisd["complete_cusip"].astype(str).str.strip().str.upper()
cpn = pd.to_numeric(fisd["coupon"], errors="coerce")
zero = fisd["coupon_type"].astype(str).str.strip().str.upper().eq("Z")
cpn = cpn.where(~(cpn.isna() & zero), 0.0)
fisd["value"] = cpn.astype("float64")
fisd["_od"] = pd.to_datetime(fisd["offering_date"], errors="coerce")
fisd["_has"] = fisd["value"].notna().astype(int)
fisd = fisd.sort_values(["cusip", "_has", "_od"], ascending=[True, False, True])
fisd = fisd.drop_duplicates("cusip", keep="first")[["cusip", "value"]]

out = panel.merge(fisd, on="cusip", how="left")
out["value"] = out["value"].astype("float64")
out = out[["cusip", "date", "value"]]
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
