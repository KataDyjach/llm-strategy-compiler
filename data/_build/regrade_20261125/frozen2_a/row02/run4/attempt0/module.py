import pandas as pd
import numpy as np
import os

panel = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date"])
panel["cusip"] = panel["cusip"].astype(object).astype(str).str.strip().str.upper()
panel["date"] = pd.to_datetime(panel["date"]).astype("datetime64[ns]")
panel = panel.drop_duplicates(["cusip", "date"])

fisd = pd.read_parquet(
    "/inputs/fisd_issue.parquet",
    columns=["complete_cusip", "issue_id", "coupon", "coupon_type"],
)
fisd["cusip"] = fisd["complete_cusip"].astype(str).str.strip().str.upper()
fisd["coupon"] = pd.to_numeric(fisd["coupon"], errors="coerce")
# Zero-coupon bonds with a missing coupon: the annual coupon is 0
z = (fisd["coupon_type"] == "Z") & fisd["coupon"].isna()
fisd.loc[z, "coupon"] = 0.0
# Deterministic duplicate handling: prefer non-missing coupon, then lowest issue_id
fisd["_miss"] = fisd["coupon"].isna().astype(int)
fisd = fisd.sort_values(["cusip", "_miss", "issue_id"]).drop_duplicates("cusip")
cp = fisd[["cusip", "coupon"]]

out = panel.merge(cp, on="cusip", how="left")
out = out.rename(columns={"coupon": "value"})
out["value"] = out["value"].astype("float64")
out = out[["cusip", "date", "value"]]

os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
