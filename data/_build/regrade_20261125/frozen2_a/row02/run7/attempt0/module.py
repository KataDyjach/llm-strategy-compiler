import pandas as pd
import numpy as np
import os

panel = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date"])
panel["cusip"] = panel["cusip"].astype(object).map(
    lambda x: x.strip().upper() if isinstance(x, str) else x)
panel = panel.dropna(subset=["cusip", "date"])
panel["date"] = pd.to_datetime(panel["date"]).astype("datetime64[ns]")
panel = panel.drop_duplicates(["cusip", "date"])

iss = pd.read_parquet("/inputs/fisd_issue.parquet",
                      columns=["complete_cusip", "coupon", "coupon_type"])
iss = iss.dropna(subset=["complete_cusip"])
iss["cusip"] = iss["complete_cusip"].astype(str).str.strip().str.upper()
iss["coupon"] = pd.to_numeric(iss["coupon"], errors="coerce")
# zero-coupon bonds with missing coupon: coupon is 0
z = (iss["coupon_type"] == "Z") & iss["coupon"].isna()
iss.loc[z, "coupon"] = 0.0
# negative coupons are invalid
iss.loc[iss["coupon"] < 0, "coupon"] = np.nan

# one value per cusip; conflicting duplicates -> NaN
g = iss.groupby("cusip")["coupon"]
agg = pd.DataFrame({"mn": g.min(), "mx": g.max()})
agg["value"] = np.where(agg["mn"] == agg["mx"], agg["mn"], np.nan)
cmap = agg["value"]

panel["value"] = panel["cusip"].map(cmap).astype("float64")
out = panel[["cusip", "date", "value"]].reset_index(drop=True)
out["cusip"] = out["cusip"].astype(str)

os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
