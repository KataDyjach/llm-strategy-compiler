import pandas as pd
import numpy as np

# Panel keys
p = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date"])
p["cusip"] = p["cusip"].astype(object)
p = p[p["cusip"].notna()].copy()
p["cusip"] = p["cusip"].astype(str)
p["date"] = pd.to_datetime(p["date"]).astype("datetime64[ns]")
p["key"] = p["cusip"].str.strip().str.upper()
p = p.drop_duplicates(["cusip", "date"]).reset_index(drop=True)

# FISD issue data
f = pd.read_parquet("/inputs/fisd_issue.parquet",
                    columns=["complete_cusip", "coupon", "coupon_type"])
f = f[f["complete_cusip"].notna()].copy()
f["key"] = f["complete_cusip"].astype(str).str.strip().str.upper()
f["coupon"] = pd.to_numeric(f["coupon"], errors="coerce")
# Zero-coupon bonds with missing coupon have a coupon of 0
z = f["coupon_type"].astype(object).eq("Z") & f["coupon"].isna()
f.loc[z, "coupon"] = 0.0
# Negative coupons are invalid
f.loc[f["coupon"] < 0, "coupon"] = np.nan

# One value per CUSIP: if duplicate rows conflict, the value is ambiguous -> NaN
g = f.groupby("key")["coupon"]
nun = g.nunique(dropna=True)
val = g.first()  # first non-null
val[nun > 1] = np.nan
cmap = val.rename("value").reset_index()

out = p.merge(cmap, on="key", how="left")
out["value"] = out["value"].astype("float64")
out = out[["cusip", "date", "value"]]

import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
