import pandas as pd
import numpy as np

p = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date"])
p["cusip"] = p["cusip"].astype(str).str.strip().str.upper()
p["date"] = pd.to_datetime(p["date"]).astype("datetime64[ns]")
p = p.drop_duplicates(["cusip", "date"])

f = pd.read_parquet("/inputs/fisd_issue.parquet",
                    columns=["complete_cusip", "issue_id", "coupon", "coupon_type"])
f["cusip"] = f["complete_cusip"].astype(str).str.strip().str.upper()
f["coupon"] = pd.to_numeric(f["coupon"], errors="coerce")
f.loc[f["coupon"].isna() & (f["coupon_type"] == "Z"), "coupon"] = 0.0
# prefer rows with non-missing coupon; deterministic by issue_id
f["miss"] = f["coupon"].isna()
f = f.sort_values(["cusip", "miss", "issue_id"]).drop_duplicates("cusip")
f = f[["cusip", "coupon"]]

m = p.merge(f, on="cusip", how="left")
out = pd.DataFrame({
    "cusip": m["cusip"].astype(str),
    "date": m["date"].astype("datetime64[ns]"),
    "value": m["coupon"].astype("float64"),
})
import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
