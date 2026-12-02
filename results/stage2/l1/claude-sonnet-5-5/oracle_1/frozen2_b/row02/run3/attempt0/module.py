import pandas as pd
import numpy as np

panel = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date"])
panel["cusip"] = panel["cusip"].astype(object)
panel = panel[panel["cusip"].notna()].copy()
panel["cusip"] = panel["cusip"].astype(str)
panel["date"] = pd.to_datetime(panel["date"]).astype("datetime64[ns]")
panel["key"] = panel["cusip"].str.strip().str.upper()

issue = pd.read_parquet("/inputs/fisd_issue.parquet", columns=["complete_cusip", "coupon"])
issue = issue[issue["complete_cusip"].notna()].copy()
issue["key"] = issue["complete_cusip"].astype(str).str.strip().str.upper()
# first matching issue record in file order
issue = issue.drop_duplicates("key", keep="first")[["key", "coupon"]]

m = panel.merge(issue, on="key", how="left")
m["value"] = m["coupon"].astype("float64")
out = m[["cusip", "date", "value"]].drop_duplicates(["cusip", "date"], keep="first")
out = out.reset_index(drop=True)

import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
