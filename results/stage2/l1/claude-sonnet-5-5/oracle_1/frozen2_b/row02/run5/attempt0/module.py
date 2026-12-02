import pandas as pd
import numpy as np
import os

panel = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date"])
panel["cusip"] = panel["cusip"].astype(object).where(panel["cusip"].notna(), None)
panel["cusip"] = panel["cusip"].astype(str)
panel["date"] = pd.to_datetime(panel["date"]).astype("datetime64[ns]")
panel["key"] = panel["cusip"].str.strip().str.upper()

fisd = pd.read_parquet("/inputs/fisd_issue.parquet", columns=["complete_cusip", "coupon"])
fisd = fisd[fisd["complete_cusip"].notna()].copy()
fisd["key"] = fisd["complete_cusip"].astype(str).str.strip().str.upper()
fisd = fisd.drop_duplicates("key", keep="first")
cmap = fisd.set_index("key")["coupon"].astype("float64")

panel = panel.drop_duplicates(["cusip", "date"], keep="first")
panel["value"] = panel["key"].map(cmap).astype("float64")

out = panel[["cusip", "date", "value"]].reset_index(drop=True)
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
