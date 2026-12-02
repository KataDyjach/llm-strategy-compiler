import pandas as pd
import numpy as np
import os

panel = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date"])
panel["cusip"] = panel["cusip"].astype(object)
panel = panel[panel["cusip"].notna()].copy()
panel["cusip"] = panel["cusip"].astype(str).str.strip().str.upper()
panel["date"] = pd.to_datetime(panel["date"]).astype("datetime64[ns]")
panel = panel.drop_duplicates(["cusip", "date"]).reset_index(drop=True)

fisd = pd.read_parquet("/inputs/fisd_issue.parquet", columns=["complete_cusip", "coupon"])
fisd = fisd[fisd["complete_cusip"].notna()].copy()
fisd["cusip"] = fisd["complete_cusip"].astype(str).str.strip().str.upper()
fisd = fisd.drop_duplicates("cusip", keep="first")  # first record in file order
cmap = fisd.set_index("cusip")["coupon"].astype("float64")

panel["value"] = panel["cusip"].map(cmap).astype("float64")
out = panel[["cusip", "date", "value"]]

os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
