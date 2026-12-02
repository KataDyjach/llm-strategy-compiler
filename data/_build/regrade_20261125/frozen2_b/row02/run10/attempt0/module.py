import pandas as pd
import numpy as np

panel = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date"])
panel["cusip"] = panel["cusip"].astype(object)
panel["cusip"] = panel["cusip"].where(panel["cusip"].notna(), None)
panel["date"] = pd.to_datetime(panel["date"]).astype("datetime64[ns]")
panel["key"] = panel["cusip"].astype(str).str.strip().str.upper()

fisd = pd.read_parquet("/inputs/fisd_issue.parquet", columns=["complete_cusip", "coupon"])
fisd["key"] = fisd["complete_cusip"].astype(str).str.strip().str.upper()
fisd = fisd.drop_duplicates("key", keep="first")  # first record in file order
cmap = fisd.set_index("key")["coupon"].astype("float64")

panel = panel.drop_duplicates(["key", "date"], keep="first")
out = pd.DataFrame({
    "cusip": panel["cusip"].astype(str).values,
    "date": panel["date"].values,
    "value": panel["key"].map(cmap).astype("float64").values,
})
import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
