import pandas as pd
import numpy as np

panel = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date"])
panel["cusip"] = panel["cusip"].astype(object).astype(str).str.strip().str.upper()
panel["date"] = pd.to_datetime(panel["date"]).astype("datetime64[ns]")
panel = panel.drop_duplicates(["cusip", "date"], keep="last").reset_index(drop=True)

fi = pd.read_parquet("/inputs/fisd_issue.parquet",
                     columns=["complete_cusip", "issue_id", "coupon", "coupon_type"])
fi = fi[fi["complete_cusip"].notna()].copy()
fi["cusip"] = fi["complete_cusip"].astype(str).str.strip().str.upper()
c = pd.to_numeric(fi["coupon"], errors="coerce").astype("float64")
# zero-coupon bonds with missing coupon: coupon is 0
zero = fi["coupon_type"].astype(object).eq("Z") & c.isna()
c = c.where(~zero, 0.0)
fi["value"] = c
# for duplicated cusips prefer a row with non-missing coupon, then lowest issue_id
fi["miss"] = fi["value"].isna().astype(int)
fi = fi.sort_values(["cusip", "miss", "issue_id"]).drop_duplicates("cusip", keep="first")
m = fi[["cusip", "value"]]

out = panel.merge(m, on="cusip", how="left")
out["value"] = out["value"].astype("float64")
out = out[["cusip", "date", "value"]]

import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
