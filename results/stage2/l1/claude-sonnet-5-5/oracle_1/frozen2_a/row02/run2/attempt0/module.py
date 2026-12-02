import pandas as pd
import numpy as np
import os

panel = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date"])
panel["cusip"] = panel["cusip"].astype(object).astype(str).str.strip().str.upper()
panel["date"] = pd.to_datetime(panel["date"]).astype("datetime64[ns]")
panel = panel.drop_duplicates(["cusip", "date"]).reset_index(drop=True)

fi = pd.read_parquet(
    "/inputs/fisd_issue.parquet",
    columns=["complete_cusip", "issue_id", "coupon", "coupon_type",
             "offering_date", "maturity"],
)
fi["cusip"] = fi["complete_cusip"].astype(str).str.strip().str.upper()
fi["coupon"] = pd.to_numeric(fi["coupon"], errors="coerce")
# zero-coupon bonds pay no coupon: report 0 when the rate is missing
z = (fi["coupon_type"] == "Z") & fi["coupon"].isna()
fi.loc[z, "coupon"] = 0.0
fi["off"] = pd.to_datetime(fi["offering_date"], errors="coerce").astype("datetime64[ns]")
fi["mat"] = pd.to_datetime(fi["maturity"], errors="coerce").astype("datetime64[ns]")
fi = fi[["cusip", "issue_id", "coupon", "off", "mat"]]

dup = fi["cusip"].duplicated(keep=False)
single = fi[~dup].drop_duplicates("cusip")
multi = fi[dup]

m = panel.merge(single[["cusip", "coupon"]], on="cusip", how="left")

if len(multi):
    pm = panel[panel["cusip"].isin(multi["cusip"])]
    mm = pm.merge(multi, on="cusip", how="left")
    # prefer rows with a coupon, then rows alive at the month end, then lowest issue_id
    mm["has"] = mm["coupon"].notna().astype(int)
    mm["alive"] = ((mm["off"].isna() | (mm["off"] <= mm["date"] + pd.offsets.MonthEnd(0)))
                   & (mm["mat"].isna() | (mm["mat"] >= mm["date"]))).astype(int)
    mm = mm.sort_values(["cusip", "date", "has", "alive", "issue_id"],
                        ascending=[True, True, False, False, True])
    mm = mm.drop_duplicates(["cusip", "date"])
    mp = mm.set_index(["cusip", "date"])["coupon"]
    idx = pd.MultiIndex.from_frame(m[["cusip", "date"]])
    sel = m["cusip"].isin(multi["cusip"]).values
    vals = mp.reindex(idx).values
    m.loc[sel, "coupon"] = vals[sel]

out = pd.DataFrame({
    "cusip": m["cusip"].astype(str),
    "date": m["date"].astype("datetime64[ns]"),
    "value": m["coupon"].astype("float64"),
})
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
