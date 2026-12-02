import pandas as pd
import numpy as np
import os

panel = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date"])
panel["cusip"] = panel["cusip"].astype(object).astype(str)
panel["date"] = pd.to_datetime(panel["date"]).astype("datetime64[ns]")
panel["key"] = panel["cusip"].str.strip().str.upper()
panel = panel.drop_duplicates(["cusip", "date"]).reset_index(drop=True)

fisd = pd.read_parquet(
    "/inputs/fisd_issue.parquet",
    columns=["complete_cusip", "issue_id", "coupon", "coupon_type",
             "offering_date", "maturity"],
)
fisd = fisd[fisd["complete_cusip"].notna()].copy()
fisd["key"] = fisd["complete_cusip"].astype(str).str.strip().str.upper()

coupon = pd.to_numeric(fisd["coupon"], errors="coerce")
# zero-coupon bonds with missing coupon -> 0
zero = coupon.isna() & (fisd["coupon_type"] == "Z")
coupon = coupon.mask(zero, 0.0)
coupon = coupon.where(coupon >= 0)
fisd["coupon_val"] = coupon
fisd["off"] = pd.to_datetime(fisd["offering_date"], errors="coerce").astype("datetime64[ns]")
fisd["mat"] = pd.to_datetime(fisd["maturity"], errors="coerce").astype("datetime64[ns]")

fisd = fisd[["key", "issue_id", "coupon_val", "off", "mat"]]

cnt = fisd.groupby("key")["issue_id"].transform("size")
single = fisd[cnt == 1].drop_duplicates("key")
multi = fisd[cnt > 1]

out = panel.merge(single[["key", "coupon_val"]], on="key", how="left")

if len(multi):
    m = panel.merge(multi, on="key", how="inner")
    valid = ((m["off"].isna() | (m["off"] <= m["date"])) &
             (m["mat"].isna() | (m["mat"] >= m["date"])))
    m["valid"] = valid.astype(int)
    m["hasc"] = m["coupon_val"].notna().astype(int)
    m = m.sort_values(["cusip", "date", "valid", "hasc", "issue_id"],
                      ascending=[True, True, False, False, True])
    m = m.drop_duplicates(["cusip", "date"])[["cusip", "date", "coupon_val"]]
    m = m.rename(columns={"coupon_val": "cv2"})
    out = out.merge(m, on=["cusip", "date"], how="left")
    out["coupon_val"] = out["coupon_val"].where(out["cv2"].isna(), out["cv2"])
    out = out.drop(columns=["cv2"])

res = pd.DataFrame({
    "cusip": out["cusip"].astype(str),
    "date": out["date"].astype("datetime64[ns]"),
    "value": out["coupon_val"].astype("float64"),
})
res = res.drop_duplicates(["cusip", "date"])
os.makedirs("/output", exist_ok=True)
res.to_parquet("/output/result.parquet", index=False)
