import pandas as pd
import numpy as np
import os

panel = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date"])
panel["cusip"] = panel["cusip"].astype(object)
panel = panel[panel["cusip"].notna()].copy()
panel["cusip"] = panel["cusip"].astype(str)
panel["key"] = panel["cusip"].str.strip().str.upper()
panel["date"] = pd.to_datetime(panel["date"]).astype("datetime64[ns]")
panel = panel.drop_duplicates(["key", "date"]).reset_index(drop=True)

iss = pd.read_parquet(
    "/inputs/fisd_issue.parquet",
    columns=["complete_cusip", "coupon", "coupon_type", "offering_date", "maturity"],
)
iss = iss[iss["complete_cusip"].notna()].copy()
iss["key"] = iss["complete_cusip"].astype(str).str.strip().str.upper()
iss["coupon"] = pd.to_numeric(iss["coupon"], errors="coerce")
# zero-coupon bonds with missing coupon: coupon is 0
z = (iss["coupon_type"] == "Z") & iss["coupon"].isna()
iss.loc[z, "coupon"] = 0.0
# negative coupons are invalid
iss.loc[iss["coupon"] < 0, "coupon"] = np.nan
iss["off"] = pd.to_datetime(iss["offering_date"], errors="coerce")
iss["mat"] = pd.to_datetime(iss["maturity"], errors="coerce")

cnt = iss.groupby("key")["key"].transform("size")
single = iss[cnt == 1][["key", "coupon"]]
dup = iss[cnt > 1]

out = panel.merge(single, on="key", how="left")

if len(dup):
    # duplicate CUSIPs: pick the issue alive at the month end; if coupons agree use it
    d = panel[panel["key"].isin(dup["key"].unique())][["key", "date"]].merge(dup, on="key", how="left")
    alive = (d["off"].isna() | (d["off"] <= d["date"])) & (d["mat"].isna() | (d["mat"] >= d["date"] - pd.offsets.MonthEnd(1)))
    d = d[alive]
    g = d.groupby(["key", "date"])["coupon"].agg(["nunique", "first"]).reset_index()
    g["dcoupon"] = np.where(g["nunique"] <= 1, g["first"], np.nan)
    out = out.merge(g[["key", "date", "dcoupon"]], on=["key", "date"], how="left")
    out["coupon"] = out["coupon"].where(~out["key"].isin(dup["key"].unique()), out["dcoupon"])
    out = out.drop(columns="dcoupon")

res = pd.DataFrame({
    "cusip": out["cusip"].astype(str),
    "date": out["date"].astype("datetime64[ns]"),
    "value": out["coupon"].astype("float64"),
})
os.makedirs("/output", exist_ok=True)
res.to_parquet("/output/result.parquet", index=False)
