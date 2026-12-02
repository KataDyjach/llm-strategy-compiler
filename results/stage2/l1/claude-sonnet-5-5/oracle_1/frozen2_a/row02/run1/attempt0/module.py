import pandas as pd, numpy as np

p = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date"])
p["cusip"] = p["cusip"].astype(object).astype(str).str.strip().str.upper()
p["date"] = pd.to_datetime(p["date"]).astype("datetime64[ns]")
p = p.drop_duplicates(["cusip", "date"]).reset_index(drop=True)

f = pd.read_parquet("/inputs/fisd_issue.parquet",
                    columns=["complete_cusip", "issue_id", "coupon", "coupon_type", "offering_date"])
f["cusip"] = f["complete_cusip"].astype(str).str.strip().str.upper()
c = pd.to_numeric(f["coupon"], errors="coerce")
# zero-coupon bonds with missing coupon: coupon is 0
c = c.where(~(c.isna() & (f["coupon_type"] == "Z")), 0.0)
f["coupon_v"] = c
f["off"] = pd.to_datetime(f["offering_date"], errors="coerce")

single = f[~f["cusip"].duplicated(keep=False)][["cusip", "coupon_v"]]
dup = f[f["cusip"].duplicated(keep=False)].copy()

out = p.merge(single, on="cusip", how="left")

if len(dup):
    dup = dup.sort_values("off")
    m = p[p["cusip"].isin(dup["cusip"].unique())].copy()
    parts = []
    for cu, g in m.groupby("cusip"):
        d = dup[dup["cusip"] == cu].sort_values("off")
        g = g.sort_values("date")
        # issue in effect: latest offering on/before month end; else earliest
        offs = d["off"].values
        vals = d["coupon_v"].values
        res = []
        for dt in g["date"].values:
            idx = np.where(offs <= dt)[0]
            res.append(vals[idx[-1]] if len(idx) else vals[0])
        g["cv2"] = res
        parts.append(g[["cusip", "date", "cv2"]])
    if parts:
        dd = pd.concat(parts)
        out = out.merge(dd, on=["cusip", "date"], how="left")
        out["coupon_v"] = out["coupon_v"].where(out["cv2"].isna(), out["cv2"])
        out = out.drop(columns="cv2")

out["value"] = out["coupon_v"].astype("float64")
res = out[["cusip", "date", "value"]]
import os
os.makedirs("/output", exist_ok=True)
res.to_parquet("/output/result.parquet", index=False)
