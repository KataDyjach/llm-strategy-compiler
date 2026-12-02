import pandas as pd, numpy as np
from scipy.special import ndtr
import os

oas = pd.read_parquet("/inputs/supplied_oas.parquet", columns=["cusip", "date", "oas"])
d2d = pd.read_parquet("/inputs/supplied_d2d.parquet", columns=["cusip", "date", "d2d", "pd_naive"])

for df in (oas, d2d):
    df["cusip"] = df["cusip"].astype(str).str.strip().str.upper()
    df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")

oas = oas.drop_duplicates(["cusip", "date"], keep="last")
d2d = d2d.drop_duplicates(["cusip", "date"], keep="last")

m = oas.merge(d2d, on=["cusip", "date"], how="outer")
o = m["oas"].astype(float).to_numpy()
d = m["d2d"].astype(float).to_numpy()
p = m["pd_naive"].astype(float).to_numpy()
with np.errstate(all="ignore"):
    pcalc = ndtr(-d)
p = np.where(np.isfinite(p), p, pcalc)

ok = np.isfinite(o) & np.isfinite(d) & np.isfinite(p)
with np.errstate(all="ignore"):
    ratio = o / (0.05 + p)
    val = np.sign(ratio) * np.log1p(np.abs(ratio))
val = np.where(ok & np.isfinite(val), val, np.nan)

out = pd.DataFrame({"cusip": m["cusip"].astype(str),
                    "date": m["date"].astype("datetime64[ns]"),
                    "value": val.astype("float64")})
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
