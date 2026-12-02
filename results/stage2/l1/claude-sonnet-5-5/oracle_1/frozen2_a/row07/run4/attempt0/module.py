import numpy as np
import pandas as pd

# Link: one row per bond-month
link = pd.read_parquet("/inputs/link.parquet", columns=["cusip", "date", "permno"])
link["cusip"] = link["cusip"].astype("string").str.strip().str.upper()
link["month"] = pd.to_datetime(link["date"]).dt.to_period("M")
link = link.drop_duplicates(["cusip", "month"], keep="first")

# CRSP monthly returns, one per permno-calendar month
crsp = pd.read_parquet("/inputs/crsp_monthly.parquet",
                       columns=["PERMNO", "MthCalDt", "MthRet"])
crsp["month"] = pd.to_datetime(crsp["MthCalDt"]).dt.to_period("M")
crsp = crsp.dropna(subset=["MthRet"])
crsp = crsp.groupby(["PERMNO", "month"], as_index=False)["MthRet"].first()

# Gross returns pivot (permno x month), complete month grid
piv = crsp.pivot(index="PERMNO", columns="month", values="MthRet")
allm = pd.period_range(piv.columns.min(), piv.columns.max() + 1, freq="M")
piv = piv.reindex(columns=allm)
g = np.log1p(piv.where(piv > -1))  # return <= -1 would be invalid in log; treated as missing
g = np.log1p(piv)  # -1 return gives -inf -> product 0 (valid total loss)
# momentum at t: product over t-5..t-1 of (1+r) - 1, all five observed
acc = None
cnt = None
for k in range(1, 6):
    s = g.shift(k, axis=1)
    o = piv.shift(k, axis=1).notna().astype(int)
    acc = s if acc is None else acc + s
    cnt = o if cnt is None else cnt + o
mom = np.expm1(acc.where(cnt == 5))
mom = mom.stack(future_stack=True) if hasattr(mom, "stack") else mom
mom = mom.rename("value").reset_index()
mom.columns = ["permno", "month", "value"]
mom = mom.dropna(subset=["value"])

link = link.dropna(subset=["permno"])
link["permno"] = link["permno"].astype("int64")
out = link.merge(mom, on=["permno", "month"], how="left")
out["date"] = out["month"].dt.to_timestamp(how="end").dt.normalize().astype("datetime64[ns]")
out["cusip"] = out["cusip"].astype(str)
out["value"] = out["value"].astype("float64")

# Include bond-months without a link as NaN
full = pd.read_parquet("/inputs/link.parquet", columns=["cusip", "date"])
full["cusip"] = full["cusip"].astype("string").str.strip().str.upper().astype(str)
full["month"] = pd.to_datetime(full["date"]).dt.to_period("M")
full = full.drop_duplicates(["cusip", "month"])
res = full[["cusip", "month"]].merge(out[["cusip", "month", "date", "value"]],
                                     on=["cusip", "month"], how="left")
res["date"] = res["month"].dt.to_timestamp(how="end").dt.normalize().astype("datetime64[ns]")
res = res[["cusip", "date", "value"]]
res["value"] = res["value"].astype("float64")

import os
os.makedirs("/output", exist_ok=True)
res.to_parquet("/output/result.parquet", index=False)
