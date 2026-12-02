import numpy as np
import pandas as pd

link = pd.read_parquet("/inputs/link.parquet", columns=["cusip", "date", "permno"])
crsp = pd.read_parquet("/inputs/crsp_monthly.parquet",
                       columns=["PERMNO", "MthCalDt", "MthRet"])

# month index for stock records
d = pd.to_datetime(crsp["MthCalDt"])
crsp["m"] = d.dt.year.astype("int64") * 12 + d.dt.month.astype("int64") - 1
crsp = crsp.reset_index(drop=True)
# keep first record in input order (main extract precedes supplements)
crsp = crsp.drop_duplicates(subset=["PERMNO", "m"], keep="first")
crsp = crsp.rename(columns={"PERMNO": "permno"})
crsp["permno"] = crsp["permno"].astype("int64")

# observation at t
obs = crsp[["permno", "m"]].copy()
obs["has_t"] = True

# lagged returns, t-1 ... t-5 ; stock row at month m contributes to t = m+k
ret = crsp[["permno", "m", "MthRet"]]
tot = None
cnt = None
base = obs[["permno", "m"]].copy()
mom = None
for k in range(1, 6):
    s = ret.copy()
    s["m"] = s["m"] + k  # return of month t-k assigned to t
    s = s.rename(columns={"MthRet": f"r{k}"})
    mom = s if mom is None else mom.merge(s, on=["permno", "m"], how="outer")
mom = mom.merge(obs, on=["permno", "m"], how="inner")  # require observation at t
rc = [f"r{k}" for k in range(1, 6)]
ok = mom[rc].notna().all(axis=1)
mom["value"] = np.where(ok, mom[rc].sum(axis=1, skipna=False), np.nan)
mom = mom[["permno", "m", "value"]]

# link
link = link.copy()
link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
dl = pd.to_datetime(link["date"])
link["m"] = dl.dt.year.astype("int64") * 12 + dl.dt.month.astype("int64") - 1
link["date"] = (dl.dt.to_period("M").dt.to_timestamp("M")).astype("datetime64[ns]")
link["permno"] = link["permno"].astype("Int64")

out = link.merge(mom.assign(permno=mom["permno"].astype("Int64")),
                 on=["permno", "m"], how="left")
out = out[["cusip", "date", "value"]]
out["value"] = out["value"].astype("float64")
out = out.drop_duplicates(subset=["cusip", "date"], keep="first")

import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
