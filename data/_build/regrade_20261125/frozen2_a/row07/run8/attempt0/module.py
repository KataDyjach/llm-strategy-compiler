import pandas as pd
import numpy as np
import os

link = pd.read_parquet("/inputs/link.parquet", columns=["cusip", "date", "permno"])
crsp = pd.read_parquet("/inputs/crsp_monthly.parquet", columns=["PERMNO", "MthCalDt", "MthRet"])

# CRSP: calendar-month index, one return per permno-month
d = pd.to_datetime(crsp["MthCalDt"])
crsp["idx"] = d.dt.year * 12 + d.dt.month - 1
crsp = crsp.dropna(subset=["MthRet"])
crsp = crsp.groupby(["PERMNO", "idx"], as_index=False)["MthRet"].first()
crsp["lr"] = np.log1p(crsp["MthRet"].clip(lower=-0.999999999))
# a return of -100% -> product is -1; handle exactly
crsp["zero"] = (crsp["MthRet"] <= -1).astype(int)

# Link
link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
link["date"] = pd.to_datetime(link["date"]).astype("datetime64[ns]")
link["idx"] = link["date"].dt.year * 12 + link["date"].dt.month - 1
link = link.drop_duplicates(["cusip", "idx"], keep="first").reset_index(drop=True)
link["permno"] = link["permno"].astype("Int64")

out = link[["cusip", "date", "idx", "permno"]].copy()
valid = out["permno"].notna()
out["permno_i"] = out["permno"].fillna(-1).astype("int64")

cnt = np.zeros(len(out), dtype=int)
slr = np.zeros(len(out))
szero = np.zeros(len(out), dtype=int)
base = crsp[["PERMNO", "idx", "lr", "zero"]]
for k in range(1, 6):
    b = base.copy()
    b["idx"] = b["idx"] + k  # return of month t-k attaches to month t
    m = out[["permno_i", "idx"]].merge(b, left_on=["permno_i", "idx"],
                                       right_on=["PERMNO", "idx"], how="left")
    ok = m["lr"].notna().values
    cnt += ok
    slr += np.where(ok, m["lr"].values, 0.0)
    szero += np.where(ok, m["zero"].values, 0)

val = np.expm1(slr)
val = np.where(szero > 0, -1.0, val)
val = np.where((cnt == 5) & valid.values, val, np.nan)

out["value"] = val.astype("float64")
# month end of characteristic month
out["date"] = out["date"] + pd.offsets.MonthEnd(0)
res = out[["cusip", "date", "value"]]

os.makedirs("/output", exist_ok=True)
res.to_parquet("/output/result.parquet", index=False)
