import numpy as np
import pandas as pd

link = pd.read_parquet("/inputs/link.parquet", columns=["cusip", "date", "permno"])
link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
link["month"] = link["date"].values.astype("datetime64[M]")
link = link.drop_duplicates(["cusip", "month"], keep="first").reset_index(drop=True)

crsp = pd.read_parquet("/inputs/crsp_monthly.parquet",
                       columns=["PERMNO", "MthCalDt", "MthRet"])
crsp["month"] = pd.to_datetime(crsp["MthCalDt"]).values.astype("datetime64[M]")
crsp = crsp.dropna(subset=["MthRet"])
crsp = crsp.drop_duplicates(["PERMNO", "month"], keep="first")
# month index as integer
crsp["m"] = (crsp["month"].dt.year * 12 + crsp["month"].dt.month).astype(np.int64)
crsp["lr"] = np.log1p(crsp["MthRet"].astype(float))
# returns <= -100% would give -inf; keep via direct product instead
crsp["g"] = 1.0 + crsp["MthRet"].astype(float)
ret = crsp.set_index(["PERMNO", "m"])["g"]

link["m"] = (link["month"].dt.year * 12 + link["month"].dt.month).astype(np.int64)
has = link["permno"].notna()
res = pd.Series(np.nan, index=link.index, dtype="float64")

sub = link.loc[has, ["permno", "m"]].copy()
sub["permno"] = sub["permno"].astype(np.int64)
prod = pd.Series(1.0, index=sub.index)
ok = pd.Series(True, index=sub.index)
for k in range(1, 6):
    idx = pd.MultiIndex.from_arrays([sub["permno"].values, (sub["m"] - k).values])
    v = ret.reindex(idx).values
    ok &= ~np.isnan(v)
    prod = prod * v
val = np.where(ok, prod - 1.0, np.nan)
res.loc[sub.index] = val

out = pd.DataFrame({
    "cusip": link["cusip"].astype(str),
    "date": (link["month"] + pd.offsets.MonthEnd(0)).astype("datetime64[ns]"),
    "value": res.astype("float64"),
})
import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
