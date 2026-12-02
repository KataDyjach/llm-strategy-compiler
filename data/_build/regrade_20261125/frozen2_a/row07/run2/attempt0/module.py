import pandas as pd
import numpy as np
import os

link = pd.read_parquet("/inputs/link.parquet", columns=["cusip", "date", "permno"])
link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
link["date"] = pd.to_datetime(link["date"]).astype("datetime64[ns]")
link["mi"] = link["date"].dt.year * 12 + (link["date"].dt.month - 1)

crsp = pd.read_parquet("/inputs/crsp_monthly.parquet", columns=["PERMNO", "MthCalDt", "MthRet"])
d = pd.to_datetime(crsp["MthCalDt"])
crsp["mi"] = d.dt.year * 12 + (d.dt.month - 1)
crsp = crsp.dropna(subset=["MthRet"])
# duplicates agree on returns; keep one per permno-month
crsp = crsp.groupby(["PERMNO", "mi"], as_index=False)["MthRet"].first()
crsp["lr"] = np.log1p(crsp["MthRet"].where(crsp["MthRet"] > -1))
crsp = crsp.dropna(subset=["lr"])
s = crsp.set_index(["PERMNO", "mi"])["lr"]

res = link.drop_duplicates(["cusip", "date"]).copy()
has = res["permno"].notna()
res["permno"] = res["permno"].astype("Int64")
total = np.zeros(len(res))
ok = has.to_numpy().copy()
pm = res["permno"].fillna(-1).astype("int64").to_numpy()
mi = res["mi"].to_numpy()
for k in range(1, 6):
    idx = pd.MultiIndex.from_arrays([pm, mi - k])
    v = s.reindex(idx).to_numpy()
    ok &= ~np.isnan(v)
    total += np.nan_to_num(v)
val = np.where(ok, np.expm1(total), np.nan)

out = pd.DataFrame({
    "cusip": res["cusip"].astype(str).to_numpy(),
    "date": (res["date"] + pd.offsets.MonthEnd(0)).astype("datetime64[ns]").to_numpy(),
    "value": val.astype("float64"),
})
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
