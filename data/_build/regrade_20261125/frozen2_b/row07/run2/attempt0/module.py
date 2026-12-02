import pandas as pd
import numpy as np
import os

link = pd.read_parquet("/inputs/link.parquet", columns=["cusip", "date", "permno"])
crsp = pd.read_parquet("/inputs/crsp_monthly.parquet",
                       columns=["PERMNO", "MthCalDt", "MthRet"])

# month index for stock records
crsp["m"] = (pd.to_datetime(crsp["MthCalDt"]).dt.year * 12
             + pd.to_datetime(crsp["MthCalDt"]).dt.month - 1)
# keep the first record per PERMNO-month in input order
crsp = crsp.drop_duplicates(subset=["PERMNO", "m"], keep="first")

ret = crsp.set_index(["PERMNO", "m"])["MthRet"]

link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
link = link[link["permno"].notna()].copy()
link["permno"] = link["permno"].astype("int64")
link["m"] = link["date"].dt.year * 12 + link["date"].dt.month - 1

# observation at t required
idx_t = pd.MultiIndex.from_arrays([link["permno"].values, link["m"].values])
present = idx_t.isin(ret.index)

total = np.zeros(len(link))
ok = np.ones(len(link), dtype=bool)
for k in range(1, 6):
    idx = pd.MultiIndex.from_arrays([link["permno"].values, (link["m"] - k).values])
    v = ret.reindex(idx).to_numpy(dtype=float)
    ok &= ~np.isnan(v)
    total += np.nan_to_num(v)

val = np.where(ok & present, total, np.nan)
out = pd.DataFrame({
    "cusip": link["cusip"].values,
    "date": (link["date"].dt.to_period("M").dt.to_timestamp("M")).values.astype("datetime64[ns]"),
    "value": val.astype("float64"),
})
out = out.drop_duplicates(subset=["cusip", "date"], keep="first")
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
