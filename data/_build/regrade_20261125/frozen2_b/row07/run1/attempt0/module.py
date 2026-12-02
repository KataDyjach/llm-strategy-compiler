import os
import numpy as np
import pandas as pd

link = pd.read_parquet("/inputs/link.parquet", columns=["cusip", "date", "permno"])
stk = pd.read_parquet("/inputs/crsp_monthly.parquet",
                      columns=["PERMNO", "MthCalDt", "MthRet"])

# stock: month index, first record per permno-month in input order
dt = pd.to_datetime(stk["MthCalDt"], errors="coerce")
stk["mi"] = (dt.dt.year * 12 + dt.dt.month - 1)
stk = stk.dropna(subset=["mi"])
stk["mi"] = stk["mi"].astype("int64")
stk = stk.drop_duplicates(subset=["PERMNO", "mi"], keep="first")
stk = stk.set_index(["PERMNO", "mi"])["MthRet"]

# link
link["cusip_n"] = link["cusip"].astype(str).str.strip().str.upper()
ld = pd.to_datetime(link["date"])
link["mi"] = (ld.dt.year * 12 + ld.dt.month - 1).astype("int64")
link["date_out"] = (ld.dt.to_period("M").dt.to_timestamp("M")).astype("datetime64[ns]")
link = link.drop_duplicates(subset=["cusip_n", "mi"], keep="first").reset_index(drop=True)

has_p = link["permno"].notna()
perm = link["permno"].fillna(-1).astype("int64").to_numpy()
mi = link["mi"].to_numpy()

def lookup(offset):
    idx = pd.MultiIndex.from_arrays([perm, mi + offset])
    return stk.reindex(idx).to_numpy(dtype="float64")

# observation at t (row exists)
exists = stk.index.isin(pd.MultiIndex.from_arrays([perm, mi]))
exists = pd.MultiIndex.from_arrays([perm, mi]).isin(stk.index)

tot = np.zeros(len(link))
for k in range(1, 6):
    tot = tot + lookup(-k)  # NaN propagates if any missing
val = np.where(has_p.to_numpy() & exists, tot, np.nan)

out = pd.DataFrame({"cusip": link["cusip"].astype(str),
                    "date": link["date_out"],
                    "value": val.astype("float64")})
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
