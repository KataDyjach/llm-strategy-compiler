import pandas as pd
import numpy as np
import os

link = pd.read_parquet("/inputs/link.parquet", columns=["cusip", "date", "permno"])
stk = pd.read_parquet("/inputs/crsp_monthly.parquet",
                      columns=["PERMNO", "MthCalDt", "MthRet", "source_file"])

# stock: first record per PERMNO-month in input order (main extract before supplements)
stk["_ord"] = np.arange(len(stk))
sf = stk["source_file"].astype(str).str.lower()
stk["_pri"] = np.where(sf.str.contains("main"), 0, 1)
stk = stk.sort_values(["_pri", "_ord"], kind="mergesort")
d = pd.to_datetime(stk["MthCalDt"])
stk["mi"] = (d.dt.year * 12 + d.dt.month - 1).astype("int64")
stk = stk.drop_duplicates(["PERMNO", "mi"], keep="first")
stk = stk[["PERMNO", "mi", "MthRet"]].rename(columns={"PERMNO": "permno"})
stk["permno"] = stk["permno"].astype("int64")

link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
ld = pd.to_datetime(link["date"])
link["mi"] = (ld.dt.year * 12 + ld.dt.month - 1).astype("int64")
link = link.drop_duplicates(["cusip", "mi"], keep="first").reset_index(drop=True)

has = link["permno"].notna()
base = pd.DataFrame({"permno": link["permno"].astype("Int64"), "mi": link["mi"]})
valid = base["permno"].notna().to_numpy()
pn = base["permno"].fillna(-1).astype("int64").to_numpy()
mi = base["mi"].to_numpy()

key_df = stk.set_index(["permno", "mi"])["MthRet"]

def lookup(shift):
    idx = pd.MultiIndex.from_arrays([pn, mi + shift])
    return key_df.reindex(idx).to_numpy(), idx

# observation at t
idx0 = pd.MultiIndex.from_arrays([pn, mi])
present = idx0.isin(key_df.index)

total = np.zeros(len(link))
cnt = np.zeros(len(link), dtype=int)
for k in range(1, 6):
    v, _ = lookup(-k)
    ok = ~np.isnan(v)
    total += np.where(ok, v, 0.0)
    cnt += ok

good = valid & present & (cnt == 5)
value = np.where(good, total, np.nan)

yr = link["mi"] // 12
mo = link["mi"] % 12 + 1
date = (pd.to_datetime({"year": yr, "month": mo, "day": 1}) + pd.offsets.MonthEnd(0))

out = pd.DataFrame({"cusip": link["cusip"].astype(str),
                    "date": date.astype("datetime64[ns]"),
                    "value": value.astype("float64")})
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
