import pandas as pd
import numpy as np
import os

link = pd.read_parquet("/inputs/link.parquet", columns=["cusip", "date", "permno"])
stk = pd.read_parquet("/inputs/crsp_monthly.parquet", columns=["PERMNO", "MthCalDt", "MthRet"])

# stock: month index, first record per permno-month in input order
d = pd.to_datetime(stk["MthCalDt"])
stk = pd.DataFrame({
    "permno": stk["PERMNO"].astype("int64").values,
    "m": (d.dt.year * 12 + d.dt.month - 1).values.astype("int64"),
    "ret": stk["MthRet"].astype(float).values,
})
stk = stk.drop_duplicates(["permno", "m"], keep="first")

link = link.copy()
link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
ld = pd.to_datetime(link["date"])
link["m"] = (ld.dt.year * 12 + ld.dt.month - 1).astype("int64")
link["date_out"] = (ld.dt.to_period("M").dt.to_timestamp("M")).astype("datetime64[ns]")
link = link.drop_duplicates(["cusip", "m"], keep="first").reset_index(drop=True)

has_link = link["permno"].notna()
base = link[["cusip", "date_out", "m"]].copy()
base["permno"] = link["permno"].astype("Int64")
base = base.reset_index(drop=True)

idx = pd.MultiIndex.from_frame(stk[["permno", "m"]])
ret_s = pd.Series(stk["ret"].values, index=idx)

pm = base["permno"].fillna(-1).astype("int64").values
mm = base["m"].values
valid = has_link.values

def lookup(shift):
    keys = pd.MultiIndex.from_arrays([pm, mm + shift])
    return ret_s.reindex(keys).values

total = np.zeros(len(base))
for k in range(1, 6):
    total = total + lookup(-k)  # NaN propagates -> require all five
present_t = pd.Series(1.0, index=idx).reindex(pd.MultiIndex.from_arrays([pm, mm])).notna().values

val = np.where(valid & present_t, total, np.nan)

out = pd.DataFrame({
    "cusip": base["cusip"].astype(str).values,
    "date": base["date_out"].values,
    "value": val.astype("float64"),
})
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
