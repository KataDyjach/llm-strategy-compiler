import pandas as pd
import numpy as np
import os

link = pd.read_parquet("/inputs/link.parquet", columns=["cusip", "date", "permno"])
stk = pd.read_parquet("/inputs/crsp_monthly.parquet",
                      columns=["PERMNO", "MthCalDt", "MthRet"])

# stock: month number, keep first record per PERMNO-month in input order
dt = pd.to_datetime(stk["MthCalDt"])
stk["m"] = (dt.dt.year * 12 + dt.dt.month - 1).astype("int64")
stk = stk.drop_duplicates(subset=["PERMNO", "m"], keep="first")
key = stk["PERMNO"].astype("int64").values * 100000 + stk["m"].values
ret = pd.Series(stk["MthRet"].values.astype("float64"), index=key)

# link
link["cusip"] = link["cusip"].astype("string").str.strip().str.upper().astype(object)
d = pd.to_datetime(link["date"])
link["m"] = (d.dt.year * 12 + d.dt.month - 1).astype("int64")
link["me"] = d.dt.to_period("M").dt.to_timestamp("M").astype("datetime64[ns]")
link = link.drop_duplicates(subset=["cusip", "m"], keep="first").reset_index(drop=True)

has = link["permno"].notna().values
pn = link["permno"].fillna(0).astype("int64").values
m = link["m"].values.astype("int64")
base = pn * 100000

total = np.zeros(len(link))
ok = has.copy()
for k in range(1, 6):
    r = ret.reindex(base + (m - k)).values
    ok &= ~np.isnan(r)
    total += np.nan_to_num(r)
ok &= ret.index.isin(base + m) is None or pd.Index(base + m).isin(ret.index)
value = np.where(ok, total, np.nan)

out = pd.DataFrame({"cusip": link["cusip"].astype(object),
                    "date": link["me"],
                    "value": value.astype("float64")})
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
