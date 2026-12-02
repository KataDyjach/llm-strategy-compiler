import pandas as pd
import numpy as np
import os

link = pd.read_parquet("/inputs/link.parquet", columns=["cusip", "date", "permno"])
crsp = pd.read_parquet("/inputs/crsp_monthly.parquet", columns=["PERMNO", "MthCalDt", "MthRet"])

# monthly stock returns: one row per permno-month
crsp["per"] = pd.to_datetime(crsp["MthCalDt"]).dt.to_period("M")
crsp = crsp.dropna(subset=["MthRet"])
crsp = crsp.drop_duplicates(subset=["PERMNO", "per"])
crsp["ordn"] = crsp["per"].astype("int64")  # months since epoch (integer)
ret = crsp.set_index(["PERMNO", "ordn"])["MthRet"]
ret = ret[~ret.index.duplicated()]

link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
link["per"] = pd.to_datetime(link["date"]).dt.to_period("M")
link["ordn"] = link["per"].astype("int64")
link["permno"] = link["permno"].astype("Int64")

valid = link["permno"].notna()
pm = link["permno"].fillna(-1).astype("int64").to_numpy()
on = link["ordn"].to_numpy()

gross = np.ones(len(link))
ok = valid.to_numpy().copy()
for k in range(1, 6):
    idx = pd.MultiIndex.from_arrays([pm, on - k])
    r = ret.reindex(idx).to_numpy()
    ok &= ~np.isnan(r)
    gross *= (1.0 + np.nan_to_num(r))
val = np.where(ok, gross - 1.0, np.nan)

out = pd.DataFrame({
    "cusip": link["cusip"].to_numpy(),
    "date": (link["per"].dt.to_timestamp() + pd.offsets.MonthEnd(0)).to_numpy().astype("datetime64[ns]"),
    "value": val.astype("float64"),
})
out = out.drop_duplicates(subset=["cusip", "date"], keep="first")
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
