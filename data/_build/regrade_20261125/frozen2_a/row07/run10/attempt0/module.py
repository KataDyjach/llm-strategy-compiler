import pandas as pd
import numpy as np
import os

link = pd.read_parquet("/inputs/link.parquet", columns=["cusip", "date", "permno"])
crsp = pd.read_parquet("/inputs/crsp_monthly.parquet", columns=["PERMNO", "MthCalDt", "MthRet"])

# monthly return table: one row per permno-month
crsp["m"] = pd.to_datetime(crsp["MthCalDt"]).dt.to_period("M").astype("int64")
crsp = crsp.dropna(subset=["MthRet"])
crsp = crsp.groupby(["PERMNO", "m"], as_index=False)["MthRet"].first()
ret = crsp.set_index(["PERMNO", "m"])["MthRet"]

link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
link["date"] = pd.to_datetime(link["date"])
link["m"] = link["date"].dt.to_period("M").astype("int64")
link = link.drop_duplicates(["cusip", "m"], keep="last").reset_index(drop=True)

valid = link["permno"].notna()
pm = link["permno"].astype("float64").values
gross = np.ones(len(link))
ok = valid.values.copy()
for k in range(1, 6):
    idx = pd.MultiIndex.from_arrays([
        np.where(valid.values, pm, -1).astype("int64"),
        (link["m"].values - k).astype("int64"),
    ])
    r = ret.reindex(idx).values
    ok &= ~np.isnan(r)
    gross *= (1.0 + np.nan_to_num(r))
value = np.where(ok, gross - 1.0, np.nan)

out = pd.DataFrame({
    "cusip": link["cusip"].astype(str),
    "date": (link["date"].dt.to_period("M").dt.to_timestamp("M")).astype("datetime64[ns]"),
    "value": value.astype("float64"),
})
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
