import pandas as pd, numpy as np
import os

link = pd.read_parquet("/inputs/link.parquet", columns=["cusip", "date", "permno"])
crsp = pd.read_parquet("/inputs/crsp_monthly.parquet", columns=["PERMNO", "MthCalDt", "MthRet"])

link["cusip"] = link["cusip"].astype("string").str.strip().str.upper()
link = link.dropna(subset=["permno"]).copy()
link["permno"] = link["permno"].astype("int64")
d = pd.to_datetime(link["date"]).astype("datetime64[ns]")
link["mi"] = (d.dt.year * 12 + d.dt.month - 1).astype("int64")
link["date_out"] = (d.dt.to_period("M").dt.to_timestamp("M")).astype("datetime64[ns]")
link = link.drop_duplicates(subset=["cusip", "mi"], keep="first")

cd = pd.to_datetime(crsp["MthCalDt"])
crsp["mi"] = (cd.dt.year * 12 + cd.dt.month - 1).astype("int64")
crsp = crsp.rename(columns={"PERMNO": "permno"})
crsp = crsp[["permno", "mi", "MthRet"]]
# dedupe: prefer non-missing return
crsp = crsp.sort_values(["permno", "mi", "MthRet"]).drop_duplicates(["permno", "mi"], keep="first")
ret = crsp.set_index(["permno", "mi"])["MthRet"]

prod = np.ones(len(link))
for k in range(1, 6):
    idx = pd.MultiIndex.from_arrays([link["permno"].values, (link["mi"] - k).values])
    r = ret.reindex(idx).to_numpy(dtype="float64")
    prod = prod * (1.0 + r)  # NaN propagates if any month missing
val = prod - 1.0

out = pd.DataFrame({
    "cusip": link["cusip"].astype(str).values,
    "date": link["date_out"].values,
    "value": val.astype("float64"),
})
out["value"] = out["value"].replace([np.inf, -np.inf], np.nan)
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
