import pandas as pd, numpy as np
import os

link = pd.read_parquet("/inputs/link.parquet", columns=["cusip", "date", "permno"])
crsp = pd.read_parquet("/inputs/crsp_monthly.parquet", columns=["PERMNO", "MthCalDt", "MthRet"])

# monthly returns keyed by (permno, month index)
crsp["m"] = pd.to_datetime(crsp["MthCalDt"]).dt.to_period("M")
crsp["mi"] = crsp["m"].dt.year * 12 + crsp["m"].dt.month
r = crsp["MthRet"].astype(float)
r = r.where(r > -1.0 + 1e-12 if False else r >= -1.0)  # drop sentinel codes (e.g. -66, -99)
crsp["r"] = r
crsp = crsp.dropna(subset=["r"])
crsp = crsp.drop_duplicates(subset=["PERMNO", "mi"])
ret = crsp.set_index(["PERMNO", "mi"])["r"]

link = link.copy()
link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
d = pd.to_datetime(link["date"])
link["mi"] = d.dt.year * 12 + d.dt.month
link["date_out"] = (d.dt.to_period("M").dt.to_timestamp("M")).astype("datetime64[ns]")
link = link.drop_duplicates(subset=["cusip", "mi"])

has = link["permno"].notna()
pm = link["permno"].astype("Int64")
prod = np.ones(len(link))
ok = has.to_numpy().copy()
pv = pm.fillna(-1).astype("int64").to_numpy()
mi = link["mi"].to_numpy()
for k in range(1, 6):
    idx = pd.MultiIndex.from_arrays([pv, mi - k])
    v = ret.reindex(idx).to_numpy()
    ok &= ~np.isnan(v)
    prod = prod * (1.0 + np.nan_to_num(v))
val = np.where(ok, prod - 1.0, np.nan)

out = pd.DataFrame({"cusip": link["cusip"].to_numpy(),
                    "date": link["date_out"].to_numpy(),
                    "value": val.astype("float64")})
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
