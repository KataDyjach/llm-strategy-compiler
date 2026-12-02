import pandas as pd
import numpy as np

link = pd.read_parquet("/inputs/link.parquet", columns=["cusip", "date", "permno"])
crsp = pd.read_parquet("/inputs/crsp_monthly.parquet",
                       columns=["PERMNO", "MthCalDt", "MthRet"])

# stock: first record per permno-month in input order
crsp["m"] = pd.to_datetime(crsp["MthCalDt"]).dt.to_period("M").astype("int64")
crsp = crsp.drop_duplicates(["PERMNO", "m"], keep="first")
crsp = crsp.rename(columns={"PERMNO": "permno"})
crsp["permno"] = crsp["permno"].astype("int64")

link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
link["date"] = pd.to_datetime(link["date"])
link["m"] = link["date"].dt.to_period("M").astype("int64")
link["permno"] = link["permno"].astype("Int64")

out = link[["cusip", "date", "m", "permno"]].copy()
out = out.drop_duplicates(["cusip", "m"], keep="first").reset_index(drop=True)
valid = out["permno"].notna()
out["pn"] = out["permno"].fillna(-1).astype("int64")

# observation at t
cur = crsp[["permno", "m"]].copy()
cur["has_t"] = True
out = out.merge(cur.rename(columns={"permno": "pn"}), on=["pn", "m"], how="left")
has_t = out["has_t"].fillna(False).astype(bool).values

total = np.zeros(len(out))
ok = np.ones(len(out), dtype=bool)
for k in range(1, 6):
    r = crsp[["permno", "m", "MthRet"]].copy()
    r["m"] = r["m"] + k
    r = r.rename(columns={"permno": "pn", "MthRet": "r"})
    tmp = out[["pn", "m"]].merge(r, on=["pn", "m"], how="left")
    v = tmp["r"].values
    ok &= ~np.isnan(v)
    total += np.where(np.isnan(v), 0.0, v)

val = np.where(ok & has_t & valid.values, total, np.nan)
res = pd.DataFrame({
    "cusip": out["cusip"].astype(str),
    "date": (out["date"].dt.to_period("M").dt.to_timestamp("M")).astype("datetime64[ns]"),
    "value": val.astype("float64"),
})
import os
os.makedirs("/output", exist_ok=True)
res.to_parquet("/output/result.parquet", index=False)
