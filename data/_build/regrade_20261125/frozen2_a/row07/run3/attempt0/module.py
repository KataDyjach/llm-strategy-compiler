import pandas as pd
import numpy as np
import os

link = pd.read_parquet("/inputs/link.parquet", columns=["cusip", "date", "permno"])
link["cusip"] = link["cusip"].astype("string").str.strip().str.upper()
link["month"] = pd.to_datetime(link["date"]).dt.to_period("M")
link = link.drop_duplicates(["cusip", "month"], keep="first").reset_index(drop=True)

crsp = pd.read_parquet("/inputs/crsp_monthly.parquet",
                       columns=["PERMNO", "MthCalDt", "MthRet"])
crsp["month"] = pd.to_datetime(crsp["MthCalDt"]).dt.to_period("M")
crsp = crsp.dropna(subset=["MthRet"])
crsp = crsp.groupby(["PERMNO", "month"], as_index=False)["MthRet"].first()

# month index as integers for fast lookup
crsp["m"] = crsp["month"].astype(object).map(lambda p: p.year * 12 + p.month - 1).astype("int64")
link["m"] = link["month"].astype(object).map(lambda p: p.year * 12 + p.month - 1).astype("int64")

ret = crsp.set_index(["PERMNO", "m"])["MthRet"]

has_permno = link["permno"].notna()
base = link.loc[has_permno, ["permno", "m"]].copy()
base["permno"] = base["permno"].astype("int64")
gross = np.ones(len(base))
for k in range(1, 6):
    idx = pd.MultiIndex.from_arrays([base["permno"].values, base["m"].values - k])
    r = ret.reindex(idx).values
    gross = gross * (1.0 + r)  # NaN propagates if any month missing
mom = gross - 1.0

link["value"] = np.nan
link.loc[has_permno, "value"] = mom

link["date_out"] = link["month"].dt.to_timestamp(how="end").dt.normalize()
out = pd.DataFrame({
    "cusip": link["cusip"].astype(str),
    "date": link["date_out"].astype("datetime64[ns]"),
    "value": link["value"].astype("float64"),
})
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
