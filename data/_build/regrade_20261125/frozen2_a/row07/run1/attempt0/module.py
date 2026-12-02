import pandas as pd, numpy as np

link = pd.read_parquet("/inputs/link.parquet", columns=["cusip", "date", "permno"])
link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
link["date"] = pd.to_datetime(link["date"]).astype("datetime64[ns]")
link["m"] = link["date"].dt.year * 12 + link["date"].dt.month - 1

crsp = pd.read_parquet("/inputs/crsp_monthly.parquet",
                       columns=["PERMNO", "MthCalDt", "MthRet"])
d = pd.to_datetime(crsp["MthCalDt"])
crsp["m"] = d.dt.year * 12 + d.dt.month - 1
crsp = crsp.dropna(subset=["MthRet"])
crsp = crsp.drop_duplicates(["PERMNO", "m"])
ret = crsp.set_index(["PERMNO", "m"])["MthRet"]
lr = np.log1p(ret.clip(lower=-0.999999))
lr = lr.rename("lr")

pm = link["permno"]
ok = pm.notna()
res = np.zeros(len(link))
cnt = np.zeros(len(link), dtype=int)
pm_arr = pm.astype("Int64").to_numpy(dtype="float64", na_value=np.nan)
for k in range(1, 6):
    idx = pd.MultiIndex.from_arrays([pm_arr, (link["m"] - k).to_numpy()])
    # use reindex on int-valued keys; NaN permno -> not found
    keys = pd.DataFrame({"PERMNO": pm_arr, "m": (link["m"] - k).to_numpy()})
    tmp = keys.merge(lr.reset_index().assign(PERMNO=lambda x: x["PERMNO"].astype(float)),
                     on=["PERMNO", "m"], how="left")
    v = tmp["lr"].to_numpy()
    good = ~np.isnan(v)
    res[good] += v[good]
    cnt += good

val = np.where((cnt == 5) & ok.to_numpy(), np.expm1(res), np.nan)
out = pd.DataFrame({
    "cusip": link["cusip"].values,
    "date": (link["date"] + pd.offsets.MonthEnd(0)).values.astype("datetime64[ns]"),
    "value": val.astype("float64"),
})
out = out.drop_duplicates(["cusip", "date"])
import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
