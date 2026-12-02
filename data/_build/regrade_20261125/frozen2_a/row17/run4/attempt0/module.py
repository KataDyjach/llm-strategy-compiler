import numpy as np
import pandas as pd

INP = "/inputs/"

def month_ord(s):
    return s.dt.year * 12 + s.dt.month - 1

def load_q(fn):
    cols = ["GVKEY", "datadate", "fyearq", "fqtr", "rdq", "atq", "saleq"]
    return pd.read_parquet(INP + fn, columns=cols)

q = pd.concat([load_q("ccm_quarterly.parquet"), load_q("ccm_quarterly_d1.parquet")],
              ignore_index=True)
q = q.rename(columns={"GVKEY": "gvkey"})
q["dd"] = pd.to_datetime(q["datadate"], errors="coerce")
q["rd"] = pd.to_datetime(q["rdq"], errors="coerce")
q = q.dropna(subset=["dd", "fyearq", "fqtr"])
q["ddm"] = month_ord(q["dd"])
# usable month
rd_ok = q["rd"].notna() & (q["rd"] >= q["dd"])
q["um"] = np.where(rd_ok, month_ord(q["rd"].where(rd_ok, q["dd"])), q["ddm"] + 4)
q["um"] = q["um"].astype("int64")
q["ratio"] = np.where(q["atq"] > 0, q["saleq"] / q["atq"], np.nan)
q["valid"] = q["ratio"].notna().astype(int)
q["pos"] = q["fyearq"].astype("int64") * 4 + q["fqtr"].astype("int64") - 1

# dedupe by (gvkey, datadate): prefer valid, then latest usable month
q = q.sort_values(["gvkey", "ddm", "valid", "um"], ascending=[True, True, False, False])
q = q.drop_duplicates(["gvkey", "ddm"], keep="first")
# dedupe by (gvkey, pos): keep later datadate
q = q.sort_values(["gvkey", "pos", "ddm"]).drop_duplicates(["gvkey", "pos"], keep="last")

# rolling std per gvkey
vols = []
for g, d in q.groupby("gvkey", sort=False):
    p = d["pos"].values
    lo, hi = p.min(), p.max()
    arr = np.full(hi - lo + 1, np.nan)
    arr[p - lo] = d["ratio"].values
    sd = pd.Series(arr).rolling(80, min_periods=10).std().values
    vols.append(sd[p - lo])
q = q.sort_values(["gvkey", "pos"])
q["vol"] = np.concatenate([v for v in vols]) if False else np.nan
# reassemble in groupby order
order = []
res = []
for (g, d), v in zip(q.groupby("gvkey", sort=False), vols):
    pass
# simpler: recompute mapping via index
q = q.sort_values(["gvkey", "pos"])
vol_list = []
for g, d in q.groupby("gvkey", sort=True):
    p = d["pos"].values
    lo, hi = p.min(), p.max()
    arr = np.full(hi - lo + 1, np.nan)
    arr[p - lo] = d["ratio"].values
    sd = pd.Series(arr).rolling(80, min_periods=10).std().values
    vol_list.append(sd[p - lo])
q["vol"] = np.concatenate(vol_list)

# newest usable quarter: sort by usable month, running max of datadate
qq = q[["gvkey", "ddm", "um", "vol"]].copy()
qq = qq.sort_values(["gvkey", "um", "ddm"])
qq["cmax"] = qq.groupby("gvkey")["ddm"].cummax()
vol_map = qq.set_index(["gvkey", "ddm"])["vol"]
qq = qq[["gvkey", "um", "cmax"]]
# for ties on um last row has the cummax; merge_asof backward takes last
qq = qq.sort_values("um")

link = pd.read_parquet(INP + "link.parquet", columns=["cusip", "date", "gvkey"])
link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
link["date"] = pd.to_datetime(link["date"])
link["mo"] = month_ord(link["date"]).astype("int64")
link["gvkey"] = link["gvkey"].astype("Int64")
link["mend"] = (link["date"].dt.to_period("M").dt.to_timestamp("M")).astype("datetime64[ns]")
link = link.drop_duplicates(["cusip", "mo"], keep="first").reset_index(drop=True)

has = link["gvkey"].notna()
left = link.loc[has, ["gvkey", "mo"]].copy()
left["gvkey"] = left["gvkey"].astype("int64")
left["idx"] = left.index
left = left.sort_values("mo")
m = pd.merge_asof(left, qq.rename(columns={"um": "mo"}), on="mo", by="gvkey",
                  direction="backward", allow_exact_matches=True)
# need usable month of the selected quarter
um_map = q.set_index(["gvkey", "ddm"])["um"]
key = pd.MultiIndex.from_arrays([m["gvkey"], m["cmax"]])
ok = m["cmax"].notna()
m["val"] = np.nan
m["u_sel"] = np.nan
mk = pd.MultiIndex.from_arrays([m.loc[ok, "gvkey"], m.loc[ok, "cmax"].astype("int64")])
m.loc[ok, "u_sel"] = um_map.reindex(mk).values
m.loc[ok, "val"] = vol_map.reindex(mk).values
valid = ok & (m["mo"] < m["u_sel"] + 6)
m.loc[~valid, "val"] = np.nan

link["value"] = np.nan
link.loc[m["idx"].values, "value"] = m["val"].values

out = pd.DataFrame({
    "cusip": link["cusip"].astype(str),
    "date": link["mend"],
    "value": link["value"].astype("float64"),
})
import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
