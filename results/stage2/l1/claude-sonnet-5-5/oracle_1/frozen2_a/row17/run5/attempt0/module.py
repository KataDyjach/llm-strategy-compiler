import numpy as np
import pandas as pd

IN = "/inputs/"

# ---------- bond-month keys with linked gvkey ----------
link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
link["date"] = pd.to_datetime(link["date"]).astype("datetime64[ns]")
link["mper"] = link["date"].dt.to_period("M")
link["mord"] = (link["date"].dt.year * 12 + link["date"].dt.month).astype("int64")
link["date_out"] = (link["mper"].dt.to_timestamp(how="end").dt.normalize()).astype("datetime64[ns]")
link = link.drop_duplicates(["cusip", "mord"], keep="first").reset_index(drop=True)

# ---------- quarterly data ----------
cols_main = ["GVKEY", "datadate", "fyearq", "fqtr", "rdq", "atq", "saleq"]
q1 = pd.read_parquet(IN + "ccm_quarterly.parquet", columns=cols_main)
q2 = pd.read_parquet(IN + "ccm_quarterly_d1.parquet", columns=cols_main)
q = pd.concat([q1, q2], ignore_index=True)
q["datadate"] = pd.to_datetime(q["datadate"]).astype("datetime64[ns]")
q["rdq"] = pd.to_datetime(q["rdq"], errors="coerce").astype("datetime64[ns]")
# resolve duplicate rows: first non-missing value per field
q = q.sort_values(["GVKEY", "datadate"], kind="mergesort")
q = q.groupby(["GVKEY", "datadate"], as_index=False).first()

# restrict to gvkeys present in the link
gv_set = set(link["gvkey"].dropna().astype("int64").unique())
q = q[q["GVKEY"].isin(gv_set)].copy()

q["pos"] = q["fyearq"].astype("int64") * 4 + q["fqtr"].astype("int64")
q = q.sort_values(["GVKEY", "pos", "datadate"], kind="mergesort")
q = q.drop_duplicates(["GVKEY", "pos"], keep="last")

at = q["atq"].where(q["atq"] > 0)
q["ratio"] = q["saleq"] / at

# usable date
dd = q["datadate"]
fallback = (dd.dt.to_period("M") + 4).dt.to_timestamp(how="end").dt.normalize()
ok = q["rdq"].notna() & (q["rdq"] >= dd)
usable = q["rdq"].where(ok, fallback)
q["m0"] = (usable.dt.year * 12 + usable.dt.month).astype("int64")

# rolling std over 80 fiscal-quarter positions, min 10 observations
vols = []
for g, d in q.groupby("GVKEY", sort=False):
    d = d.sort_values("pos")
    pos = d["pos"].to_numpy()
    full = np.full(pos.max() - pos.min() + 1, np.nan)
    full[pos - pos.min()] = d["ratio"].to_numpy()
    rs = pd.Series(full).rolling(80, min_periods=10).std().to_numpy()
    vols.append(rs[pos - pos.min()])
q = q.sort_values(["GVKEY", "pos"], kind="mergesort")
# groupby order with sort=False follows first appearance; rebuild consistently
order = []
for g, d in q.groupby("GVKEY", sort=False):
    order.append(d.index.to_numpy())
q["vol"] = np.nan
if order:
    idx = np.concatenate(order)
    # re-run in the same sorted order to align
    vols = []
    for g, d in q.groupby("GVKEY", sort=False):
        d = d.sort_values("pos")
        pos = d["pos"].to_numpy()
        full = np.full(pos.max() - pos.min() + 1, np.nan)
        full[pos - pos.min()] = d["ratio"].to_numpy()
        rs = pd.Series(full).rolling(80, min_periods=10).std().to_numpy()
        vols.append(pd.Series(rs[pos - pos.min()], index=d.index))
    q["vol"] = pd.concat(vols).reindex(q.index)

q["dd_i"] = q["datadate"].astype("int64")
q = q[["GVKEY", "dd_i", "m0", "vol"]]

# ---------- map gvkey-month -> newest usable quarter ----------
gm = link.loc[link["gvkey"].notna(), ["gvkey", "mord"]].copy()
gm["gvkey"] = gm["gvkey"].astype("int64")
gm = gm.drop_duplicates().sort_values("mord", kind="mergesort")

qs = q.sort_values(["m0", "dd_i"], kind="mergesort").copy()
qs["cummax_dd"] = qs.groupby("GVKEY")["dd_i"].cummax()
qs = qs.rename(columns={"GVKEY": "gvkey"})
m = pd.merge_asof(gm, qs[["gvkey", "m0", "cummax_dd"]].sort_values("m0", kind="mergesort"),
                  left_on="mord", right_on="m0", by="gvkey", direction="backward")
m = m.drop(columns=["m0"])
qinfo = q.rename(columns={"GVKEY": "gvkey", "dd_i": "cummax_dd", "m0": "m0_sel", "vol": "vol_sel"})
m = m.merge(qinfo, on=["gvkey", "cummax_dd"], how="left")
valid = m["m0_sel"].notna() & (m["mord"] >= m["m0_sel"]) & (m["mord"] <= m["m0_sel"] + 5)
m["value"] = np.where(valid, m["vol_sel"], np.nan)
m = m[["gvkey", "mord", "value"]]

res = link[["cusip", "date_out", "gvkey", "mord"]].copy()
res["gvkey"] = res["gvkey"].astype("Int64")
m["gvkey"] = m["gvkey"].astype("Int64")
res = res.merge(m, on=["gvkey", "mord"], how="left")
out = pd.DataFrame({
    "cusip": res["cusip"].astype(str),
    "date": pd.to_datetime(res["date_out"]).astype("datetime64[ns]"),
    "value": res["value"].astype("float64"),
})
import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
