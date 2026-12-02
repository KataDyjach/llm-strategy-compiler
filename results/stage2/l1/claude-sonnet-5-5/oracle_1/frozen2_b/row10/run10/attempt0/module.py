import numpy as np
import pandas as pd

link = pd.read_parquet("/inputs/link.parquet", columns=["cusip", "date", "permno"])
link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
link["date"] = pd.to_datetime(link["date"]).astype("datetime64[ns]")
link["me"] = (link["date"] + pd.offsets.MonthEnd(0)).astype("datetime64[ns]")
link["ym"] = link["me"].dt.year * 12 + link["me"].dt.month
link = link.drop_duplicates(["cusip", "me"], keep="first").reset_index(drop=True)

# monthly observation existence
mon = pd.read_parquet("/inputs/crsp_monthly.parquet", columns=["PERMNO", "MthCalDt"])
md = pd.to_datetime(mon["MthCalDt"], errors="coerce")
mon = pd.DataFrame({"permno": mon["PERMNO"].astype("int64"),
                    "ym": md.dt.year * 12 + md.dt.month}).dropna()
mon["ym"] = mon["ym"].astype("int64")
mon = mon.drop_duplicates()
mon["has_m"] = True

# daily
idx = pd.read_parquet("/inputs/crsp_index_daily.parquet", columns=["dlycaldt", "vwretd"])
idx["d"] = pd.to_datetime(idx["dlycaldt"])
idx = idx.dropna(subset=["d"]).drop_duplicates("d", keep="first")[["d", "vwretd"]]

dly = pd.read_parquet("/inputs/crsp_daily.parquet", columns=["PERMNO", "DlyCalDt", "DlyRet"])
dly["d"] = pd.to_datetime(dly["DlyCalDt"])
dly = dly.drop(columns="DlyCalDt").merge(idx, on="d", how="left")
dly["diff"] = dly["DlyRet"] - dly["vwretd"]
dly = dly.dropna(subset=["diff", "d"])
dly = dly.drop_duplicates(["PERMNO", "d"], keep="first")
dly = dly.sort_values(["PERMNO", "d"], kind="stable")
dly_perm = dly["PERMNO"].to_numpy()
dly_day = dly["d"].values.astype("datetime64[D]").astype(np.int64)
dly_diff = dly["diff"].to_numpy(dtype=float)
del dly, idx

# queries: unique (permno, month end) with monthly obs
q = link.dropna(subset=["permno"])[["permno", "me", "ym"]].copy()
q["permno"] = q["permno"].astype("int64")
q = q.drop_duplicates()
q = q.merge(mon, on=["permno", "ym"], how="inner")
q["mday"] = q["me"].values.astype("datetime64[D]").astype(np.int64)

# group boundaries in daily
uperm, starts = np.unique(dly_perm, return_index=True)
ends = np.append(starts[1:], len(dly_perm))
bounds = {p: (s, e) for p, s, e in zip(uperm, starts, ends)}

q = q.sort_values("permno")
qp = q["permno"].to_numpy()
qm = q["mday"].to_numpy()
vals = np.full(len(q), np.nan)

qu, qs = np.unique(qp, return_index=True)
qe = np.append(qs[1:], len(qp))
for p, a, b in zip(qu, qs, qe):
    if p not in bounds:
        continue
    s, e = bounds[p]
    days = dly_day[s:e]
    x = dly_diff[s:e]
    x = x - x.mean()
    c1 = np.concatenate([[0.0], np.cumsum(x)])
    c2 = np.concatenate([[0.0], np.cumsum(x * x)])
    M = qm[a:b]
    ie = np.searchsorted(days, M, side="left") - 1  # last day < M
    ok = ie >= 0
    ie_c = np.where(ok, ie, 0)
    wend = days[ie_c]
    ok &= (M - 1 - wend) <= 10
    st = np.searchsorted(days, wend - 180, side="right")  # days > wend-180
    n = ie_c - st + 1
    ok &= n >= 2
    n_s = np.where(ok, n, 2)
    s1 = c1[ie_c + 1] - c1[st]
    s2 = c2[ie_c + 1] - c2[st]
    var = (s2 - s1 * s1 / n_s) / (n_s - 1)
    var = np.maximum(var, 0.0)
    v = np.sqrt(252.0) * np.sqrt(var)
    v[~ok] = np.nan
    vals[a:b] = v

q["value"] = vals
out = link[["cusip", "me", "ym", "permno"]].merge(
    q[["permno", "me", "value"]], on=["permno", "me"], how="left")
out = out.rename(columns={"me": "date"})[["cusip", "date", "value"]]
out["value"] = out["value"].astype("float64")
out["date"] = out["date"].astype("datetime64[ns]")

import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
