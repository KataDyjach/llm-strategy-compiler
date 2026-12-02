import numpy as np
import pandas as pd

# ---------- Fama-French ----------
rows = []
with open("/inputs/ff_factors.csv", "r", errors="ignore") as f:
    lines = f.read().splitlines()
for ln in lines[5:]:
    s = ln.strip()
    if s.startswith("Annual"):
        break
    parts = [p.strip() for p in s.split(",")]
    if len(parts) < 5 or not parts[0].isdigit() or len(parts[0]) != 6:
        continue
    try:
        rows.append((parts[0], float(parts[1]), float(parts[2]), float(parts[3])))
    except ValueError:
        continue
ff = pd.DataFrame(rows, columns=["ym", "mkt", "smb", "hml"])
ff[["mkt", "smb", "hml"]] = ff[["mkt", "smb", "hml"]].replace([-99.99, -999], np.nan) / 100.0
ff["date"] = pd.to_datetime(ff["ym"], format="%Y%m") + pd.offsets.MonthEnd(0)
ff = ff.drop_duplicates("date", keep="last").set_index("date")[["mkt", "smb", "hml"]]

# ---------- DEF / TERM ----------
dt = pd.read_parquet("/inputs/supplied_def_term.parquet", columns=["date", "term", "def_"])
dt["date"] = pd.to_datetime(dt["date"]).astype("datetime64[ns]") + pd.offsets.MonthEnd(0)
dt = dt.drop_duplicates("date", keep="last").set_index("date")[["def_", "term"]]

# ---------- VIX ----------
vx = pd.read_csv("/inputs/vix_history.csv", usecols=["DATE", "CLOSE"])
vx["DATE"] = pd.to_datetime(vx["DATE"], format="%m/%d/%Y")
vx = vx.dropna(subset=["CLOSE"]).sort_values("DATE")
vx["me"] = vx["DATE"] + pd.offsets.MonthEnd(0)
vm = vx.groupby("me")["CLOSE"].last()
full = pd.date_range(vm.index.min(), vm.index.max(), freq="M")
vm = vm.reindex(full)
vchg = (vm - vm.shift(1)) / 100.0
vdf = pd.DataFrame({"vix": vchg})
vdf["vixlag"] = vdf["vix"].shift(1)

# ---------- panel ----------
p = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "ret_vw"])
p["cusip"] = p["cusip"].astype(str).str.strip().str.upper()
p["date"] = pd.to_datetime(p["date"]).astype("datetime64[ns]") + pd.offsets.MonthEnd(0)
p["ret_vw"] = p["ret_vw"].astype("float64")
p = p.drop_duplicates(["cusip", "date"], keep="last").reset_index(drop=True)

months = pd.date_range(p["date"].min(), p["date"].max(), freq="M")
T = len(months)
X = pd.DataFrame(index=months)
X = X.join(ff).join(dt).join(vdf)
Xm = X[["mkt", "smb", "hml", "def_", "term", "vix", "vixlag"]].to_numpy(float)
valid_x = np.isfinite(Xm).all(axis=1)
Xf = np.column_stack([np.ones(T), np.where(valid_x[:, None], Xm, 0.0)])
Xf[~valid_x] = 0.0

codes, uniq = pd.factorize(p["cusip"])
midx = months.get_indexer(p["date"])
nb = len(uniq)
R = np.full((nb, T), np.nan)
R[codes, midx] = p["ret_vw"].to_numpy()

vals = np.full(len(p), np.nan)
outer_all = (Xf[:, :, None] * Xf[:, None, :]).reshape(T, 64)
vx_ok = valid_x.astype(float)

W = 60
for t in range(T):
    sel = np.where(midx == t)[0]
    if len(sel) == 0:
        continue
    lo = max(0, t - W + 1)
    b = codes[sel]
    Rw = R[b, lo:t + 1]
    m = np.isfinite(Rw) & valid_x[lo:t + 1][None, :]
    n = m.sum(axis=1)
    ok = n >= 12
    if not ok.any():
        continue
    Rw = np.where(m, Rw, 0.0)[ok]
    mf = m[ok].astype(float)
    XtX = (mf @ outer_all[lo:t + 1]).reshape(-1, 8, 8)
    Xty = Rw @ Xf[lo:t + 1]
    pin = np.linalg.pinv(XtX, hermitian=True)
    beta = np.einsum("bij,bj->bi", pin, Xty)
    res = beta[:, 6] + beta[:, 7]
    tmp = np.full(len(sel), np.nan)
    tmp[ok] = res
    vals[sel] = tmp

out = pd.DataFrame({"cusip": p["cusip"].astype(str), "date": p["date"].astype("datetime64[ns]"),
                    "value": vals.astype("float64")})
import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
