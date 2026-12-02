import re
import numpy as np
import pandas as pd

IN = "/inputs/"


def midx(dt):
    dt = pd.DatetimeIndex(dt)
    return (dt.year * 12 + dt.month - 1).astype(np.int64)


# ---------- Fama-French ----------
rows = []
with open(IN + "ff_factors.csv", "r", errors="ignore") as f:
    for line in f:
        s = line.strip()
        if s.lower().startswith("annual"):
            break
        parts = [p.strip() for p in s.split(",")]
        if len(parts) >= 4 and re.fullmatch(r"\d{6}", parts[0]):
            try:
                rows.append((int(parts[0]), float(parts[1]), float(parts[2]), float(parts[3])))
            except ValueError:
                pass
ff = pd.DataFrame(rows, columns=["ym", "mkt", "smb", "hml"])
ff["m"] = (ff.ym // 100) * 12 + (ff.ym % 100) - 1
for c in ["mkt", "smb", "hml"]:
    ff[c] = ff[c] / 100.0
ff = ff[["m", "mkt", "smb", "hml"]].drop_duplicates("m").set_index("m")

# ---------- DEF / TERM ----------
dt = pd.read_parquet(IN + "supplied_def_term.parquet", columns=["date", "term", "def_"])
dt["m"] = midx(dt["date"])
dt = dt[["m", "def_", "term"]].drop_duplicates("m", keep="last").set_index("m")

# ---------- VIX ----------
vx = pd.read_csv(IN + "vix_history.csv", usecols=["DATE", "CLOSE"])
vx["d"] = pd.to_datetime(vx["DATE"], format="%m/%d/%Y")
vx = vx.dropna(subset=["CLOSE"]).sort_values("d")
vx["m"] = midx(vx["d"])
vm = vx.groupby("m")["CLOSE"].last()
prev = vm.copy()
prev.index = prev.index + 1  # value of month m-1 placed at m
v0 = (vm - prev.reindex(vm.index)) / 100.0
v0 = v0.rename("vix")
vlag = v0.copy()
vlag.index = vlag.index + 1
vlag = vlag.rename("vixl")

fac = ff.join(dt, how="outer").join(v0, how="outer").join(vlag, how="outer")
fac = fac[["mkt", "smb", "hml", "def_", "term", "vix", "vixl"]]
fac = fac.sort_index()

# ---------- Panel ----------
p = pd.read_parquet(IN + "panel.parquet", columns=["cusip", "date", "ret_vw"])
p["cusip"] = p["cusip"].astype(object).astype(str).str.strip().str.upper()
p["ret"] = p["ret_vw"].astype("float64")
p["m"] = midx(p["date"])
p = p.drop(columns=["ret_vw"])
p = p.sort_values(["cusip", "m"]).drop_duplicates(["cusip", "m"], keep="last").reset_index(drop=True)
codes, uniq = pd.factorize(p["cusip"])
p["b"] = codes.astype(np.int64)

mmin = int(p["m"].min()) - 80
fac = fac.reindex(np.arange(mmin, int(p["m"].max()) + 1))
F = fac.values[(p["m"].values - mmin)]  # n x 7
n = len(p)
y = p["ret"].values
ok = np.isfinite(y) & np.all(np.isfinite(F), axis=1)

X = np.empty((n, 8))
X[:, 0] = 1.0
X[:, 1:] = F
X[~ok] = 0.0
yy = np.where(ok, y, 0.0)

iu = np.triu_indices(8)
b = p["b"].values
mm = p["m"].values
key = b * 100000 + (mm - mmin)

# chunks aligned to bond boundaries
CH = 150000
starts_b = np.flatnonzero(np.r_[True, b[1:] != b[:-1]])
bounds = [0]
for s in starts_b:
    if s - bounds[-1] >= CH:
        bounds.append(s)
bounds.append(n)

val = np.full(n, np.nan)
for lo, hi in zip(bounds[:-1], bounds[1:]):
    if hi <= lo:
        continue
    Xc = X[lo:hi]
    yc = yy[lo:hi]
    kc = key[lo:hi]
    k = hi - lo
    st = np.searchsorted(kc, kc - 59, side="left")
    en = np.arange(k) + 1
    cols = []
    for (i, j) in zip(*iu):
        cols.append(Xc[:, i] * Xc[:, j])
    for i in range(8):
        cols.append(Xc[:, i] * yc)
    cols.append(okc := ok[lo:hi].astype(float))
    S = np.empty((k, len(cols)))
    for c, col in enumerate(cols):
        cs = np.concatenate([[0.0], np.cumsum(col)])
        S[:, c] = cs[en] - cs[st]
    cnt = S[:, -1]
    good = np.flatnonzero(cnt >= 12 - 0.5)
    if len(good) == 0:
        continue
    A = np.zeros((len(good), 8, 8))
    A[:, iu[0], iu[1]] = S[good, :36]
    A[:, iu[1], iu[0]] = S[good, :36]
    r = S[good, 36:44]
    pinv = np.linalg.pinv(A)
    beta = np.einsum("kij,kj->ki", pinv, r)
    val[lo + good] = beta[:, 6] + beta[:, 7]

out = pd.DataFrame({
    "cusip": p["cusip"].astype(str).values,
    "date": (pd.to_datetime((mm // 12).astype(str) + "-" + (mm % 12 + 1).astype(str) + "-01")
             + pd.offsets.MonthEnd(0)).astype("datetime64[ns]"),
    "value": val.astype("float64"),
})
import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
