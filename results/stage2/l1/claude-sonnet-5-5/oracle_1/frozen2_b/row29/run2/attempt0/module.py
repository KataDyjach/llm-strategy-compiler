import numpy as np
import pandas as pd

INP = "/inputs/"


def midx(dt):
    dt = pd.DatetimeIndex(dt)
    return (dt.year * 12 + dt.month - 1).to_numpy().astype(np.int64)


def read_ff():
    rows = []
    with open(INP + "ff_factors.csv", "r") as f:
        lines = f.read().splitlines()
    for ln in lines[5:]:
        parts = [p.strip() for p in ln.split(",")]
        if len(parts) < 4 or not (parts[0].isdigit() and len(parts[0]) == 6):
            if rows:
                break
            continue
        try:
            rows.append([int(parts[0])] + [float(x) for x in parts[1:4]])
        except ValueError:
            break
    d = pd.DataFrame(rows, columns=["key", "mkt", "smb", "hml"])
    d["m"] = (d.key // 100) * 12 + (d.key % 100) - 1
    for c in ["mkt", "smb", "hml"]:
        d[c] = d[c] / 100.0
    return d.set_index("m")[["mkt", "smb", "hml"]]


def read_vix():
    v = pd.read_csv(INP + "vix_history.csv", usecols=["DATE", "CLOSE"])
    v["DATE"] = pd.to_datetime(v["DATE"], format="%m/%d/%Y")
    v = v.dropna(subset=["CLOSE"]).sort_values("DATE")
    v["m"] = midx(v["DATE"])
    last = v.groupby("m")["CLOSE"].last()
    prev = last.copy()
    prev.index = prev.index + 1
    cur = (last - prev.reindex(last.index)) / 100.0  # NaN if prior month missing
    return cur


def main():
    panel = pd.read_parquet(INP + "panel.parquet", columns=["cusip", "date", "ret_vw"])
    panel["cusip"] = panel["cusip"].astype(str).str.strip().str.upper()
    panel["date"] = pd.to_datetime(panel["date"]).astype("datetime64[ns]")
    panel["m"] = midx(panel["date"])
    panel["ret_vw"] = panel["ret_vw"].astype("float64")
    panel = panel.drop_duplicates(["cusip", "date"], keep="last").reset_index(drop=True)

    ff = read_ff()
    dt = pd.read_parquet(INP + "supplied_def_term.parquet", columns=["date", "term", "def_"])
    dt["m"] = midx(pd.to_datetime(dt["date"]))
    dt = dt.set_index("m")[["def_", "term"]]
    vix = read_vix()

    m0 = int(panel["m"].min())
    m1 = int(panel["m"].max())
    grid = np.arange(m0, m1 + 1)
    X = pd.DataFrame(index=grid)
    X["const"] = 1.0
    X["mkt"] = ff["mkt"].reindex(grid)
    X["smb"] = ff["smb"].reindex(grid)
    X["hml"] = ff["hml"].reindex(grid)
    X["def_"] = dt["def_"].reindex(grid)
    X["term"] = dt["term"].reindex(grid)
    vfull = vix.reindex(np.arange(m0 - 1, m1 + 1))
    X["vix"] = vfull.reindex(grid).to_numpy()
    X["vixlag"] = vfull.shift(1).reindex(grid).to_numpy()
    Xa = X.to_numpy(dtype=np.float64)
    xvalid = np.isfinite(Xa).all(axis=1)
    Xz = np.where(xvalid[:, None], Xa, 0.0)

    panel = panel.sort_values(["cusip", "m"]).reset_index(drop=True)
    cus = panel["cusip"].to_numpy()
    mm = panel["m"].to_numpy()
    rr = panel["ret_vw"].to_numpy()
    n = len(panel)
    out = np.full(n, np.nan)

    brk = np.flatnonzero(cus[1:] != cus[:-1]) + 1
    starts = np.concatenate([[0], brk])
    ends = np.concatenate([brk, [n]])
    W = 60
    K = 8
    for s, e in zip(starts, ends):
        mi = mm[s:e]
        a = int(mi.min())
        b = int(mi.max())
        L = b - a + 1
        y = np.full(L, np.nan)
        y[mi - a] = rr[s:e]
        valid = np.isfinite(y) & xvalid[a - m0:b - m0 + 1]
        if valid.sum() < 12:
            continue
        Z = np.empty((L, K + 1))
        Z[:, :K] = Xz[a - m0:b - m0 + 1]
        Z[:, K] = np.where(valid, y, 0.0)
        Z[~valid] = 0.0
        O = Z[:, :, None] * Z[:, None, :]
        cs = np.zeros((L + 1, K + 1, K + 1))
        np.cumsum(O, axis=0, out=cs[1:])
        cc = np.zeros(L + 1)
        np.cumsum(valid.astype(float), out=cc[1:])
        idx = mi - a
        lo = np.maximum(0, idx - (W - 1))
        S = cs[idx + 1] - cs[lo]
        cnt = cc[idx + 1] - cc[lo]
        ok = cnt >= 12
        if not ok.any():
            continue
        A = S[ok][:, :K, :K]
        bv = S[ok][:, :K, K]
        A = 0.5 * (A + np.transpose(A, (0, 2, 1)))
        P = np.linalg.pinv(A)
        beta = np.einsum("nij,nj->ni", P, bv)
        vals = beta[:, 6] + beta[:, 7]
        tmp = np.full(len(idx), np.nan)
        tmp[ok] = vals
        out[s:e] = tmp

    res = pd.DataFrame({"cusip": cus, "date": panel["date"].to_numpy(), "value": out.astype("float64")})
    import os
    os.makedirs("/output", exist_ok=True)
    res.to_parquet("/output/result.parquet", index=False)


main()
