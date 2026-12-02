import numpy as np
import pandas as pd

WIN = 60
MINOBS = 12


def read_ff(path):
    rows = []
    with open(path, "r", errors="ignore") as f:
        lines = f.read().splitlines()
    for ln in lines[4:]:
        if ln.strip().lower().startswith("annual"):
            break
        parts = [p.strip() for p in ln.split(",")]
        if len(parts) >= 5 and parts[0].isdigit() and len(parts[0]) == 6:
            try:
                rows.append((int(parts[0][:4]) * 12 + int(parts[0][4:]) - 1,
                             float(parts[1]), float(parts[2]), float(parts[3])))
            except ValueError:
                continue
    d = pd.DataFrame(rows, columns=["mi", "mkt", "smb", "hml"]).drop_duplicates("mi").set_index("mi")
    return d / 100.0


def main():
    panel = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "ret_vw"])
    panel["cusip"] = panel["cusip"].astype(object).astype(str).str.strip().str.upper()
    panel["date"] = pd.to_datetime(panel["date"]).astype("datetime64[ns]")
    panel["ret_vw"] = panel["ret_vw"].astype("float64")
    panel["mi"] = panel["date"].dt.year * 12 + panel["date"].dt.month - 1
    panel = panel.drop_duplicates(["cusip", "mi"], keep="last")

    ff = read_ff("/inputs/ff_factors.csv")

    dt = pd.read_parquet("/inputs/supplied_def_term.parquet", columns=["date", "term", "def_"])
    dt["mi"] = pd.to_datetime(dt["date"]).dt.year * 12 + pd.to_datetime(dt["date"]).dt.month - 1
    dt = dt.drop_duplicates("mi").set_index("mi")[["def_", "term"]]

    vx = pd.read_csv("/inputs/vix_history.csv", usecols=["DATE", "CLOSE"])
    vx["DATE"] = pd.to_datetime(vx["DATE"], format="%m/%d/%Y")
    vx = vx.sort_values("DATE")
    vx["mi"] = vx["DATE"].dt.year * 12 + vx["DATE"].dt.month - 1
    vm = vx.groupby("mi")["CLOSE"].last()

    lo = int(panel["mi"].min()) - 3
    hi = int(panel["mi"].max())
    idx = pd.RangeIndex(lo, hi + 1)
    F = pd.DataFrame(index=idx)
    F["mkt"] = ff["mkt"].reindex(idx)
    F["smb"] = ff["smb"].reindex(idx)
    F["hml"] = ff["hml"].reindex(idx)
    F["def"] = dt["def_"].reindex(idx)
    F["term"] = dt["term"].reindex(idx)
    v = vm.reindex(idx)
    F["dv"] = v.diff()
    F["dvl"] = F["dv"].shift(1)
    Fv = F.values.astype("float64")  # (T,7)
    sd = np.nanstd(Fv, axis=0)
    sd[~np.isfinite(sd) | (sd == 0)] = 1.0
    Fs = Fv / sd
    Xfac = np.hstack([np.ones((len(idx), 1)), Fs])  # (T,8)
    fac_ok = np.isfinite(Xfac).all(axis=1)

    panel["code"] = pd.factorize(panel["cusip"])[0]
    panel = panel.sort_values(["code", "mi"]).reset_index(drop=True)
    code = panel["code"].values.astype("int64")
    mi = panel["mi"].values.astype("int64")
    y = panel["ret_vw"].values
    n = len(panel)
    keys = code * 10000 + (mi - lo)
    out = np.full(n, np.nan)

    # chunk boundaries at bond boundaries
    bstart = np.flatnonzero(np.r_[True, code[1:] != code[:-1]])
    bounds = [0]
    target = 150000
    for s in bstart:
        if s - bounds[-1] >= target:
            bounds.append(s)
    bounds.append(n)

    for a, b in zip(bounds[:-1], bounds[1:]):
        if b <= a:
            continue
        k = keys[a:b]
        m = mi[a:b] - lo
        X = Xfac[m]
        yy = y[a:b]
        w = fac_ok[m] & np.isfinite(yy)
        Xw = np.where(w[:, None], X, 0.0)
        yw = np.where(w, yy, 0.0)
        outer = (Xw[:, :, None] * Xw[:, None, :]).reshape(len(k), 64)
        xy = Xw * yw[:, None]
        M = np.hstack([outer, xy])
        C = np.zeros((len(k) + 1, M.shape[1]))
        np.cumsum(M, axis=0, out=C[1:])
        st = np.searchsorted(k, k - (WIN - 1), side="left")
        S = C[1:] - C[st]
        cnt = S[:, 0]
        ok = cnt >= MINOBS
        if not ok.any():
            continue
        A = S[ok, :64].reshape(-1, 8, 8)
        bb = S[ok, 64:]
        beta = np.empty_like(bb)
        step = 100000
        for i in range(0, len(A), step):
            P = np.linalg.pinv(A[i:i + step], rcond=1e-10, hermitian=True)
            beta[i:i + step] = np.einsum("nij,nj->ni", P, bb[i:i + step])
        # columns: 0 const, 1 mkt, 2 smb, 3 hml, 4 def, 5 term, 6 dv, 7 dvl
        val = beta[:, 6] / sd[5] + beta[:, 7] / sd[6]
        res = np.full(len(k), np.nan)
        res[ok] = val
        out[a:b] = res

    result = pd.DataFrame({
        "cusip": panel["cusip"].astype(str).values,
        "date": panel["date"].values.astype("datetime64[ns]"),
        "value": out.astype("float64"),
    })
    import os
    os.makedirs("/output", exist_ok=True)
    result.to_parquet("/output/result.parquet", index=False)


main()
