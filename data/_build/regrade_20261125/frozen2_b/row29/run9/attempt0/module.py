import numpy as np
import pandas as pd

IN = "/inputs/"
W = 60
MINOBS = 12


def read_ff():
    rows = []
    with open(IN + "ff_factors.csv", "r") as f:
        lines = f.read().splitlines()
    start = None
    for i, l in enumerate(lines):
        if l.strip().startswith(",Mkt-RF") or l.replace(" ", "").startswith(",Mkt-RF"):
            start = i + 1
            break
    for l in lines[start:]:
        parts = [p.strip() for p in l.split(",")]
        if len(parts) < 5 or not (parts[0].isdigit() and len(parts[0]) == 6):
            break
        rows.append(parts[:5])
    ff = pd.DataFrame(rows, columns=["ym", "mkt", "smb", "hml", "rf"])
    ff["ym"] = ff["ym"].astype(int)
    ff["mi"] = (ff["ym"] // 100) * 12 + (ff["ym"] % 100 - 1)
    for c in ["mkt", "smb", "hml"]:
        ff[c] = ff[c].astype(float) / 100.0
    return ff[["mi", "mkt", "smb", "hml"]]


def main():
    ff = read_ff()

    dt = pd.read_parquet(IN + "supplied_def_term.parquet", columns=["date", "term", "def_"])
    dt["date"] = pd.to_datetime(dt["date"])
    dt["mi"] = dt["date"].dt.year * 12 + dt["date"].dt.month - 1
    dt = dt[["mi", "term", "def_"]].drop_duplicates("mi")

    vx = pd.read_csv(IN + "vix_history.csv", usecols=["DATE", "CLOSE"])
    vx["DATE"] = pd.to_datetime(vx["DATE"], format="%m/%d/%Y")
    vx = vx.dropna(subset=["CLOSE"]).sort_values("DATE")
    vx["mi"] = vx["DATE"].dt.year * 12 + vx["DATE"].dt.month - 1
    mc = vx.groupby("mi")["CLOSE"].last()
    full = pd.RangeIndex(mc.index.min(), mc.index.max() + 1)
    mc = mc.reindex(full)
    v0 = (mc - mc.shift(1)) / 100.0
    v1 = v0.shift(1)
    vdf = pd.DataFrame({"mi": full, "vix0": v0.values, "vix1": v1.values})

    fac = ff.merge(dt, on="mi", how="inner").merge(vdf, on="mi", how="inner")
    fac = fac.dropna().reset_index(drop=True)
    xcols = ["mkt", "smb", "hml", "def_", "term", "vix0", "vix1"]

    p = pd.read_parquet(IN + "panel.parquet", columns=["cusip", "date", "ret_vw"])
    p["cusip"] = p["cusip"].astype(object).astype(str).str.strip().str.upper()
    p["date"] = pd.to_datetime(p["date"]).astype("datetime64[ns]")
    p["mi"] = (p["date"].dt.year * 12 + p["date"].dt.month - 1).astype(np.int64)
    p["ret_vw"] = p["ret_vw"].astype(np.float64)
    p = p.drop_duplicates(["cusip", "date"]).sort_values(["cusip", "date"]).reset_index(drop=True)

    codes, uniq = pd.factorize(p["cusip"])
    p["cid"] = codes.astype(np.int64)

    # attach factors
    p = p.merge(fac, on="mi", how="left")
    p = p.sort_values(["cid", "mi"]).reset_index(drop=True)

    n = len(p)
    X = np.column_stack([np.ones(n)] + [p[c].values.astype(np.float64) for c in xcols])
    y = p["ret_vw"].values
    valid = np.isfinite(y) & np.isfinite(X).all(axis=1)
    cid = p["cid"].values
    mi = p["mi"].values
    key = cid * 100000 + mi
    k = X.shape[1]
    out = np.full(n, np.nan)

    # chunk by bonds
    bounds = np.searchsorted(cid, np.arange(0, cid.max() + 2, 1500))
    bounds = np.unique(np.append(bounds, n))
    for a, b in zip(bounds[:-1], bounds[1:]):
        if b <= a:
            continue
        vm = valid[a:b]
        Xv = X[a:b][vm]
        yv = y[a:b][vm]
        kv = key[a:b][vm]
        if len(yv) == 0:
            continue
        zz = (Xv[:, :, None] * Xv[:, None, :]).reshape(len(yv), k * k)
        zy = Xv * yv[:, None]
        C = np.zeros((len(yv) + 1, k * k + k))
        np.cumsum(np.hstack([zz, zy]), axis=0, out=C[1:])
        kq = key[a:b]
        hi = np.searchsorted(kv, kq, side="right")
        lo = np.searchsorted(kv, kq - (W - 1), side="left")
        # lo must not cross to the previous bond: key-(W-1) could drop into earlier cid only if mi<59
        lo = np.maximum(lo, np.searchsorted(kv, (cid[a:b]) * 100000, side="left"))
        cnt = hi - lo
        ok = cnt >= MINOBS
        if not ok.any():
            continue
        S = C[hi[ok]] - C[lo[ok]]
        A = S[:, :k * k].reshape(-1, k, k)
        bvec = S[:, k * k:]
        A = 0.5 * (A + np.transpose(A, (0, 2, 1)))
        coef = np.einsum("nij,nj->ni", np.linalg.pinv(A), bvec)
        res = coef[:, 6] + coef[:, 7]
        idx = np.arange(a, b)[ok]
        out[idx] = res

    res = pd.DataFrame({
        "cusip": uniq[cid].astype(str) if hasattr(uniq, "astype") else np.array(uniq)[cid],
        "date": (pd.to_datetime(p["mi"].values // 12 * 100 + p["mi"].values % 12 + 1, format="%Y%m")
                 + pd.offsets.MonthEnd(0)).astype("datetime64[ns]"),
        "value": out.astype(np.float64),
    })
    import os
    os.makedirs("/output", exist_ok=True)
    res.to_parquet("/output/result.parquet", index=False)


main()
