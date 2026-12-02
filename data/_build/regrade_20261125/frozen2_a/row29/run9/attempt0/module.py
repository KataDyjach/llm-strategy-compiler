import numpy as np
import pandas as pd
import re, os

W = 60
MINOBS = 12


def mnum(d):
    d = pd.DatetimeIndex(d)
    return (d.year * 12 + d.month).values.astype(np.int64)


def read_ff(path):
    rows = []
    with open(path, "r", errors="ignore") as f:
        lines = f.read().splitlines()
    for ln in lines[4:]:
        if ln.strip().startswith("Annual"):
            break
        m = re.match(r"^\s*(\d{6})\s*,(.*)$", ln)
        if m:
            parts = [p.strip() for p in m.group(2).split(",")]
            if len(parts) >= 3:
                try:
                    rows.append([int(m.group(1))] + [float(x) for x in parts[:3]])
                except ValueError:
                    pass
    ff = pd.DataFrame(rows, columns=["ym", "mkt", "smb", "hml"])
    ff["mn"] = (ff.ym // 100) * 12 + ff.ym % 100
    for c in ["mkt", "smb", "hml"]:
        ff[c] = ff[c] / 100.0
    return ff[["mn", "mkt", "smb", "hml"]].drop_duplicates("mn")


def main():
    panel = pd.read_parquet("/inputs/panel.parquet", columns=["cusip", "date", "ret_vw"])
    panel["cusip"] = panel["cusip"].astype(object).astype(str).str.strip().str.upper()
    panel["date"] = pd.to_datetime(panel["date"]).astype("datetime64[ns]")
    panel["ret_vw"] = panel["ret_vw"].astype("float64")
    panel = panel.drop_duplicates(["cusip", "date"], keep="last").reset_index(drop=True)
    panel["mn"] = mnum(panel["date"])

    ff = read_ff("/inputs/ff_factors.csv")
    dt = pd.read_parquet("/inputs/supplied_def_term.parquet", columns=["date", "term", "def_"])
    dt["mn"] = mnum(pd.to_datetime(dt["date"]))
    dt = dt[["mn", "term", "def_"]].drop_duplicates("mn")

    vx = pd.read_csv("/inputs/vix_history.csv")
    vx["d"] = pd.to_datetime(vx["DATE"], format="%m/%d/%Y")
    vx = vx.sort_values("d")
    vx["mn"] = mnum(vx["d"])
    vm = vx.groupby("mn")["CLOSE"].last()
    full = pd.RangeIndex(vm.index.min(), vm.index.max() + 1)
    vm = vm.reindex(full)
    dv = vm.diff()
    vdf = pd.DataFrame({"mn": full, "dvix": dv.values, "dvix_l": dv.shift(1).values})

    macro = ff.merge(dt, on="mn", how="inner").merge(vdf, on="mn", how="inner")
    cols = ["mkt", "smb", "hml", "def_", "term", "dvix", "dvix_l"]
    macro = macro.dropna(subset=cols).sort_values("mn").reset_index(drop=True)
    sd = macro[cols].std().values
    sd[sd == 0] = 1.0
    Xs = macro[cols].values / sd
    mac_mn = macro["mn"].values

    # attach regressors to panel
    pos = np.searchsorted(mac_mn, panel["mn"].values)
    pos_c = np.clip(pos, 0, len(mac_mn) - 1)
    has = (mac_mn[pos_c] == panel["mn"].values)
    X = np.full((len(panel), 8), np.nan)
    X[:, 0] = 1.0
    X[has, 1:] = Xs[pos_c[has]]
    y = panel["ret_vw"].values
    valid = has & np.isfinite(y)

    panel = panel.sort_values(["cusip", "mn"], kind="stable")
    order = panel.index.values
    cus = panel["cusip"].values
    mn = panel["mn"].values
    X = X[order]
    y = y[order]
    valid = valid[order]
    n = len(panel)
    out = np.full(n, np.nan)

    bounds = np.flatnonzero(np.r_[True, cus[1:] != cus[:-1], True])
    for bi in range(len(bounds) - 1):
        s, e = bounds[bi], bounds[bi + 1]
        v = valid[s:e]
        if v.sum() < MINOBS:
            continue
        m_all = mn[s:e]
        Z = np.empty((int(v.sum()), 9))
        Z[:, :8] = X[s:e][v]
        Z[:, 8] = y[s:e][v]
        mv = m_all[v]
        ysd = Z[:, 8].std()
        ysc = ysd if ysd > 0 else 1.0
        Z[:, 8] /= ysc
        outer = Z[:, :, None] * Z[:, None, :]
        S = np.zeros((len(Z) + 1, 9, 9))
        np.cumsum(outer, axis=0, out=S[1:])
        lo = np.searchsorted(mv, m_all - (W - 1), side="left")
        hi = np.searchsorted(mv, m_all, side="right")
        cnt = hi - lo
        ok = cnt >= MINOBS
        if not ok.any():
            continue
        A = S[hi[ok]] - S[lo[ok]]
        XtX = A[:, :8, :8]
        Xty = A[:, :8, 8]
        try:
            beta = np.linalg.solve(XtX, Xty[:, :, None])[:, :, 0]
        except np.linalg.LinAlgError:
            beta = np.einsum("nij,nj->ni", np.linalg.pinv(XtX), Xty)
        # sanity: fall back to pinv where result is non-finite
        bad = ~np.isfinite(beta).all(axis=1)
        if bad.any():
            beta[bad] = np.einsum("nij,nj->ni", np.linalg.pinv(XtX[bad]), Xty[bad])
        # coefficient indices: 1..7 -> cols; dvix = 6, dvix_l = 7
        val = beta[:, 6] / sd[5] + beta[:, 7] / sd[6]
        out[s:e][ok] = val * ysc

    res = pd.DataFrame({
        "cusip": cus.astype(str),
        "date": panel["date"].values,
        "value": out.astype("float64"),
    })
    os.makedirs("/output", exist_ok=True)
    res.to_parquet("/output/result.parquet", index=False)


main()
