import numpy as np
import pandas as pd

IN = "/inputs/"


def read_ff():
    rows = []
    with open(IN + "ff_factors.csv") as f:
        lines = f.read().splitlines()
    started = False
    for ln in lines[4:]:
        parts = [p.strip() for p in ln.split(",")]
        if not started:
            started = True  # header line
            continue
        if len(parts) < 5 or not (parts[0].isdigit() and len(parts[0]) == 6):
            break
        rows.append([int(parts[0])] + [float(x) for x in parts[1:5]])
    df = pd.DataFrame(rows, columns=["ym", "mkt", "smb", "hml", "rf"])
    df["m"] = (df.ym // 100) * 12 + (df.ym % 100 - 1)
    for c in ["mkt", "smb", "hml"]:
        df[c] = df[c] / 100.0
    return df[["m", "mkt", "smb", "hml"]]


def midx(d):
    d = pd.DatetimeIndex(d)
    return (d.year * 12 + d.month - 1).astype(np.int64)


def main():
    ff = read_ff()

    dt = pd.read_parquet(IN + "supplied_def_term.parquet", columns=["date", "term", "def_"])
    dt["m"] = np.asarray(midx(dt["date"]))
    dt = dt[["m", "def_", "term"]].drop_duplicates("m")

    vx = pd.read_csv(IN + "vix_history.csv", usecols=["DATE", "CLOSE"])
    vx["DATE"] = pd.to_datetime(vx["DATE"], format="%m/%d/%Y")
    vx = vx.sort_values("DATE")
    vx["m"] = np.asarray(midx(vx["DATE"]))
    vm = vx.groupby("m")["CLOSE"].last().reset_index()
    full = pd.DataFrame({"m": np.arange(vm.m.min(), vm.m.max() + 1)})
    vm = full.merge(vm, on="m", how="left")
    vm["dv"] = vm["CLOSE"].diff()
    vm["dvl"] = vm["dv"].shift(1)
    vm = vm[["m", "dv", "dvl"]]

    reg = ff.merge(dt, on="m", how="inner").merge(vm, on="m", how="inner")
    cols = ["mkt", "smb", "hml", "def_", "term", "dv", "dvl"]
    reg = reg.dropna(subset=cols).sort_values("m").reset_index(drop=True)
    mu = reg[cols].mean()
    sd = reg[cols].std(ddof=0).replace(0, 1.0)
    for c in cols:
        reg[c] = (reg[c] - mu[c]) / sd[c]
    sd_dv = float(sd["dv"])
    sd_dvl = float(sd["dvl"])

    p = pd.read_parquet(IN + "panel.parquet", columns=["cusip", "date", "ret_vw"])
    p["cusip"] = p["cusip"].astype(object)
    p = p[p["cusip"].notna()].copy()
    p["cusip"] = p["cusip"].astype(str).str.strip().str.upper()
    p["date"] = p["date"].astype("datetime64[ns]")
    p["m"] = np.asarray(midx(p["date"]))
    p["ret_vw"] = p["ret_vw"].astype("float64")
    p = p.drop_duplicates(["cusip", "date"], keep="last")
    p["bid"] = pd.factorize(p["cusip"])[0].astype(np.int64)
    p = p.sort_values(["bid", "m"]).reset_index(drop=True)
    N = len(p)

    p = p.merge(reg, on="m", how="left")
    # merge preserves left order for how='left'
    key = p["bid"].values * 100000 + p["m"].values
    start = np.searchsorted(key, key - 59, side="left")
    Z = np.column_stack([np.ones(N)] + [p[c].values.astype(np.float64) for c in cols])
    y = p["ret_vw"].values
    ok = ~(np.isnan(Z).any(axis=1) | np.isnan(y))
    Z0 = np.where(ok[:, None], Z, 0.0)
    y0 = np.where(ok, y, 0.0)

    k = 8
    iu = np.triu_indices(k)
    nu = len(iu[0])
    P = np.zeros((N + 1, nu + k + 1))
    for j, (a, b) in enumerate(zip(*iu)):
        P[1:, j] = Z0[:, a] * Z0[:, b]
    for a in range(k):
        P[1:, nu + a] = Z0[:, a] * y0
    P[1:, nu + k] = ok.astype(float)
    np.cumsum(P, axis=0, out=P)

    value = np.full(N, np.nan)
    idx_end = np.arange(N) + 1
    CH = 100000
    for s in range(0, N, CH):
        e = min(N, s + CH)
        W = P[idx_end[s:e]] - P[start[s:e]]
        n = W[:, nu + k]
        sel = np.where(n >= 12)[0]
        if len(sel) == 0:
            continue
        W = W[sel]
        A = np.empty((len(sel), k, k))
        A[:, iu[0], iu[1]] = W[:, :nu]
        A[:, iu[1], iu[0]] = W[:, :nu]
        b = W[:, nu:nu + k]
        try:
            beta = np.linalg.solve(A, b[:, :, None])[:, :, 0]
        except np.linalg.LinAlgError:
            beta = np.einsum("nij,nj->ni", np.linalg.pinv(A), b)
        val = beta[:, 6] / sd_dv + beta[:, 7] / sd_dvl
        value[s + sel] = val

    out = pd.DataFrame({"cusip": p["cusip"].astype(str).values,
                        "date": p["date"].values.astype("datetime64[ns]"),
                        "value": value.astype("float64")})
    out.loc[~np.isfinite(out["value"]), "value"] = np.nan
    import os
    os.makedirs("/output", exist_ok=True)
    out.to_parquet("/output/result.parquet", index=False)


main()
