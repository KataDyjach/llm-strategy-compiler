import numpy as np
import pandas as pd
import os

CHARS = ["age","coupon","fce_val","bp","dte","mom6_eq","ep","mcap","eq_vol","firm_debt",
         "mom6_m","mom6_ind","mom6_rat","bk_lev","mkt_lev","turn_vol","op_lev","prof",
         "prof_chg","rating","d2d","bond_skew_m","mom6_spread","spread_to_d2d",
         "bond_vol_m","var_m","vix_beta","oas","spread_dur"]
INSTR = CHARS + ["const"]
K = 5
L = 30


def rotate(G, F):
    Rm = np.linalg.cholesky(G.T @ G).T  # upper
    M = Rm @ F @ F.T @ Rm.T
    M = (M + M.T) / 2
    U, _, _ = np.linalg.svd(M)
    G2 = G @ np.linalg.solve(Rm, U)
    F2 = U.T @ Rm @ F
    neg = F2.mean(axis=1) < 0
    F2[neg, :] *= -1
    G2[:, neg] *= -1
    return G2, F2


def solve_factors(ZZ, Zy, G):
    A = G.T @ (ZZ @ G)            # (T,K,K) via broadcasting
    A = np.matmul(G.T[None, :, :], np.matmul(ZZ, G))
    b = np.einsum('lk,sl->sk', G, Zy)
    try:
        f = np.linalg.solve(A, b[:, :, None])[:, :, 0]
    except np.linalg.LinAlgError:
        f = np.stack([np.linalg.pinv(A[i]) @ b[i] for i in range(A.shape[0])])
    return f.T  # K x T


def solve_gamma(ZZ, Zy, F):
    T = ZZ.shape[0]
    FF = np.einsum('ks,js->sk j'.replace(' ', ''), F, F).reshape(T, K * K)
    A = ZZ.reshape(T, L * L).T @ FF           # (900,25) index (l,m),(k,j)
    A = A.reshape(L, L, K, K).transpose(0, 2, 1, 3).reshape(L * K, L * K)
    b = (Zy.T @ F.T).reshape(L * K)           # b[l,k]
    try:
        g = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        g = np.linalg.lstsq(A, b, rcond=None)[0]
    return g.reshape(L, K)


def als(ZZ, Zy, G, F, maxit):
    for _ in range(maxit):
        Fn = solve_factors(ZZ, Zy, G)
        Gn = solve_gamma(ZZ, Zy, Fn)
        Gn, Fn = rotate(Gn, Fn)
        d = max(np.abs(Gn - G).max(), np.abs(Fn - F).max())
        G, F = Gn, Fn
        if d <= 1e-4:
            break
    return G, F


def svd_init(Zy, N):
    Q = (Zy / N[:, None]).T  # L x T
    U, S, Vt = np.linalg.svd(Q, full_matrices=False)
    return U[:, :K].copy(), (S[:K, None] * Vt[:K, :]).copy()


def main():
    df = pd.read_parquet("/inputs/prepared_panel.parquet",
                         columns=["cusip", "date"] + CHARS + ["r_dts", "r_exc", "scale_den"])
    df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
    df = df[df["r_dts"].notna()].copy()
    df[CHARS] = df[CHARS].fillna(0.0)
    df = df.sort_values(["date", "cusip"], kind="mergesort").reset_index(drop=True)
    dates = np.sort(df["date"].unique())
    T = len(dates)
    X = df[CHARS].to_numpy(float)
    X = np.hstack([X, np.ones((len(df), 1))])
    y = df["r_dts"].to_numpy(float)
    didx = np.searchsorted(dates, df["date"].to_numpy())
    bounds = np.searchsorted(didx, np.arange(T + 1))
    Zs, ys = [], []
    ZZ = np.zeros((T, L, L))
    Zy = np.zeros((T, L))
    N = np.zeros(T)
    for t in range(T):
        a, b = bounds[t], bounds[t + 1]
        Z = X[a:b]; yy = y[a:b]
        Zs.append(Z); ys.append(yy)
        ZZ[t] = Z.T @ Z
        Zy[t] = Z.T @ yy
        N[t] = b - a

    os.makedirs("/output", exist_ok=True)
    n0 = 36
    # expanding window
    G, F = svd_init(Zy[:n0], N[:n0])
    pred_parts, fac_rows, train_rows, gam_rows = [], [], [], []
    for t in range(n0, T):
        if t == n0:
            Gs, Fs = G, F
        else:
            Fs = np.hstack([F, F.mean(axis=1, keepdims=True)])
            Gs = G
        # first fit: SVD init on the first window; later: warm start
        G, F = als(ZZ[:t], Zy[:t], Gs, Fs if t > n0 else F, 2001)
        D = Zs[t] @ G
        fr = np.linalg.lstsq(D, ys[t], rcond=None)[0]
        fitted = D @ fr
        expected = D @ F.mean(axis=1)
        a, b = bounds[t], bounds[t + 1]
        sub = df.iloc[a:b]
        pred_parts.append(pd.DataFrame({
            "cusip": sub["cusip"].values, "date": sub["date"].values,
            "actual": ys[t], "fitted": fitted, "expected": expected,
            "r_exc": sub["r_exc"].values, "scale_den": sub["scale_den"].values}))
        fac_rows.append([dates[t]] + list(fr))
        for p in range(t):
            train_rows.append([dates[t], p] + list(F[:, p]))
        ym = pd.Timestamp(dates[t]).strftime("%Y-%m")
        for i, nm in enumerate(INSTR):
            for k in range(K):
                gam_rows.append([ym, nm, k + 1, G[i, k]])

    fcols = [f"f{k+1}" for k in range(K)]
    pd.concat(pred_parts, ignore_index=True).to_parquet("/output/oos_predictions.parquet", index=False)
    pd.DataFrame(fac_rows, columns=["date"] + fcols).to_parquet("/output/factors_oos.parquet", index=False)
    pd.DataFrame(train_rows, columns=["date", "position"] + fcols).to_parquet("/output/train_factors.parquet", index=False)
    pd.DataFrame(gam_rows, columns=["refit_month", "instrument", "factor", "gamma"]).to_parquet("/output/gammas.parquet", index=False)

    # full-sample fit
    G0, F0 = svd_init(Zy, N)
    Gf, Ff = als(ZZ, Zy, G0, F0, 1001)
    fit = np.concatenate([Zs[t] @ Gf @ Ff[:, t] for t in range(T)])
    pd.DataFrame({"cusip": df["cusip"].values, "date": df["date"].values,
                  "actual": y, "fitted": fit}).to_parquet("/output/in_sample_fit.parquet", index=False)
    rows = [[nm, k + 1, Gf[i, k]] for i, nm in enumerate(INSTR) for k in range(K)]
    pd.DataFrame(rows, columns=["instrument", "factor", "gamma"]).to_parquet(
        "/output/in_sample_gammas.parquet", index=False)


if __name__ == "__main__":
    main()
