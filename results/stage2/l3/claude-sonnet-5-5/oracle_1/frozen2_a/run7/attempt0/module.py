import numpy as np
import pandas as pd
import os

INP = "/inputs/prepared_panel.parquet"
OUT = "/output"
K = 5
CHARS = ["age", "coupon", "fce_val", "bp", "dte", "mom6_eq", "ep", "mcap", "eq_vol",
         "firm_debt", "mom6_m", "mom6_ind", "mom6_rat", "bk_lev", "mkt_lev", "turn_vol",
         "op_lev", "prof", "prof_chg", "rating", "d2d", "bond_skew_m", "mom6_spread",
         "spread_to_d2d", "bond_vol_m", "var_m", "vix_beta", "oas", "spread_dur"]
INSTR = CHARS + ["const"]
P = len(INSTR)


def load():
    cols = ["cusip", "date"] + CHARS + ["r_dts", "r_exc", "scale_den"]
    df = pd.read_parquet(INP, columns=cols)
    df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
    df["date"] = df["date"] + pd.offsets.MonthEnd(0)
    df = df.dropna(subset=CHARS + ["r_dts"]).reset_index(drop=True)
    df = df.sort_values(["date", "cusip"]).reset_index(drop=True)
    return df


def solve_safe(A, b):
    try:
        return np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(A, b, rcond=None)[0]


def factors_given_G(G, ZtZ, Zty):
    # ZtZ: (T,P,P), Zty: (T,P)
    M = np.einsum("pk,spq,ql->skl", G, ZtZ, G)
    b = np.einsum("pk,sp->sk", G, Zty)
    T = M.shape[0]
    F = np.empty((T, K))
    for s in range(T):
        F[s] = solve_safe(M[s], b[s])
    return F


def gamma_given_F(F, ZtZ, Zty):
    A = np.einsum("sk,sl,sij->kilj", F, F, ZtZ).reshape(K * P, K * P)
    b = np.einsum("sk,si->ki", F, Zty).reshape(K * P)
    v = solve_safe(A, b)
    return v.reshape(K, P).T  # column-stacked: index k*P+i


def normalize(G, F):
    Q, R = np.linalg.qr(G)
    F = F @ R.T          # f -> R f
    G = Q
    T = F.shape[0]
    S = F.T @ F / T
    w, V = np.linalg.eigh(S)
    idx = np.argsort(-w)
    V = V[:, idx]
    G = G @ V
    F = F @ V
    sgn = np.where(F.mean(axis=0) < 0, -1.0, 1.0)
    G = G * sgn
    F = F * sgn
    return G, F


def fit_ipca(ZtZ, Zty, G0=None, tol=1e-10, maxit=5000):
    if G0 is None:
        Y = Zty.T  # P x T
        U, _, _ = np.linalg.svd(Y, full_matrices=False)
        G = U[:, :K]
    else:
        G = np.linalg.qr(G0)[0]
    for it in range(maxit):
        F = factors_given_G(G, ZtZ, Zty)
        Gn = gamma_given_F(F, ZtZ, Zty)
        Gn = np.linalg.qr(Gn)[0]
        d = np.abs(Gn @ Gn.T - G @ G.T).max()
        G = Gn
        if d < tol:
            break
    F = factors_given_G(G, ZtZ, Zty)
    G, F = normalize(G, F)
    return G, F


def main():
    os.makedirs(OUT, exist_ok=True)
    df = load()
    dates = np.sort(df["date"].unique())
    dates = pd.DatetimeIndex(dates)
    start = pd.Timestamp("2003-08-31")
    dates = dates[dates >= start]
    df = df[df["date"] >= start].reset_index(drop=True)

    Zs, ys, idxs = [], [], []
    for d in dates:
        sub = df.index[df["date"] == d]
        Z = np.column_stack([df.loc[sub, CHARS].to_numpy(float), np.ones(len(sub))])
        Zs.append(Z)
        ys.append(df.loc[sub, "r_dts"].to_numpy(float))
        idxs.append(sub)
    ZtZ = np.array([Z.T @ Z for Z in Zs])
    Zty = np.array([Z.T @ y for Z, y in zip(Zs, ys)])
    T = len(dates)

    # in-sample
    G_is, F_is = fit_ipca(ZtZ, Zty)
    fit_is = np.empty(len(df))
    for s in range(T):
        fit_is[idxs[s]] = Zs[s] @ G_is @ F_is[s]
    pd.DataFrame({"cusip": df["cusip"], "date": df["date"], "actual": df["r_dts"],
                  "fitted": fit_is}).to_parquet(f"{OUT}/in_sample_fit.parquet", index=False)
    rows = [{"instrument": INSTR[i], "factor": k + 1, "gamma": G_is[i, k]}
            for k in range(K) for i in range(P)]
    pd.DataFrame(rows).to_parquet(f"{OUT}/in_sample_gammas.parquet", index=False)

    # out-of-sample
    first_fc = pd.Timestamp("2006-08-31")
    last_fc = pd.Timestamp("2020-09-30")
    pred_parts, fo_rows, tf_rows, g_rows = [], [], [], []
    G_prev = G_is
    for t in range(T):
        d = dates[t]
        if d < first_fc or d > last_fc:
            continue
        G, F = fit_ipca(ZtZ[:t], Zty[:t], G0=G_prev)
        G_prev = G
        Fm = F.mean(axis=0)
        D = Zs[t] @ G
        y = ys[t]
        expected = D @ Fm
        f_real = np.linalg.lstsq(D, y, rcond=None)[0]
        fitted = D @ f_real
        sub = df.loc[idxs[t]]
        pred_parts.append(pd.DataFrame({
            "cusip": sub["cusip"].to_numpy(), "date": d, "actual": y,
            "fitted": fitted, "expected": expected,
            "r_exc": sub["r_exc"].to_numpy(), "scale_den": sub["scale_den"].to_numpy()}))
        fo_rows.append([d] + list(f_real))
        for s in range(t):
            tf_rows.append([d, s] + list(F[s]))
        ym = d.strftime("%Y-%m")
        for k in range(K):
            for i in range(P):
                g_rows.append((ym, INSTR[i], k + 1, G[i, k]))

    fcols = [f"f{k+1}" for k in range(K)]
    pd.concat(pred_parts, ignore_index=True).to_parquet(f"{OUT}/oos_predictions.parquet", index=False)
    pd.DataFrame(fo_rows, columns=["date"] + fcols).to_parquet(f"{OUT}/factors_oos.parquet", index=False)
    pd.DataFrame(tf_rows, columns=["date", "position"] + fcols).to_parquet(
        f"{OUT}/train_factors.parquet", index=False)
    pd.DataFrame(g_rows, columns=["refit_month", "instrument", "factor", "gamma"]).to_parquet(
        f"{OUT}/gammas.parquet", index=False)


if __name__ == "__main__":
    main()
