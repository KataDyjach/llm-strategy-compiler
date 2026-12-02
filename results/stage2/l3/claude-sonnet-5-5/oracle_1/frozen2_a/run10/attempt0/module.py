import numpy as np
import pandas as pd

K = 5
CHARS = ["age","coupon","fce_val","bp","dte","mom6_eq","ep","mcap","eq_vol","firm_debt",
         "mom6_m","mom6_ind","mom6_rat","bk_lev","mkt_lev","turn_vol","op_lev","prof",
         "prof_chg","rating","d2d","bond_skew_m","mom6_spread","spread_to_d2d",
         "bond_vol_m","var_m","vix_beta","oas","spread_dur"]
INSTR = CHARS + ["const"]


def normalize(G, F):
    # G: (L,K), F: (T,K); returns G'G=I, F'F/T diagonal desc, means >=0
    Q, R = np.linalg.qr(G)
    F1 = F @ R.T
    M = F1.T @ F1 / F1.shape[0]
    w, V = np.linalg.eigh(M)
    idx = np.argsort(-w)
    V = V[:, idx]
    G2 = Q @ V
    F2 = F1 @ V
    sgn = np.where(F2.mean(axis=0) < 0, -1.0, 1.0)
    return G2 * sgn, F2 * sgn


def solve_f(G, ZZ, Zy):
    A = np.einsum('ik,sij,jl->skl', G, ZZ, G)
    b = np.einsum('ik,si->sk', G, Zy)
    A = A + 1e-12 * np.eye(K)[None]
    return np.linalg.solve(A, b[:, :, None])[:, :, 0]


def fit_ipca(ZZ, Zy, tol=1e-9, maxit=3000):
    T, L = Zy.shape
    U, S, Vt = np.linalg.svd(Zy.T, full_matrices=False)  # Zy.T: (T,L)
    G = Vt[:K].T.copy()
    F = solve_f(G, ZZ, Zy)
    G, F = normalize(G, F)
    for it in range(maxit):
        F = solve_f(G, ZZ, Zy)
        ff = F[:, :, None] * F[:, None, :]
        LHS = np.tensordot(ff, ZZ, axes=(0, 0))  # (k,l,i,j)
        LHS = LHS.transpose(2, 0, 3, 1).reshape(L * K, L * K)
        RHS = np.einsum('si,sk->ik', Zy, F).reshape(L * K)
        g = np.linalg.solve(LHS + 1e-12 * np.eye(L * K), RHS)
        Gn = g.reshape(L, K)
        Gn, Fn = normalize(Gn, F)
        d = np.max(np.abs(Gn - G))
        G = Gn
        if d < tol:
            break
    F = solve_f(G, ZZ, Zy)
    G, F = normalize(G, F)
    return G, F


def main():
    cols = ["cusip", "date"] + CHARS + ["r_dts", "r_exc", "scale_den"]
    df = pd.read_parquet("/inputs/prepared_panel.parquet", columns=cols)
    df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
    df = df.sort_values(["date", "cusip"]).reset_index(drop=True)
    df[CHARS] = df[CHARS].fillna(0.0)
    df = df[np.isfinite(df["r_dts"])].reset_index(drop=True)

    months = np.sort(df["date"].unique())
    Zs, ys, idxs = [], [], []
    groups = df.groupby("date").indices
    X = df[CHARS].to_numpy(float)
    X = np.hstack([X, np.ones((len(df), 1))])
    y_all = df["r_dts"].to_numpy(float)
    for m in months:
        ii = groups[m]
        Zs.append(X[ii]); ys.append(y_all[ii]); idxs.append(ii)
    ZZ = np.array([z.T @ z for z in Zs])
    Zy = np.array([z.T @ yy for z, yy in zip(Zs, ys)])

    def gam_df(G, label=None):
        rows = []
        for i, ins in enumerate(INSTR):
            for k in range(K):
                r = {"instrument": ins, "factor": k + 1, "gamma": G[i, k]}
                rows.append(r)
        out = pd.DataFrame(rows)
        if label is not None:
            out.insert(0, "refit_month", label)
        return out

    fcols = [f"f{k+1}" for k in range(K)]
    first = pd.Timestamp("2006-08-01")
    fc_idx = [i for i, m in enumerate(months) if pd.Timestamp(m) >= first]

    pred_parts, fo_rows, tr_parts, gam_parts = [], [], [], []
    for t in fc_idx:
        G, F = fit_ipca(ZZ[:t], Zy[:t])
        fbar = F.mean(axis=0)
        D = Zs[t] @ G
        yt = ys[t]
        freal = np.linalg.lstsq(D, yt, rcond=None)[0]
        fitted = D @ freal
        expected = D @ fbar
        ii = idxs[t]
        p = pd.DataFrame({
            "cusip": df["cusip"].to_numpy()[ii],
            "date": df["date"].to_numpy()[ii],
            "actual": yt, "fitted": fitted, "expected": expected,
            "r_exc": df["r_exc"].to_numpy()[ii],
            "scale_den": df["scale_den"].to_numpy()[ii]})
        pred_parts.append(p)
        fo_rows.append([months[t]] + list(freal))
        tr = pd.DataFrame(F, columns=fcols)
        tr.insert(0, "position", np.arange(t))
        tr.insert(0, "date", months[t])
        tr_parts.append(tr)
        lab = pd.Timestamp(months[t]).strftime("%Y-%m")
        gam_parts.append(gam_df(G, lab))

    import os
    os.makedirs("/output", exist_ok=True)
    pd.concat(pred_parts, ignore_index=True).to_parquet("/output/oos_predictions.parquet", index=False)
    fo = pd.DataFrame(fo_rows, columns=["date"] + fcols)
    fo["date"] = pd.to_datetime(fo["date"])
    fo.to_parquet("/output/factors_oos.parquet", index=False)
    pd.concat(tr_parts, ignore_index=True).to_parquet("/output/train_factors.parquet", index=False)
    pd.concat(gam_parts, ignore_index=True).to_parquet("/output/gammas.parquet", index=False)

    # in-sample
    G, F = fit_ipca(ZZ, Zy)
    fitted_all = np.empty(len(df))
    for t in range(len(months)):
        fitted_all[idxs[t]] = Zs[t] @ G @ F[t]
    ins = pd.DataFrame({"cusip": df["cusip"], "date": df["date"],
                        "actual": y_all, "fitted": fitted_all})
    ins.to_parquet("/output/in_sample_fit.parquet", index=False)
    gam_df(G).to_parquet("/output/in_sample_gammas.parquet", index=False)


main()
