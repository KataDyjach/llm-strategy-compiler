"""IPCA by alternating least squares on managed portfolios.

One step is the step of Kelly, Palhares and Pruitt's num_IPCA_estimate_ALS.m (data/CorpBond_JF_public-1) and of ipca 0.6.7's
InstrumentedPCA._ALS_fit_portfolio, which the reference pipeline calls: factors month by month from the previous Gamma, then
Gamma from those factors (each month weighted by its bond count), then Gamma_beta made orthonormal, the factors ordered by a
singular value decomposition and given positive means; with an unrestricted pricing alpha, the alpha column is made
orthogonal to Gamma_beta. tests/test_als.py compares this step with the package's on the same inputs.

Arrays: Q (T, L), W (T, L, L), n (T,), Gamma (L, K) or (L, K + 1) with the alpha column last, factors (K, T).
Stopping rule (reference _KPPWarmStartMixin; Table_4.m lines 176 to 178; Table_3.m lines 282 to 284 for the model with alpha):
update while the largest absolute change in Gamma or in the factors exceeds tol, at most max_iter updates (protocol page 14:
2,000). The reference loop tests "iterations <= max_iter" and so allowed one update more; no reference fit came near it."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import config as C


class FitFailed(Exception):
    """A deterministic failure of a monthly fit (no convergence within the cap, or a singular system)."""


def als_step(G: np.ndarray, Q: np.ndarray, W: np.ndarray, n: np.ndarray, alpha: bool):
    L, Kt = G.shape
    K = Kt - int(alpha)
    Gb = G[:, :K]
    WG = W @ Gb                                                # (T, L, K)
    m1 = np.einsum("lk,tlj->tkj", Gb, WG)                      # Gamma_beta' W_t Gamma_beta
    m2 = Q @ Gb                                                # Gamma_beta' Q_t
    if alpha:
        m2 = m2 - np.einsum("tlk,l->tk", WG, G[:, K])          # - Gamma_beta' W_t Gamma_alpha
    F = np.linalg.solve(m1, m2[:, :, None])[:, :, 0]           # (T, K)
    Ft = np.column_stack([F, np.ones(len(F))]) if alpha else F
    numer = np.einsum("tl,tk->lk", Q * n[:, None], Ft).reshape(L * Kt)
    outer = (Ft * n[:, None])[:, :, None] * Ft[:, None, :]     # (T, Kt, Kt)
    denom = np.tensordot(W, outer, axes=([0], [0])).transpose(0, 2, 1, 3).reshape(L * Kt, L * Kt)
    Gn = np.linalg.solve(denom, numer).reshape(L, Kt)
    Fn = F.T.copy()                                            # (K, T)
    R1 = np.linalg.cholesky(Gn[:, :K].T @ Gn[:, :K]).T
    R2 = np.linalg.svd(R1 @ Fn @ Fn.T @ R1.T)[0]
    Gn[:, :K] = np.linalg.lstsq(Gn[:, :K].T, R1.T, rcond=None)[0] @ R2
    Fn = np.linalg.solve(R2, R1 @ Fn)
    sg = np.sign(Fn.mean(axis=1)); sg[sg == 0] = 1.0
    Gn[:, :K] *= sg; Fn *= sg[:, None]
    if alpha:
        # as the package and the MATLAB file: the alpha column is projected first, so the factor shift that follows uses the
        # projected column (and is zero up to rounding); kept so that the step is the published one
        Gn[:, K] = Gn[:, K] - Gn[:, :K] @ (Gn[:, :K].T @ Gn[:, K])
        Fn = Fn + (Gn[:, :K].T @ Gn[:, K])[:, None]
        sg = np.sign(Fn.mean(axis=1)); sg[sg == 0] = 1.0
        Gn[:, :K] *= sg; Fn *= sg[:, None]
    return Gn, Fn


def svd_start(Q: np.ndarray, K: int, alpha: bool):
    """Cold start: the reference's singular value start on the managed portfolios (Gamma = first K left singular vectors,
    factors = singular values times right singular vectors); with alpha, the alpha column starts at zero."""
    U, s, Vt = np.linalg.svd(Q.T)                              # Q.T is (L, T)
    G0 = U[:, :K]
    F0 = np.diag(s[:K]) @ Vt[:K, :]
    if alpha:
        G0 = np.column_stack([G0, np.zeros(G0.shape[0])])
    return G0.copy(), F0


@dataclass
class Fit:
    gamma: np.ndarray            # (L, K) or (L, K + 1)
    factors: np.ndarray          # (K, T_fit), the factor history of this fit
    iterations: int
    last_change: float
    converged: bool
    start: str                   # "svd" or "previous fit"


def fit(Q, W, n, K: int, alpha: bool, G0=None, F0=None, tol: float = C.ALS_TOL, max_iter: int = C.ALS_MAX_ITER) -> Fit:
    """Run the alternating least squares to the stopping rule. Without G0 and F0 the start is svd_start."""
    if not (np.isfinite(Q).all() and np.isfinite(W).all()):
        raise ValueError("a managed portfolio of the fit window is not finite (a hidden month reached a fit)")
    if K + int(alpha) > Q.shape[1] or K > Q.shape[0]:
        raise FitFailed(f"{K} factors cannot be estimated from {Q.shape[1]} instruments and {Q.shape[0]} months")
    start = "previous fit"
    if G0 is None or F0 is None:
        G0, F0 = svd_start(Q, K, alpha)
        start = "svd"
    G_old, F_old = np.array(G0, dtype=float), np.array(F0, dtype=float)
    if G_old.shape != (Q.shape[1], K + int(alpha)) or F_old.shape != (K, Q.shape[0]):
        raise ValueError(f"starting values {G_old.shape}, {F_old.shape} do not fit {Q.shape[1]} instruments, "
                         f"{Q.shape[0]} months, {K} factors")
    change, it = 1.0, 0
    G_new, F_new = G_old, F_old
    while it < max_iter and change > tol:
        try:
            G_new, F_new = als_step(G_old, Q, W, n, alpha)
        except np.linalg.LinAlgError as e:
            raise FitFailed(f"singular system at iteration {it + 1}: {e}") from e
        if not (np.isfinite(G_new).all() and np.isfinite(F_new).all()):
            raise FitFailed(f"non-finite estimate at iteration {it + 1}")
        change = max(float(np.max(np.abs(G_new - G_old))), float(np.max(np.abs(F_new - F_old))))
        G_old, F_old = G_new, F_new
        it += 1
    return Fit(G_new, F_new, it, change, bool(change <= tol), start)


def payoffs(gamma: np.ndarray, factors: np.ndarray, Q: np.ndarray, W: np.ndarray, K: int, alpha: bool):
    """Page 5. For each month of the fit window: what the K factor-replicating bond portfolios earned.
    A = (B'B)^-1 B' with B = Z Gamma_beta; f = the fit's factor history; p = f + A a with a = Z Gamma_alpha.
    In managed-portfolio terms A a = (Gamma_beta' W_t Gamma_beta)^-1 Gamma_beta' W_t Gamma_alpha and
    A y = (Gamma_beta' W_t Gamma_beta)^-1 Gamma_beta' Q_t. Returns (p, A y), both (K, T_fit); p is what the tangency
    portfolio uses, A y is returned for the identity check (they differ by the fit's convergence error only)."""
    Gb = gamma[:, :K]
    WG = W @ Gb
    m1 = np.einsum("lk,tlj->tkj", Gb, WG)
    Ay = np.linalg.solve(m1, (Q @ Gb)[:, :, None])[:, :, 0].T
    if not alpha:
        return factors.copy(), Ay
    Aa = np.linalg.solve(m1, np.einsum("tlk,l->tk", WG, gamma[:, K])[:, :, None])[:, :, 0].T
    return factors + Aa, Ay
