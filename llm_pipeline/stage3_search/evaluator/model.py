"""A model path: the sequence of monthly fits for one of the 192 combinations of the five model choices (page 2).

For the book of month t the fit uses earlier months only: all of them (expanding) or the latest 60 at most (rolling).
The first fit starts cold; every later fit starts from the previous month's estimates, the factor history aligned by
calendar month and the new month started at the previous history's mean (reference fit_ipca_kpp; Table_4.m lines 167 to 170).
In the rolling branch the month that leaves the window is dropped from the starting history."""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from . import als, config as C
from .data import Panel

SCALINGS = ("duration_spread", "historical_volatility", "none")
TRANSFORMS = ("cross_sectional_rank", "clipped_z_score")
HISTORIES = ("expanding", "rolling_60")
ALPHAS = ("restricted", "unrestricted")


@dataclass(frozen=True)
class ModelPath:
    factors: int
    return_scaling: str
    characteristics: str
    fit_history: str
    pricing_alpha: str

    def __post_init__(self):
        if not (isinstance(self.factors, int) and 1 <= self.factors <= 8) or self.return_scaling not in SCALINGS \
                or self.characteristics not in TRANSFORMS or self.fit_history not in HISTORIES or self.pricing_alpha not in ALPHAS:
            raise ValueError(f"not a model path: {self}")

    @property
    def key(self) -> str:
        return f"k{self.factors}__{self.return_scaling}__{self.characteristics}__{self.fit_history}__{self.pricing_alpha}"

    @property
    def alpha(self) -> bool:
        return self.pricing_alpha == "unrestricted"

    @classmethod
    def of(cls, config: dict) -> "ModelPath":
        return cls(int(config["factors"]), config["return_scaling"], config["characteristics"], config["fit_history"],
                   config["pricing_alpha"])


def all_paths():
    return [ModelPath(k, s, z, h, a) for k in range(1, 9) for s in SCALINGS for z in TRANSFORMS for h in HISTORIES for a in ALPHAS]


def fit_window(t: int, history: str, n_init: int = C.N_INIT, rolling: int = C.ROLLING_MONTHS):
    """Month positions used by the fit that serves the book of month t: [first, t)."""
    if t < n_init:
        raise ValueError(f"month {t} has fewer than {n_init} earlier months")
    return (0, t) if history == "expanding" else (max(0, t - rolling), t)


@dataclass
class MonthFit:
    t: int                       # the month whose book this fit serves
    first: int                   # fit window is months first .. t - 1
    gamma: np.ndarray
    factors: np.ndarray          # (K, t - first)
    payoffs: np.ndarray          # (K, t - first): what the factor-replicating portfolios earned (page 5)
    iterations: int
    last_change: float
    converged: bool
    start: str
    seconds: float
    payoff_identity_gap: float   # max |p - A y| over the window (the fit's convergence error, recorded)

    def record(self) -> dict:
        return {"t": self.t, "first": self.first, "iterations": self.iterations, "last_change": self.last_change,
                "converged": self.converged, "start": self.start, "seconds": round(self.seconds, 4),
                "payoff_identity_gap": self.payoff_identity_gap}


def fit_month(panel: Panel, path: ModelPath, t: int, prev: MonthFit | None, n_init: int = C.N_INIT,
              tol: float = C.ALS_TOL, max_iter: int = C.ALS_MAX_ITER) -> MonthFit:
    """Fit the model that serves month t. `prev` must be the fit of month t - 1 of the same path, or None for a cold start.
    Raises als.FitFailed when the fit does not converge or meets a singular system."""
    Q, W, n = panel.managed(path.characteristics, path.return_scaling)
    a, b = fit_window(t, path.fit_history, n_init)
    K = path.factors
    G0 = F0 = None
    if prev is not None:
        if prev.t != t - 1:
            raise ValueError(f"warm start for month {t} needs the fit of month {t - 1}, got {prev.t}")
        mean = prev.factors.mean(axis=1)
        F0 = np.empty((K, b - a))
        for j, m in enumerate(range(a, b)):                    # align by calendar month
            F0[:, j] = prev.factors[:, m - prev.first] if prev.first <= m < prev.t else mean
        G0 = prev.gamma
    t0 = time.perf_counter()
    f = als.fit(Q[a:b], W[a:b], n[a:b], K, path.alpha, G0, F0, tol=tol, max_iter=max_iter)
    sec = time.perf_counter() - t0
    if not f.converged:
        raise als.FitFailed(f"month position {t}: no convergence after {f.iterations} iterations "
                            f"(last change {f.last_change:.3g} > {tol})")
    try:
        p, Ay = als.payoffs(f.gamma, f.factors, Q[a:b], W[a:b], K, path.alpha)
    except np.linalg.LinAlgError as e:                         # a deterministic property of this fit, not a technical incident
        raise als.FitFailed(f"month position {t}: singular system in the factor-portfolio payoffs: {e}") from e
    return MonthFit(t, a, f.gamma, f.factors, p, f.iterations, f.last_change, f.converged, f.start, sec,
                    float(np.max(np.abs(p - Ay))))
