"""Synthetic panels for the local tests. They hold no bond data and no measured score."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C, data

NAMES = ["spread_dur", "oas", "bond_vol_m", "fce_val", "c5", "c6", "c7", "c8", "c9", "c10"]
SMALL = C.Calendar(first_month="2003-08", n_init=36, warmup=3, scored=8)       # 36 + 3 + 8 + 1 = 48 months


def frames(calendar: C.Calendar = SMALL, n_bonds: int = 90, extra_months: int = 0, seed: int = 1, n_factors: int = 2,
           alpha_scale: float = 0.0, noise: float = 0.02, n_chars: int = 10):
    """(ranked, unranked) frames in the layout of the two prepared files. Bonds enter and leave; returns follow a factor model
    in duration-spread scaled units, with a characteristic-based alpha when alpha_scale > 0."""
    rng = np.random.default_rng(seed)
    names = NAMES[:n_chars]
    T = calendar.n_months + extra_months
    months = pd.period_range(calendar.first_month, periods=T, freq="M")
    L = n_chars + 1
    Gb = np.linalg.qr(rng.normal(size=(L, n_factors)))[0]
    Ga = rng.normal(size=L); Ga -= Gb @ (Gb.T @ Ga); Ga *= alpha_scale / max(np.linalg.norm(Ga), 1e-12)
    fmean = rng.normal(0.02, 0.01, size=n_factors)
    life = rng.integers(0, max(1, T // 3), size=n_bonds), rng.integers(T // 2, T + 1, size=n_bonds)
    life[0][: n_bonds // 2] = 0; life[1][: n_bonds // 2] = T        # half of the bonds are present throughout
    base = rng.normal(size=(n_bonds, n_chars))
    rows_r, rows_u = [], []
    for t, m in enumerate(months):
        alive = np.where((life[0] <= t) & (t < life[1]))[0]
        if t % 7 == 3:                                          # some bonds skip a month and come back
            alive = alive[alive % 5 != 0]
        x = base[alive] + 0.3 * rng.normal(size=(len(alive), n_chars))
        raw = x.copy()
        raw[:, 0] = np.exp(0.3 * x[:, 0]) * 4.0                 # spread duration, years
        raw[:, 1] = np.exp(0.5 * x[:, 1]) * 0.012               # decimal spread
        raw[:, 2] = np.exp(0.6 * x[:, 2]) * 0.012               # 24-month volatility (some below the 0.01 floor)
        raw[:, 3] = np.round(np.exp(0.8 * x[:, 3]) * 500.0)     # amount outstanding
        rk = data.rank_scale(raw)
        Z = np.column_stack([rk, np.ones(len(alive))])
        f = fmean + rng.normal(0, 0.03, size=n_factors)
        den = np.maximum(C.DTS_FACTOR * raw[:, 0] * raw[:, 1], C.DTS_FLOOR)
        y = Z @ Ga + (Z @ Gb) @ f + noise * rng.normal(size=len(alive))
        date = m.to_timestamp(how="end").normalize()
        ids = [f"B{b:04d}" for b in alive]
        fr = pd.DataFrame(rk, columns=names); fr.insert(0, "date", date); fr.insert(0, "cusip", ids)
        fr["r_exc"] = y * den; fr["scale_den"] = den
        fu = pd.DataFrame(raw, columns=names); fu.insert(0, "date", date); fu.insert(0, "cusip", ids)
        rows_r.append(fr); rows_u.append(fu)
    return pd.concat(rows_r, ignore_index=True), pd.concat(rows_u, ignore_index=True)


def cut(frame: pd.DataFrame, calendar: C.Calendar) -> pd.DataFrame:
    """What the loader does with its date filter: keep the calendar's months only."""
    months = pd.period_range(calendar.first_month, periods=calendar.n_months, freq="M")
    end = months[-1].to_timestamp(how="end").normalize()
    return frame[frame["date"] <= end].reset_index(drop=True)


def panel(calendar: C.Calendar = SMALL, **kw) -> data.Panel:
    rk, un = frames(calendar, **kw)
    return data.build_panel(cut(rk, calendar), cut(un, calendar), calendar, seal_last=True, n_chars=None,
                            fingerprint={"synthetic": True, "seed": kw.get("seed", 1), "kw": repr(sorted(kw.items()))})
