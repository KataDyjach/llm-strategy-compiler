"""The panel the evaluator reads, its two characteristic transformations, three return divisors and managed portfolios.

Rows are the bond-months of the reference's prepared panel (Oracle 1, after its complete-case, duration and spread filters).
The eligibility mask is this set of rows and is the same for every configuration (page 5: "conditional on the Oracle 1
universe"). Rows after the calendar's last month are removed by the read filter and never reach the program's arrays (each
input file is stored as one block, so the file reader itself passes over them). In search mode the return of the last month
kept is replaced by NaN, so that no calculation can use it (page 6: December's return is omitted)."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C


def clipped_z(x: np.ndarray, method: str = C.Z_PERCENTILE_METHOD) -> np.ndarray:
    """Page 2. One month, bonds in rows, characteristics in columns: clip each column at its 1st and 99th percentiles (linear
    interpolation), subtract the mean of the clipped values, divide by their population standard deviation; a column whose
    clipped values do not vary becomes zero. "Do not vary" is tested on the values themselves (largest equals smallest),
    because the computed standard deviation of identical numbers can be a rounding-size positive number, not zero."""
    x = np.asarray(x, dtype=float)
    lo, hi = np.percentile(x, C.Z_CLIP, axis=0, method=method)
    c = np.clip(x, lo, hi)
    mu = c.mean(axis=0)
    sd = c.std(axis=0, ddof=0)
    out = np.zeros_like(c)
    ok = (c.max(axis=0) > c.min(axis=0)) & (sd > 0)
    out[:, ok] = (c[:, ok] - mu[ok]) / sd[ok]
    return out


def rank_scale(x: np.ndarray) -> np.ndarray:
    """The reference rank formula, (average-tie rank - 1) / (largest rank - 1) - 0.5 (reference_pipeline/utils.py
    cross_sectional_rank_scale). Used by the tests to confirm that the ranked file is the rank of the unranked file."""
    r = pd.DataFrame(np.asarray(x, dtype=float)).rank(method="average").to_numpy()
    return (r - 1.0) / (r.max(axis=0) - 1.0) - 0.5


@dataclass
class Panel:
    months: pd.PeriodIndex                 # T calendar months, consecutive
    offsets: np.ndarray                    # T + 1 row offsets; month t is rows offsets[t]:offsets[t+1]
    bond: np.ndarray                       # row -> position in `bonds`
    bonds: np.ndarray                      # identifiers
    chars: list                            # characteristic names, in instrument order (the constant is added last)
    raw: np.ndarray                        # rows x L-1 lagged raw characteristic values
    ranked: np.ndarray                     # rows x L-1 reference ranks
    r_exc: np.ndarray                      # raw excess return of the row's month (NaN in a sealed month)
    amount: np.ndarray                     # amount outstanding known at formation (lagged fce_val)
    den_dts: np.ndarray                    # max(0.25, 4.25 x spread duration x decimal spread)
    den_vol: np.ndarray                    # max(0.01, lagged 24-month volatility)
    fingerprint: dict = field(default_factory=dict)
    sealed_from: int | None = None         # first month position whose return is hidden
    _cache: dict = field(default_factory=dict, repr=False)

    @property
    def T(self): return len(self.months)
    @property
    def L(self): return len(self.chars) + 1

    def rows(self, t): return slice(int(self.offsets[t]), int(self.offsets[t + 1]))

    def instruments(self, transform: str) -> np.ndarray:
        """rows x L instrument matrix: the transformed characteristics and a constant of one (page 2)."""
        key = ("Z", transform)
        if key not in self._cache:
            if transform == "cross_sectional_rank":
                z = self.ranked
            elif transform == "clipped_z_score":
                z = np.empty_like(self.raw)
                for t in range(self.T):
                    s = self.rows(t)
                    z[s] = clipped_z(self.raw[s])
            else:
                raise ValueError(f"unknown characteristic transformation {transform!r}")
            self._cache[key] = np.column_stack([z, np.ones(len(z))])
        return self._cache[key]

    def divisor(self, scaling: str) -> np.ndarray:
        if scaling == "duration_spread":
            return self.den_dts
        if scaling == "historical_volatility":
            return self.den_vol
        if scaling == "none":
            key = ("one",)
            if key not in self._cache:
                self._cache[key] = np.ones(len(self.r_exc))
            return self._cache[key]
        raise ValueError(f"unknown return scaling {scaling!r}")

    def managed(self, transform: str, scaling: str):
        """Q (T, L) = Z_t' y_t / N_t, W (T, L, L) = Z_t' Z_t / N_t, n (T,) = N_t, with y the scaled excess return.
        A month whose returns are hidden has NaN in Q."""
        key = ("QW", transform, scaling)
        if key not in self._cache:
            Z = self.instruments(transform)
            y = self.r_exc / self.divisor(scaling)
            wkey = ("W", transform)
            if wkey not in self._cache:
                W = np.empty((self.T, self.L, self.L))
                for t in range(self.T):
                    z = Z[self.rows(t)]
                    W[t] = z.T @ z / len(z)
                self._cache[wkey] = W
            Q = np.empty((self.T, self.L))
            n = np.empty(self.T)
            for t in range(self.T):
                s = self.rows(t)
                n[t] = s.stop - s.start
                Q[t] = Z[s].T @ y[s] / n[t]
            self._cache[key] = (Q, self._cache[wkey], n)
        return self._cache[key]


def build_panel(ranked: pd.DataFrame, unranked: pd.DataFrame, calendar: C.Calendar, seal_last: bool = True,
                n_chars: int | None = C.N_CHARACTERISTICS, fingerprint: dict | None = None) -> Panel:
    """Check the two frames against each other and assemble the arrays. Stops on any mismatch."""
    for name, f in (("ranked", ranked), ("unranked", unranked)):
        if f.duplicated(["cusip", "date"]).any():
            raise ValueError(f"{name} panel: duplicate (cusip, month) keys")
    ranked = ranked.sort_values(["date", "cusip"], kind="stable").reset_index(drop=True)
    unranked = unranked.sort_values(["date", "cusip"], kind="stable").reset_index(drop=True)
    if len(ranked) != len(unranked) or not (ranked["cusip"].to_numpy() == unranked["cusip"].to_numpy()).all() \
            or not (ranked["date"].to_numpy() == unranked["date"].to_numpy()).all():
        raise ValueError("the ranked and unranked panels do not hold the same (cusip, month) keys")
    chars = [c for c in unranked.columns if c not in ("cusip", "date")]
    if n_chars is not None and len(chars) != n_chars:
        raise ValueError(f"expected {n_chars} characteristics, found {len(chars)}")
    need = set(chars) | {"r_exc", "scale_den"}
    if need - set(ranked.columns):
        raise ValueError(f"ranked panel lacks {sorted(need - set(ranked.columns))}")
    for col in ("spread_dur", "oas", "bond_vol_m", "fce_val"):
        if col not in chars:
            raise ValueError(f"unranked panel lacks {col}")
    period = pd.PeriodIndex(ranked["date"], freq="M")
    months = pd.period_range(calendar.first_month, periods=calendar.n_months, freq="M")
    present = period.unique().sort_values()
    if len(present) != len(months) or not (present == months).all():
        raise ValueError(f"panel months {present[0]}..{present[-1]} ({len(present)}) are not the {len(months)} consecutive "
                         f"months {months[0]}..{months[-1]}")
    codes = months.get_indexer(period)
    offsets = np.searchsorted(codes, np.arange(len(months) + 1))
    raw = unranked[chars].to_numpy(dtype=float)
    rk = ranked[chars].to_numpy(dtype=float)
    if not (np.isfinite(raw).all() and np.isfinite(rk).all()):
        raise ValueError("a characteristic value is missing: the panel is not complete-case")
    r_exc = ranked["r_exc"].to_numpy(dtype=float).copy()
    sealed_from = None
    if seal_last:                                              # hide the last month's return BEFORE any check looks at it:
        sealed_from = len(months) - 1                          # whether that return exists must not matter (page 6)
        r_exc[offsets[sealed_from]:] = np.nan
    needed = r_exc if sealed_from is None else r_exc[: offsets[sealed_from]]
    if not np.isfinite(needed).all():
        raise ValueError("a return needed for the score is missing")
    den_dts = np.maximum(C.DTS_FACTOR * unranked["spread_dur"].to_numpy(dtype=float) * unranked["oas"].to_numpy(dtype=float),
                         C.DTS_FLOOR)
    stored = ranked["scale_den"].to_numpy(dtype=float)
    if not np.allclose(den_dts, stored, rtol=1e-12, atol=0.0):
        raise ValueError("the duration-spread divisor rebuilt from raw values differs from the stored scale_den")
    den_vol = np.maximum(unranked["bond_vol_m"].to_numpy(dtype=float), C.VOL_FLOOR)
    bonds, bond = np.unique(ranked["cusip"].to_numpy(dtype=str), return_inverse=True)
    return Panel(months=months, offsets=offsets, bond=bond, bonds=bonds, chars=chars, raw=raw, ranked=rk, r_exc=r_exc,
                 amount=unranked["fce_val"].to_numpy(dtype=float), den_dts=stored.copy(), den_vol=den_vol,
                 fingerprint=fingerprint or {}, sealed_from=sealed_from)


def load_search_panel(root: Path | None = None, calendar: C.Calendar = C.SEARCH,
                      ranked_file: str = C.PANEL_RANKED, unranked_file: str = C.PANEL_UNRANKED,
                      n_chars: int | None = C.N_CHARACTERISTICS) -> Panel:
    """Keep the search months only (page 6): rows after the calendar's last month are dropped by the read filter, and the
    return of the last month kept is hidden. n_chars is 29 for the real files; the tests pass None for synthetic files."""
    root = Path(root or C.ROOT)
    months = pd.period_range(calendar.first_month, periods=calendar.n_months, freq="M")
    if months[-1] > pd.Period(C.SEARCH_LAST_MONTH, freq="M"):
        raise ValueError(f"the calendar ends in {months[-1]}; files are read for the search period only (to {C.SEARCH_LAST_MONTH}). "
                         "The later period is sealed.")
    end = months[-1].to_timestamp(how="end").normalize()
    flt = [("date", "<=", end)]
    fp = {"ranked_file": ranked_file, "ranked_sha256": C.sha256_file(root / ranked_file),
          "unranked_file": unranked_file, "unranked_sha256": C.sha256_file(root / unranked_file),
          "first_month": str(months[0]), "last_month": str(months[-1]), "return_hidden_from": str(months[-1])}
    un = pd.read_parquet(root / unranked_file, filters=flt)
    chars = [c for c in un.columns if c not in ("cusip", "date")]
    rk = pd.read_parquet(root / ranked_file, columns=["cusip", "date"] + chars + ["r_exc", "scale_den"], filters=flt)
    return build_panel(rk, un, calendar, seal_last=True, n_chars=n_chars, fingerprint=fp)


def data_fingerprint(panel: Panel) -> str:
    import hashlib, json
    return hashlib.sha256(json.dumps(panel.fingerprint, sort_keys=True).encode()).hexdigest()
