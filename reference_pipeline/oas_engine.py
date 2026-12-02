"""
Option-adjusted spread and spread duration.

WHAT KPP SAY, AND WHY THIS FILE EXISTS.
  Appendix A: "Spread is the option-adjusted spread of the bond."
  Appendix A: "Duration is the derivative of the bond value to the credit
  spread divided by the bond value and is calculated by the data vendor's
  proprietary pricing model."

So the QUANTITY is stated and the METHOD is not reproducible: ICE computed it.
Everything below is a reconstruction, a construction choice, not an
extraction. Four of the 29 characteristics depend on it: Spread, Duration,
Mom. 6m log(Spread) and Spread-to-D2D.

DEFINITIONS USED HERE.
  OAS is the constant spread s, added to every short rate in an arbitrage-free
  short-rate lattice, that makes the model value of the bond's call-adjusted
  cash flows equal its observed market price. For a bond with no embedded
  option the lattice is irrelevant and the OAS collapses exactly to the
  z-spread, the constant spread over the zero curve that reprices the bond.
  That identity is the first self-test below.

  Spread duration is -(1/P) dP/ds, computed by bumping s by one basis point up
  and down and repricing through the same lattice, so the call is revalued at
  both bumps. KPP's own words carry no minus sign; dP/ds is negative, so the
  minus makes the number positive, which is the universal convention. The sign
  is ours and is recorded as such.

THE LATTICE.
  Hull-White one factor, dr = (theta(t) - a*r) dt + sigma dW, on a trinomial
  tree built by Hull and White's own two-stage procedure: stage one builds a
  symmetric tree for x with x(0) = 0, stage two displaces it by alpha(t) so
  that it reprices the observed zero curve exactly. The arbitrage-free fit to
  the curve is what makes the OAS comparable across bonds and months.

  a and sigma cannot be calibrated here because no swaption volatility surface
  is on disk. They are set to a = 0.05 and sigma = 0.01 and run as a
  sensitivity. This is a construction choice. Note that a and sigma affect ONLY
  the value of the embedded call: for a bullet the OAS is invariant to both,
  which self-test 1 verifies numerically.

Run the self-test:  python3 reference_pipeline/oas_engine.py
"""
from __future__ import annotations

import numpy as np


def _bisect(f, lo: float, hi: float, n: int = 100) -> float:
    """Plain bisection. No scipy dependency: the rest of this file is numpy only."""
    flo = f(lo)
    for _ in range(n):
        mid = 0.5 * (lo + hi)
        fm = f(mid)
        if (fm > 0) == (flo > 0):
            lo, flo = mid, fm
        else:
            hi = mid
    return 0.5 * (lo + hi)

# Lattice parameters.
A_MEANREV = 0.05
SIGMA_SHORT = 0.01
DT = 0.5          # years per step of the default lattice (semi-annual and annual
                  # payers); build_oas.py builds a quarter-year lattice for quarterly
                  # payers and a one-month lattice for monthly payers


# ---------------------------------------------------------------- cash flows
def cashflows(coupon_pct: float, years_to_maturity: float,
              freq: int = 2, face: float = 100.0):
    """
    Times in years and amounts per `face` of a fixed-rate bullet bond.

    `freq` is the number of coupons per year (1, 2, 4 or 12). Coupons fall
    every 1/freq years and each pays the annual coupon divided by freq.
    build_oas.py passes each bond's own FISD frequency; the default of 2 is
    the treatment for a bond whose FISD code is not a payment count. This
    engine computes no accrued interest: prices are clean.

    The last flow carries the principal. Times are measured forward from the
    valuation date, so the first coupon falls at 1/freq. This is the standard
    simplification of assuming the bond is valued on a coupon date; it is
    exact for the spread level and is a construction choice for accrued interest.
    """
    n = max(int(round(years_to_maturity * freq)), 1)
    t = np.arange(1, n + 1) / freq
    c = np.full(n, face * coupon_pct / 100.0 / freq)
    c[-1] += face
    return t, c


def zero_rates(curve_pct: np.ndarray, t: np.ndarray) -> np.ndarray:
    """
    Continuously compounded zero rates at times t, from a monthly curve.

    `curve_pct` is the Liu-Wu m1..m360 row in PER CENT for that date. Linear
    interpolation in maturity, which is what the curve's own monthly grid
    supports; anything smoother would invent structure between the knots.
    """
    m = np.arange(1, len(curve_pct) + 1) / 12.0
    r = np.interp(t, m, np.asarray(curve_pct, dtype=float) / 100.0)
    return r


def price_from_ytm(t: np.ndarray, c: np.ndarray, ytm: float, freq: int = 2) -> float:
    """Clean price from a yield to maturity quoted with `freq` compounding."""
    return float(np.sum(c / (1.0 + ytm / freq) ** (freq * t)))


def z_spread(t, c, curve_pct, price: float) -> float:
    """
    The constant spread over the zero curve that reprices the bond.

    This is the no-option benchmark and the starting point for the OAS solve.
    """
    r = zero_rates(curve_pct, t)

    def f(s):
        return float(np.sum(c * np.exp(-(r + s) * t))) - price

    return _bisect(f, -0.20, 2.0)


# -------------------------------------------------------------- Hull-White
class HullWhiteTree:
    """
    Trinomial Hull-White tree fitted to one zero curve.

    Built once per month and reused for every bond priced in that month, which
    is what makes the panel-wide build tractable: the curve is the same for all
    of them, only the cash flows and call schedules differ.
    """

    def __init__(self, curve_pct, n_steps: int, dt: float = DT,
                 a: float = A_MEANREV, sigma: float = SIGMA_SHORT):
        self.dt, self.a, self.sigma, self.n = dt, a, sigma, n_steps
        dx = sigma * np.sqrt(3.0 * dt)
        self.dx = dx
        jmax = int(np.ceil(0.1835 / (a * dt)))
        self.jmax = jmax
        self.j = np.arange(jmax, -jmax - 1, -1)          # high rate first
        nj = len(self.j)

        # Stage one: branching probabilities on the symmetric x tree.
        M = -a * dt
        jj = self.j.astype(float)
        pu = np.empty(nj); pm = np.empty(nj); pd = np.empty(nj)
        mid = (self.j != jmax) & (self.j != -jmax)
        x = jj[mid] * M
        pu[mid] = 1.0 / 6 + (jj[mid] ** 2 * M ** 2 + x) / 2
        pm[mid] = 2.0 / 3 - jj[mid] ** 2 * M ** 2
        pd[mid] = 1.0 / 6 + (jj[mid] ** 2 * M ** 2 - x) / 2
        top = self.j == jmax                              # branch down
        x = jj[top] * M
        pu[top] = 7.0 / 6 + (jj[top] ** 2 * M ** 2 + 3 * x) / 2
        pm[top] = -1.0 / 3 - jj[top] ** 2 * M ** 2 - 2 * x
        pd[top] = 1.0 / 6 + (jj[top] ** 2 * M ** 2 + x) / 2
        bot = self.j == -jmax                             # branch up
        x = jj[bot] * M
        pu[bot] = 1.0 / 6 + (jj[bot] ** 2 * M ** 2 - x) / 2
        pm[bot] = -1.0 / 3 - jj[bot] ** 2 * M ** 2 + 2 * x
        pd[bot] = 7.0 / 6 + (jj[bot] ** 2 * M ** 2 - 3 * x) / 2
        self.pu, self.pm, self.pd = pu, pm, pd

        # Successor index of the MIDDLE branch, as a position in self.j.
        succ = np.arange(nj)
        succ[top] = np.where(self.j == jmax - 1)[0][0]
        succ[bot] = np.where(self.j == -jmax + 1)[0][0]
        self.succ_mid = succ

        # Stage two: alpha(t) from Arrow-Debreu prices, so the tree reprices
        # the observed discount factors exactly.
        # P[k] is the observed discount factor to time (k+1)*dt, so Hull and
        # White's P_{m+1} = P(0, (m+1)dt) is P[m], NOT P[m+1]. Getting that
        # index wrong shifts the whole curve by one step and shows up as a
        # bullet bond whose OAS differs from its z-spread, which self-test 1
        # is there to catch. It did catch it.
        tt = np.arange(1, n_steps + 2) * dt
        rr = zero_rates(curve_pct, tt)
        P = np.exp(-rr * tt)                              # discount factors
        alpha = np.zeros(n_steps)
        Q = np.zeros((n_steps, nj))
        Q[0, self.j == 0] = 1.0
        for i in range(n_steps):
            xi = self.j * dx
            alpha[i] = (np.log(np.sum(Q[i] * np.exp(-xi * dt))) - np.log(P[i])) / dt
            if i + 1 < n_steps:
                r_i = alpha[i] + xi
                disc = np.exp(-r_i * dt) * Q[i]
                nxt = np.zeros(nj)
                np.add.at(nxt, np.clip(succ - 1, 0, nj - 1), disc * pu)
                np.add.at(nxt, succ, disc * pm)
                np.add.at(nxt, np.clip(succ + 1, 0, nj - 1), disc * pd)
                Q[i + 1] = nxt
        self.alpha = alpha
        self.short_rate = alpha[:, None] + (self.j * dx)[None, :]   # (n_steps, nj)

    def price(self, cf_by_step: np.ndarray, call_price_by_step: np.ndarray,
              spread: float) -> np.ndarray:
        """
        Value bonds by backward induction at (short rate + spread).

        cf_by_step          (n_bonds, n_steps) cash flow paid AT the end of
                            each step, per 100 face.
        call_price_by_step  (n_bonds, n_steps) issuer call price in effect at
                            the end of that step, or np.inf where not callable.
                            The issuer calls when continuation value exceeds
                            the call price, which caps the bondholder's value.
        spread              the constant spread being solved for.

        Returns one value per bond at time zero.
        """
        nb, ns = cf_by_step.shape
        nj = len(self.j)
        V = np.zeros((nb, nj))
        disc = np.exp(-(self.short_rate + spread) * self.dt)        # (ns, nj)
        su, sm, sd = self.succ_mid - 1, self.succ_mid, self.succ_mid + 1
        su = np.clip(su, 0, nj - 1); sd = np.clip(sd, 0, nj - 1)
        for i in range(ns - 1, -1, -1):
            cont = (self.pu * V[:, su] + self.pm * V[:, sm] + self.pd * V[:, sd])
            V = (cont + cf_by_step[:, i][:, None]) * disc[i][None, :]
            cp = call_price_by_step[:, i][:, None]
            V = np.minimum(V, cp)          # issuer calls when it is cheaper
        return V[:, self.j == 0].ravel()


def solve_oas(tree: HullWhiteTree, cf_by_step, call_by_step, market_price,
              lo=-0.10, hi=1.50) -> np.ndarray:
    """
    One OAS per bond, by bisection on the vectorised pricer.

    Bisection rather than Brent because the pricer is vectorised across bonds:
    50 bisection steps on the whole cross-section is far cheaper than a
    per-bond root find, and 50 steps on [-0.10, 1.50] resolves to 1.4e-15.
    """
    nb = cf_by_step.shape[0]
    lo = np.full(nb, lo, dtype=float)
    hi = np.full(nb, hi, dtype=float)
    mp = np.asarray(market_price, dtype=float)
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        # price takes a scalar spread; evaluate the whole vector by grouping
        # on the current midpoints is not possible, so step the bisection with
        # a per-bond spread by temporarily widening the pricer.
        pv = _price_vector_spread(tree, cf_by_step, call_by_step, mid)
        too_cheap = pv > mp        # model price too high -> spread too low
        lo = np.where(too_cheap, mid, lo)
        hi = np.where(too_cheap, hi, mid)
    return 0.5 * (lo + hi)


def _price_vector_spread(tree: HullWhiteTree, cf_by_step, call_by_step,
                         spread_vec) -> np.ndarray:
    """Same backward induction as HullWhiteTree.price, one spread per bond."""
    nb, ns = cf_by_step.shape
    nj = len(tree.j)
    V = np.zeros((nb, nj))
    su, sm, sd = tree.succ_mid - 1, tree.succ_mid, tree.succ_mid + 1
    su = np.clip(su, 0, nj - 1); sd = np.clip(sd, 0, nj - 1)
    s = np.asarray(spread_vec, dtype=float)[:, None]
    for i in range(ns - 1, -1, -1):
        cont = (tree.pu * V[:, su] + tree.pm * V[:, sm] + tree.pd * V[:, sd])
        disc = np.exp(-(tree.short_rate[i][None, :] + s) * tree.dt)
        V = (cont + cf_by_step[:, i][:, None]) * disc
        V = np.minimum(V, call_by_step[:, i][:, None])
    return V[:, tree.j == 0].ravel()


def spread_duration(tree: HullWhiteTree, cf_by_step, call_by_step, oas,
                    bump: float = 1e-4) -> np.ndarray:
    """
    -(1/P) dP/ds by central difference, one basis point either side.

    The call is revalued at both bumps, which is exactly what makes this a
    SPREAD duration of an option-embedded bond rather than a modified duration.
    """
    up = _price_vector_spread(tree, cf_by_step, call_by_step, np.asarray(oas) + bump)
    dn = _price_vector_spread(tree, cf_by_step, call_by_step, np.asarray(oas) - bump)
    p0 = _price_vector_spread(tree, cf_by_step, call_by_step, np.asarray(oas))
    return -(up - dn) / (2 * bump) / p0


def to_step_grid(t, c, n_steps: int, dt: float = DT):
    """Put one bond's cash flows on the lattice's own time grid."""
    cf = np.zeros(n_steps)
    idx = np.clip(np.round(np.asarray(t) / dt).astype(int) - 1, 0, n_steps - 1)
    np.add.at(cf, idx, np.asarray(c))
    return cf


# ------------------------------------------------------------------- tests
def _self_test() -> None:
    flat = np.full(360, 4.0)                    # flat 4 per cent zero curve
    t, c = cashflows(coupon_pct=6.0, years_to_maturity=10.0)
    r = zero_rates(flat, t)
    price = float(np.sum(c * np.exp(-(r + 0.02) * t)))     # true spread 200 bp

    # 1. no call: the OAS must equal the z-spread, and must not depend on the
    #    lattice parameters at all.
    zs = z_spread(t, c, flat, price)
    assert abs(zs - 0.02) < 1e-8, zs
    ns = int(round(10.0 / DT))
    cf = to_step_grid(t, c, ns)[None, :]
    nocall = np.full((1, ns), np.inf)
    for a, sig in ((0.05, 0.01), (0.20, 0.03), (0.01, 0.005)):
        tree = HullWhiteTree(flat, ns, a=a, sigma=sig)
        oas = solve_oas(tree, cf, nocall, [price])[0]
        assert abs(oas - 0.02) < 5e-5, (a, sig, oas)
    print("  [1/5] bullet: OAS = z-spread = 200.0 bp, and invariant to a and sigma   OK")

    # 2. the fitted tree reprices the curve. Value a zero-spread riskless bond
    #    of the same maturity and compare with the discount factor.
    tree = HullWhiteTree(flat, ns)
    zc = np.zeros(ns); zc[-1] = 100.0
    v = _price_vector_spread(tree, zc[None, :], np.full((1, ns), np.inf), [0.0])[0]
    target = 100 * np.exp(-0.04 * 10.0)
    assert abs(v - target) / target < 2e-4, (v, target)
    print(f"  [2/5] tree reprices the curve: {v:.4f} against {target:.4f}            OK")

    # 3. a call can only reduce the bondholder's value, so for the same market
    #    price the OAS of a callable bond is BELOW its nominal z-spread.
    callp = np.full((1, ns), np.inf)
    callp[0, int(5.0 / DT):] = 100.0            # callable at par from year 5
    tree = HullWhiteTree(flat, ns)
    oas_c = solve_oas(tree, cf, callp, [price])[0]
    assert oas_c < zs, (oas_c, zs)
    print(f"  [3/5] callable at par from year 5: OAS {1e4*oas_c:6.1f} bp is below "
          f"the z-spread {1e4*zs:6.1f} bp   OK")

    # 4. spread duration of the bullet must match its analytic modified
    #    duration under continuous compounding, which is the weighted average
    #    time to the cash flows.
    sd = spread_duration(tree, cf, nocall, [zs])[0]
    w = c * np.exp(-(r + zs) * t)
    analytic = float(np.sum(w * t) / np.sum(w))
    assert abs(sd - analytic) < 0.02, (sd, analytic)
    print(f"  [4/5] bullet spread duration {sd:.4f} against analytic {analytic:.4f}  OK")

    # 5. the call shortens duration: an issuer that can refinance caps the
    #    upside, so spread duration must fall.
    sd_c = spread_duration(tree, cf, callp, [oas_c])[0]
    assert sd_c < sd, (sd_c, sd)
    print(f"  [5/5] callable spread duration {sd_c:.4f} is below the bullet "
          f"{sd:.4f}    OK")
    print("\n  all self-tests passed")


if __name__ == "__main__":
    _self_test()
