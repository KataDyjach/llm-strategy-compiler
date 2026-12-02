"""Spread membership and weights, dollar smoothing, trading costs, score and rounding (protocol pages 3, 4, 7, 9, 16)."""
import math

import numpy as np
import pytest

from llm_pipeline.stage3_search.evaluator import config as C, portfolio as P


class Book:
    """A hand-made panel: per month the eligible bonds (positions) and their raw excess returns."""
    def __init__(self, months):
        self.bonds = np.arange(1 + max(max(b) for b, _ in months))
        self._months = months
        self.r_exc = np.concatenate([np.asarray(r, dtype=float) for _, r in months])
        self._off = np.cumsum([0] + [len(b) for b, _ in months])
    def rows(self, t): return slice(int(self._off[t]), int(self._off[t + 1]))


def tgt(t, bonds, scaled, divisor):
    scaled, divisor = np.asarray(scaled, dtype=float), np.asarray(divisor, dtype=float)
    return P.MonthTarget(t, np.asarray(bonds), scaled, scaled / divisor, divisor)


# ---------------------------------------------------------------- page 16: two tests for trading costs under smoothing
def test_changing_divisor_dollar_first_and_scaled_first():
    panel = Book([([0], [0.0]), ([0], [0.0]), ([0], [0.0])])
    targets = [tgt(0, [0], [1.0], [2.0]), tgt(1, [0], [1.0], [1.0]), tgt(2, [0], [1.0], [1.0])]
    acc, hold = P.account(panel, targets, 0.7, keep_holdings=True)
    assert hold[0][2][0] == 0.5 and hold[1][2][0] == pytest.approx(0.65, abs=1e-15) and acc.trade[0] == pytest.approx(0.15, abs=1e-15)
    acc2, hold2 = P.account(panel, targets, 0.7, keep_holdings=True, order="scaled_first")
    assert hold2[0][2][0] == 0.5 and hold2[1][2][0] == pytest.approx(1.00, abs=1e-15) and acc2.trade[0] == pytest.approx(0.50, abs=1e-15)
    a0, b0 = P.account(panel, targets, 0.0), P.account(panel, targets, 0.0, order="scaled_first")     # both agree at zero smoothing
    np.testing.assert_array_equal(a0.trade, b0.trade); np.testing.assert_array_equal(a0.gross, b0.gross)


def test_exit_and_reentry():
    # month 1: long target 1; month 2: eligible, zero target; month 3: not eligible (exits); month 4: re-enters with target 1
    panel = Book([([0, 1], [0.0, 0.0]), ([0, 1], [0.0, 0.0]), ([1], [0.0]), ([0, 1], [0.0, 0.0]), ([0, 1], [0.0, 0.0])])
    targets = [tgt(0, [0, 1], [1.0, 0.0], [1.0, 1.0]), tgt(1, [0, 1], [0.0, 0.0], [1.0, 1.0]), tgt(2, [1], [0.0], [1.0]),
               tgt(3, [0, 1], [1.0, 0.0], [1.0, 1.0]), tgt(4, [0, 1], [1.0, 0.0], [1.0, 1.0])]
    acc, hold = P.account(panel, targets, 0.7, keep_holdings=True)
    pos = [dict(zip(b.tolist(), h.tolist())).get(0, 0.0) for _, b, h in hold][:4]
    np.testing.assert_allclose(pos, [1.0, 0.7, 0.0, 0.3], atol=1e-15)
    np.testing.assert_allclose(acc.trade[:3], [0.3, 0.7, 0.3], atol=1e-15)
    cost = C.COST_RATE * acc.trade[:3]                                    # the month 2 -> 3 exit is charged to month 2
    np.testing.assert_allclose(cost, [0.000567, 0.001323, 0.000567], atol=1e-15)
    np.testing.assert_allclose(acc.net[:3], -cost, atol=1e-18)            # zero returns: net = minus the charge


def test_first_book_is_free_and_ten_thousand_dollars_cost_18_90():
    panel = Book([([0], [0.01]), ([0], [0.02]), ([0], [0.0])])
    targets = [tgt(0, [0], [1.0], [1.0]), tgt(1, [0], [2.0], [1.0]), tgt(2, [0], [2.0], [1.0])]
    acc = P.account(panel, targets, 0.0)
    assert acc.gross[0] == 0.01 and acc.trade[0] == 1.0                   # month 0 pays only for the trade into month 1
    assert acc.net[0] == pytest.approx(0.01 - 0.00189) and acc.net[1] == pytest.approx(2 * 0.02 - 0.0)
    assert 10000 * C.COST_RATE == pytest.approx(18.90)


def test_trade_into_the_next_month_is_charged_to_the_earlier_month_and_the_last_return_is_not_used():
    r_last = [np.nan, np.nan]
    panel = Book([([0, 1], [0.01, -0.02]), ([0, 1], [0.03, 0.01]), ([0, 1], r_last)])
    targets = [tgt(0, [0, 1], [0.5, -0.5], [1.0, 1.0]), tgt(1, [0, 1], [0.5, -0.5], [1.0, 1.0]), tgt(2, [0, 1], [-0.5, 0.5], [1.0, 1.0])]
    acc = P.account(panel, targets, 0.0)
    assert len(acc.gross) == 2 and np.isfinite(acc.net).all()             # the last book only supplies the final cost
    np.testing.assert_allclose(acc.trade, [0.0, 2.0]); np.testing.assert_allclose(acc.gross, [0.015, 0.01])
    assert acc.net[1] == pytest.approx(0.01 - 2 * C.COST_RATE)


def test_gross_return_is_the_same_in_dollar_and_scaled_units_and_turnover_denominator():
    rng = np.random.default_rng(0)
    n = 6
    months, targets = [], []
    for t in range(5):
        den = rng.uniform(0.25, 3.0, n); raw = rng.normal(0, 0.02, n); w = rng.normal(0, 0.2, n)
        months.append((list(range(n)), raw)); targets.append(tgt(t, list(range(n)), w, den))
    panel = Book(months)
    acc, hold = P.account(panel, targets, 0.4, keep_holdings=True)
    for i in range(4):
        _, b, h = hold[i]
        den, raw = targets[i].divisor, panel.r_exc[panel.rows(i)]
        scaled_w, scaled_ret = h * den, raw / den                         # equivalent scaled weight x scaled return
        assert acc.gross[i] == pytest.approx(float(scaled_w @ scaled_ret), abs=1e-16)
        assert acc.exposure[i] == pytest.approx(np.abs(h).sum())
    # scaled-weight trade uses each date's divisor
    _, _, h0 = hold[0]; _, _, h1 = hold[1]
    assert acc.trade_scaled[0] == pytest.approx(np.abs(h1 * targets[1].divisor - h0 * targets[0].divisor).sum())


# ---------------------------------------------------------------- page 4: which bonds enter, how much to hold
def test_entry_fraction_thresholds_use_the_reference_percentile_and_include_ties():
    s = np.arange(1.0, 11.0)                                              # 10 bonds: 20th percentile 2.5, 80th 8.5
    assert P.reference_percentile(s, 20.0) == 2.5 and P.reference_percentile(s, 80.0) == 8.5
    none = np.zeros(10, dtype=bool)
    w, lm, sm, log = P.spread_scaled_targets(s, np.ones(10), none, none, "one_fifth", "equal", 0)
    assert lm.tolist() == [False] * 8 + [True, True] and sm.tolist() == [True, True] + [False] * 8
    np.testing.assert_allclose(w[lm], 0.5); np.testing.assert_allclose(w[sm], -0.5)
    assert w[lm].sum() == pytest.approx(1.0) and w[sm].sum() == pytest.approx(-1.0)
    tied = np.array([1.0, 2, 3, 4, 5, 6, 7, 9, 9, 9, 9, 10, 11, 12, 13.0])     # ties at the upper threshold all enter
    w, lm, sm, _ = P.spread_scaled_targets(tied, np.ones(15), np.zeros(15, bool), np.zeros(15, bool), "one_third", "equal", 0)
    hi = P.reference_percentile(tied, 100 - 100 / 3)
    assert lm.sum() == (tied >= hi).sum() and (tied[lm] >= hi).all()
    for name, q in (("one_tenth", 10.0), ("one_fifth", 20.0), ("one_third", 100 / 3)):
        x = np.random.default_rng(1).normal(size=300)
        _, lm, sm, _ = P.spread_scaled_targets(x, np.ones(300), np.zeros(300, bool), np.zeros(300, bool), name, "equal", 0)
        assert lm.sum() == (x >= P.reference_percentile(x, 100 - q)).sum() and sm.sum() == (x <= P.reference_percentile(x, q)).sum()
        assert abs(lm.mean() - q / 100) < 0.01


def test_reference_percentile_matches_the_pinned_reference_function():
    import importlib.util, sys
    path = C.ROOT / "reference_pipeline" / "utils.py"
    if not path.exists() or C.sha256_file(path) != C.REFERENCE_SHA256["reference_pipeline/utils.py"]:
        pytest.skip("reference_pipeline/utils.py is not the fingerprinted version")
    spec = importlib.util.spec_from_file_location("_ref_utils", path); u = importlib.util.module_from_spec(spec); spec.loader.exec_module(u)
    rng = np.random.default_rng(2)
    for n in (1, 2, 5, 37, 1000):
        x = rng.normal(size=n)
        for p in (0.0, 1.0, 10.0, 20.0, 100 / 3, 50.0, 200 / 3, 80.0, 90.0, 99.0, 100.0):
            assert P.reference_percentile(x, p) == u.matlab_prctile(x, p)
    H = rng.normal(size=(4, 60))
    a, da = P.ledoit_wolf_covariance(H); b, db = u.ledoit_wolf_covariance(H)
    np.testing.assert_array_equal(a, b); assert da == db
    m, S = H.mean(axis=1), np.cov(H)
    np.testing.assert_allclose(P.tangency_factor_weights(m, S)[0], u.tangency_weights(m, S), atol=1e-13)
    s = rng.normal(size=500)
    lo, hi = u.quintile_leg_masks(s)
    _, lm, sm, _ = P.spread_scaled_targets(s, np.ones(500), np.zeros(500, bool), np.zeros(500, bool), "one_fifth", "equal", 0)
    np.testing.assert_array_equal(lm, hi); np.testing.assert_array_equal(sm, lo)


def test_retention_buffer():
    s = np.arange(1.0, 101.0)                                             # percentiles: value v sits at v - 0.5
    none = np.zeros(100, dtype=bool)
    prev_long = none.copy(); prev_long[[76, 74, 5]] = True               # values 77, 75 and 6 were long last month
    prev_short = none.copy(); prev_short[[23, 25, 90]] = True            # values 24, 26 and 91 were short last month
    w, lm, sm, log = P.spread_scaled_targets(s, np.ones(100), prev_long, prev_short, "one_fifth", "equal", 5)
    # new longs need >= 80.5; an existing long stays down to the 75th percentile threshold (75.5)
    assert lm[80:].all() and lm[76] and not lm[74] and not lm[79] and not lm[75]
    assert sm[:20].all() and sm[23] and not sm[25] and not sm[20]
    assert sm[5] and not lm[5]                                            # a former long now in the short entry group switches sides
    assert lm[90] and not sm[90]
    assert log["kept_long"] == 1 and log["kept_short"] == 1
    w0, lm0, sm0, _ = P.spread_scaled_targets(s, np.ones(100), prev_long, prev_short, "one_fifth", "equal", 0)
    assert lm0.sum() == 20 and sm0.sum() == 20 and not lm0[76]            # zero buffer: no retention
    w10, lm10, _, _ = P.spread_scaled_targets(s, np.ones(100), prev_long, prev_short, "one_fifth", "equal", 10)
    assert lm10[76] and lm10[74]                                          # ten points: stays down to the 70th


def test_a_bond_assigned_to_both_sides_by_tied_thresholds_gets_neither():
    s = np.array([0.0] * 8 + [9.0, 9.0])                                  # 20th and 70th percentile thresholds are both 0
    prev_long = np.zeros(10, dtype=bool); prev_long[3] = True            # kept as a long (0 >= 0) and a short entry (0 <= 0)
    w, lm, sm, log = P.spread_scaled_targets(s, np.ones(10), prev_long, np.zeros(10, bool), "one_fifth", "equal", 10)
    assert log["both_sides"] == 1 and w[3] == 0.0 and not lm[3] and not sm[3]
    assert lm.sum() == 2 and sm.sum() == 7 and w[lm].sum() == pytest.approx(1.0) and w[sm].sum() == pytest.approx(-1.0)


def test_tied_thresholds_assign_to_neither_side_and_empty_side_fails():
    s = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    with pytest.raises(P.PortfolioFailed, match="empty"):                 # every bond is in both entry groups
        P.spread_scaled_targets(s, np.ones(6), np.zeros(6, bool), np.zeros(6, bool), "one_fifth", "equal", 0)
    s = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    w, lm, sm, log = P.spread_scaled_targets(s, np.ones(10), np.zeros(10, bool), np.zeros(10, bool), "one_fifth", "equal", 0)
    assert log["both_sides"] == 0 and sm.sum() == 5 and lm.sum() == 2
    with pytest.raises(P.PortfolioFailed, match="not finite"):
        P.spread_scaled_targets(np.array([1.0, np.nan, 3.0]), np.ones(3), np.zeros(3, bool), np.zeros(3, bool), "one_fifth", "equal", 0)


def test_amount_weights():
    s = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
    amt = np.array([100.0, 300.0, 1, 1, 1, 1, 1, 1, 600.0, 400.0])
    none = np.zeros(10, dtype=bool)
    w, lm, sm, log = P.spread_scaled_targets(s, amt, none, none, "one_fifth", "amount_outstanding", 0)
    np.testing.assert_allclose(w[[8, 9]], [0.6, 0.4]); np.testing.assert_allclose(w[[0, 1]], [-0.25, -0.75])
    # page 4 example: scaled weights 0.60 and 0.40 with divisors 2 and 1 give a long leg of 0.70 dollars
    assert (w[[8, 9]] / np.array([2.0, 1.0])).sum() == pytest.approx(0.70)
    # two bonds of equal face amount and different divisors: equal scaled weights, different dollar positions
    amt2 = amt.copy(); amt2[[8, 9]] = 500.0
    w2, *_ = P.spread_scaled_targets(s, amt2, none, none, "one_fifth", "amount_outstanding", 0)
    np.testing.assert_allclose(w2[[8, 9]], [0.5, 0.5])
    np.testing.assert_allclose(w2[[8, 9]] / np.array([2.0, 0.5]), [0.25, 1.0])
    # missing or non-positive amounts receive zero; a leg with no positive amount falls back to equal weights and logs it
    amt3 = amt.copy(); amt3[8] = np.nan; amt3[0] = 0.0; amt3[1] = -5.0
    w3, _, _, log3 = P.spread_scaled_targets(s, amt3, none, none, "one_fifth", "amount_outstanding", 0)
    assert w3[8] == 0.0 and w3[9] == 1.0
    np.testing.assert_allclose(w3[[0, 1]], [-0.5, -0.5]); assert log3.get("equal_weight_fallback_short") and "equal_weight_fallback_long" not in log3


# ---------------------------------------------------------------- pages 7 and 9: score and rounding
def test_sharpe_and_undefined_scores():
    x = np.array([0.01, 0.03, -0.02, 0.04, 0.00])
    assert P.sharpe(x) == pytest.approx(math.sqrt(12) * x.mean() / x.std(ddof=1), rel=1e-15)
    g = np.array([0.02, 0.03, -0.01, 0.05, 0.01])
    assert P.sharpe(x, g) == pytest.approx(math.sqrt(12) * x.mean() / g.std(ddof=1), rel=1e-15)
    for bad in (np.full(5, 0.01), np.array([0.01, np.nan, 0.02]), np.array([0.01]), np.array([0.01, np.inf, 0.0])):
        with pytest.raises(P.UndefinedScore):
            P.sharpe(bad)


def test_rounding_once_half_to_even_from_the_shortest_representation():
    assert P.millionths(0.6247005) == 624700 and P.millionths(0.6247015) == 624702     # page 16
    assert P.millionths(0.6247236999516689) == 624724 and P.millionths(-0.1159005) == -115900
    assert P.millionths(1.0000005) == 1000000 and P.millionths(1.0000015) == 1000002 and P.millionths(-0.0000004) == 0
    assert isinstance(P.millionths(0.5), int) and not isinstance(P.millionths(0.5), bool)
    with pytest.raises(P.UndefinedScore):
        P.millionths(float("nan"))


def test_normalised_turnover_and_its_undefined_value():
    """Page 7: trade from t to t+1 over gross dollar holdings at t; undefined when those holdings are zero."""
    panel = Book([([0, 1], [0.0, 0.0]), ([0, 1], [0.0, 0.0]), ([0, 1], [0.0, 0.0]), ([0, 1], [0.0, 0.0]), ([0, 1], [0.0, 0.0])])
    targets = [tgt(0, [0, 1], [1.0, -1.0], [1.0, 2.0]), tgt(1, [0, 1], [0.5, -1.0], [1.0, 2.0]), tgt(2, [0, 1], [0.0, 0.0], [1.0, 1.0]),
               tgt(3, [0, 1], [1.0, 0.0], [1.0, 1.0]), tgt(4, [0, 1], [1.0, 0.0], [1.0, 1.0])]
    acc = P.account(panel, targets, 0.0)
    np.testing.assert_allclose(acc.exposure, [1.5, 1.0, 0.0, 1.0]); np.testing.assert_allclose(acc.trade, [0.5, 1.0, 1.0, 0.0])
    np.testing.assert_allclose(acc.turnover[[0, 1, 3]], [0.5 / 1.5, 1.0, 0.0])
    assert np.isnan(acc.turnover[2])                                      # zero holdings at t: undefined, not zero and not infinite
    np.testing.assert_allclose(acc.cost, C.COST_RATE * acc.trade, atol=1e-18)


# ---------------------------------------------------------------- zero risk
def test_constant_returns_have_no_score_whatever_the_constant():
    for v in (0.1, 0.2, 0.3, 1 / 3, -0.1, 0.0, 1e-9, 7.0):
        with pytest.raises(P.UndefinedScore, match="do not vary"):
            P.sharpe(np.full(76, v))
    rng = np.random.default_rng(0)
    moving = rng.normal(0.01, 0.02, 76)
    with pytest.raises(P.UndefinedScore):                                 # a varying numerator over a constant denominator
        P.sharpe(moving, np.full(76, 0.1))
    assert math.isfinite(P.sharpe(np.full(76, 0.1), moving))              # a constant numerator over a varying denominator is defined
    one_ulp = np.full(76, 0.1); one_ulp[::2] = np.nextafter(0.1, 1.0)     # differences of one unit of resolution: no information
    with pytest.raises(P.UndefinedScore):
        P.sharpe(one_ulp)


def test_small_but_real_variation_keeps_its_score():
    rng = np.random.default_rng(1)
    for x in (0.1 + 1e-10 * rng.normal(size=76), 1e-10 * rng.normal(size=76), 1e6 + 1e-3 * rng.normal(size=76),
              np.r_[np.full(75, 0.1), 0.1 * (1 + 1e-11)], 1e-100 * rng.normal(size=76)):
        assert not P.no_dispersion(x)
        assert P.sharpe(x) == pytest.approx(math.sqrt(12) * x.mean() / x.std(ddof=1), rel=1e-12)
    assert P.no_dispersion(np.full(5, 0.3)) and P.no_dispersion(np.zeros(4)) and not P.no_dispersion(np.array([0.0, 1e-300]))


def test_flatness_is_a_range_of_at_most_1e_12_of_the_largest_absolute_value():
    """The flatness rule, its two sides, and the cases an 8-unit rule would let through."""
    assert C.FLAT_RELATIVE_RANGE == 1e-12
    for level in (1e-9, 0.1, 1.0, 5e6):
        assert P.no_dispersion(np.array([level, level * (1 + 5e-13)])) and not P.no_dispersion(np.array([level, level * (1 + 2e-12)]))
        assert P.no_dispersion(np.array([-level, -level * (1 + 5e-13)])) and not P.no_dispersion(np.array([-level, level]))
    rng = np.random.default_rng(3)
    parts = rng.uniform(0.0, 1.0, 40); parts *= 0.1 / parts.sum()        # 76 months whose return is the same sum taken in another order
    same_sum = np.array([float(np.sum(rng.permutation(parts))) for _ in range(76)])
    assert same_sum.max() > same_sum.min() and (same_sum.max() - same_sum.min()) < 1e-15       # equal up to summation order only
    with pytest.raises(P.UndefinedScore):
        P.sharpe(same_sum)
    noisy = 0.1 + 20 * np.finfo(float).eps * 0.1 * rng.integers(-1, 2, 76)                      # 20 units of resolution of noise
    with pytest.raises(P.UndefinedScore):
        P.sharpe(noisy)
    assert P.sample_covariance(noisy[None, :]).tolist() == [[0.0]]
    with pytest.raises(P.PortfolioFailed):
        P.tangency_factor_weights(noisy[None, :].mean(axis=1), P.sample_covariance(noisy[None, :]))
    big = 1e9 + 1e-6 * rng.normal(size=76)                               # the stated consequence: variation of one part in 10^15 is flat
    assert P.no_dispersion(big)


def test_ledoit_wolf_shrinkage_is_kept_as_configured_when_one_payoff_is_flat():
    """Z1: B leaves the covariance rule alone: the flat payoff gets exactly zero sample variance, and the Ledoit-Wolf
    estimate then shrinks towards the average variance as it does for any matrix."""
    rng = np.random.default_rng(4)
    H = np.vstack([rng.normal(0.01, 0.03, 60), np.full(60, 0.2) * (1 + 3e-13 * rng.integers(-1, 2, 60)), rng.normal(0.02, 0.05, 60)])
    lw, delta = P.ledoit_wolf_covariance(H)
    Xc = H - H.mean(axis=1, keepdims=True); Xc[1] = 0.0
    S = Xc @ Xc.T / 60
    assert S[1, 1] == 0.0 and 0 < delta <= 1
    np.testing.assert_allclose(lw, delta * (np.trace(S) / 3) * np.eye(3) + (1 - delta) * S, atol=1e-18)
    assert lw[1, 1] == pytest.approx(delta * np.trace(S) / 3) and lw[0, 1] == 0.0


def test_constant_factor_payoffs_have_exactly_zero_variance():
    const = np.full((1, 76), 0.1)
    assert np.var(const) > 0                                              # what the arithmetic gives: rounding, not risk
    assert P.sample_covariance(const).tolist() == [[0.0]] and P.ledoit_wolf_covariance(const)[0].tolist() == [[0.0]]
    for S in (P.sample_covariance(const), P.ledoit_wolf_covariance(const)[0], P.sample_covariance(const[:, -36:])):
        with pytest.raises(P.PortfolioFailed):                            # the 1% risk target cannot be reached
            P.tangency_factor_weights(const.mean(axis=1), S)
    rng = np.random.default_rng(2)
    H = np.vstack([rng.normal(0.01, 0.03, 60), np.full(60, 0.2), rng.normal(0.02, 0.05, 60)])     # the middle factor never moves
    S = P.sample_covariance(H)
    assert (S[1] == 0).all() and (S[:, 1] == 0).all()
    np.testing.assert_allclose(S[np.ix_([0, 2], [0, 2])], np.cov(H[[0, 2]]), rtol=1e-12)
    v, d = P.tangency_factor_weights(H.mean(axis=1), S)                   # a viable positive-risk solution on the other two is kept
    assert d["pinv"] and v[1] == pytest.approx(0.0, abs=1e-12) and v @ S @ v == pytest.approx(1e-4, rel=1e-9)
    small = 0.1 + 1e-10 * rng.normal(size=(2, 60))                        # small but real variation is left alone
    np.testing.assert_array_equal(P.sample_covariance(small), np.cov(small))
    one = 0.1 + 1e-10 * rng.normal(size=(1, 60))
    assert P.sample_covariance(one)[0, 0] == float(np.var(one)) > 0
