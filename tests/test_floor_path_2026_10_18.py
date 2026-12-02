"""The only code that differs between P (no floor, the comparison run) and FL (Kelly and Pruitt's 0.05 floor in
Spread-to-D2D, the primary) is
pipeline.substitute_spread_to_d2d_floor / spread_to_d2d_floor (pipeline.py, the --spread-to-d2d floor switch). Everything
after it (the calendar lag, the filters, the ranks, the fit, the portfolios) is the same code for both runs. So an error that
favours the floor must be in that path. These tests cover it:
  1. it runs BEFORE the one-month calendar lag (else FL would see month-t information: a look-ahead in FL only);
  2. after the lag, month t+1 carries the floor value of month t's OAS and D2D, and a month whose previous month is missing
     gets nothing;
  3. it changes row 26 only;
  4. edge cases: OAS at, below and above zero; N(-DD) near 0 and near 1; missing inputs; the value rises with OAS and with DD;
  5. the two finished runs used the same bond-months, and the results file records which version each used.
Run: python3 -m pytest tests/test_floor_path_2026_10_18.py -q"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "reference_pipeline"))
import pipeline as P  # noqa: E402


def _phi(x):
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def _want(o, dd):
    return math.copysign(math.log1p(abs(o) / (0.05 + _phi(-dd))), o)


def test_floor_substitution_runs_before_the_calendar_lag():
    src = (ROOT / "reference_pipeline" / "pipeline.py").read_text()
    main = src[src.index("def main("):]
    i_floor = main.index("df = substitute_spread_to_d2d_floor(df)")
    i_lag = main.index("# Stage 1b: LAG EVERY SIGNAL BY ONE CALENDAR MONTH")
    assert i_floor < i_lag
    assert main.count("substitute_spread_to_d2d_floor(") == 1


def test_after_the_lag_month_t_plus_1_carries_month_t_floor():
    df = pd.DataFrame({"cusip": ["a", "a", "a", "b", "b"],
                       "date": pd.to_datetime(["2010-01-31", "2010-02-28", "2010-04-30", "2010-01-31", "2010-02-28"]),
                       "oas": [0.010, 0.020, 0.030, 0.050, -0.002], "d2d": [6.0, 2.0, 1.0, 0.5, 3.0],
                       "spread_to_d2d": [9.9] * 5})
    df = P.substitute_spread_to_d2d_floor(df.copy())
    lagged = P.lag_by_calendar(df.copy(), {"spread_to_d2d": 1})
    a = lagged[lagged.cusip == "a"].reset_index(drop=True)
    assert abs(a.spread_to_d2d[1] - _want(0.010, 6.0)) < 1e-12        # Feb carries January's inputs
    assert np.isnan(a.spread_to_d2d[0])                                 # no December
    assert np.isnan(a.spread_to_d2d[2])                                 # April: March is missing
    b = lagged[lagged.cusip == "b"].reset_index(drop=True)
    assert abs(b.spread_to_d2d[1] - _want(0.050, 0.5)) < 1e-12


def test_floor_changes_row_26_only():
    rng = np.random.default_rng(1)
    n = 200
    df = pd.DataFrame({"cusip": [f"c{i}" for i in range(n)], "date": pd.Timestamp("2011-03-31"),
                       "oas": rng.uniform(-0.002, 0.1, n), "d2d": rng.normal(3, 4, n), "spread_to_d2d": rng.normal(size=n),
                       "rating": rng.integers(1, 22, n).astype(float), "mom6_m": rng.normal(size=n)})
    before = df.copy()
    after = P.substitute_spread_to_d2d_floor(df.copy())
    for col in df.columns:
        if col != "spread_to_d2d":
            pd.testing.assert_series_equal(after[col], before[col])
    assert not np.allclose(after.spread_to_d2d, before.spread_to_d2d)


@pytest.mark.parametrize("o,dd", [(0.0, 3.0), (-0.004, 2.0), (0.02, 40.0), (0.02, -40.0), (0.3, -2.0), (1e-6, 10.0)])
def test_floor_edge_cases(o, dd):
    df = pd.DataFrame({"cusip": ["x"], "date": [pd.Timestamp("2015-05-31")], "oas": [o], "d2d": [dd]})
    got = float(P.spread_to_d2d_floor(df)[0])
    assert math.isfinite(got) and abs(got - _want(o, dd)) < 1e-12
    if o == 0.0:
        assert got == 0.0
    if dd == 40.0:                      # N(-DD) is 0: the denominator is the floor alone
        assert abs(got - math.log1p(0.02 / 0.05)) < 1e-12
    if dd == -40.0:                     # N(-DD) is 1
        assert abs(got - math.log1p(0.02 / 1.05)) < 1e-12


def test_floor_missing_inputs_and_monotonicity():
    df = pd.DataFrame({"cusip": list("abcd"), "date": pd.Timestamp("2016-01-31"),
                       "oas": [np.nan, 0.01, np.inf, 0.01], "d2d": [2.0, np.nan, 2.0, 2.0]})
    got = P.spread_to_d2d_floor(df)
    assert np.isnan(got[0]) and np.isnan(got[1]) and np.isnan(got[2]) and np.isfinite(got[3])
    oas = np.linspace(0.001, 0.2, 50)
    v = P.spread_to_d2d_floor(pd.DataFrame({"cusip": "a", "date": pd.Timestamp("2016-01-31"), "oas": oas, "d2d": 2.0}))
    assert (np.diff(v) > 0).all()                                        # rises with the spread
    dd = np.linspace(-3, 8, 50)
    w = P.spread_to_d2d_floor(pd.DataFrame({"cusip": "a", "date": pd.Timestamp("2016-01-31"), "oas": 0.02, "d2d": dd}))
    assert (np.diff(w) >= 0).all()                                       # rises with the distance to default


def test_the_two_runs_used_the_same_bond_months():
    # the primary carries the floor; the comparison run (no floor) has the suffix _s2dkpp
    p, f = ROOT / "results/reference_run_full_s2dkpp.json", ROOT / "results/reference_run_full.json"
    if not (p.exists() and f.exists()):
        pytest.skip("results not on disk")
    a, b = json.loads(p.read_text()), json.loads(f.read_text())
    assert a["spread_to_d2d_version"] == "kpp" and b["spread_to_d2d_version"] == "floor"
    assert a["observations"] == b["observations"] and a["window_bounds"] == b["window_bounds"]
