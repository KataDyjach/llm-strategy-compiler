"""The future-noise test on the REAL pipeline, not a synthetic panel.

The run  python3 reference_pipeline/pipeline.py --noise-after 2015-12  replaces every return realised after Dec 2015
by independent normal noise (characteristics untouched). A pipeline that trades only
on what is known at the time cannot earn a Sharpe ratio on noise, so the long-short spread portfolio's annualised gross
Sharpe ratio over the 57 months Jan 2016 to Sep 2020 must be near zero. Its standard error on 57 months is about
sqrt(12 / 57) = 0.46, so the bar |Sharpe| < 1.0 is about 2.2 standard errors. Before the cut-off the returns are real,
so that part is printed for comparison, not tested.
Skips (with the command) until the run exists. Run: python3 -m pytest tests/test_future_noise_real_2026_10_15.py -q -s"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "results/reference_run_full_noise201512_monthly.csv"
CUT = pd.Timestamp("2015-12-31")
BAR = 1.0


def _sharpe(x):
    x = np.asarray(x, dtype=float); x = x[np.isfinite(x)]
    return float(np.sqrt(12.0) * x.mean() / x.std(ddof=1))


def test_spread_sharpe_after_cutoff_is_near_zero():
    if not RUN.exists():
        pytest.skip("run first: python3 reference_pipeline/pipeline.py --noise-after 2015-12")
    m = pd.read_csv(RUN, parse_dates=["month"])
    after, before = m[m.month > CUT], m[m.month <= CUT]
    assert len(after) >= 50, f"only {len(after)} months after the cut-off"
    s_after, s_before = _sharpe(after.ls_gross), _sharpe(before.ls_gross)
    print(f"\nspread gross Sharpe: before the cut-off (real returns, {len(before)} months) {s_before:+.3f}; "
          f"after (noise, {len(after)} months) {s_after:+.3f}; bar |Sharpe| < {BAR}")
    assert abs(s_after) < BAR, f"spread Sharpe {s_after:+.3f} on noise: a look-ahead somewhere"


def test_the_noise_run_is_not_older_than_the_pipeline():
    """A run made before the last change of pipeline.py tests old code."""
    if not RUN.exists():
        pytest.skip("run first: python3 reference_pipeline/pipeline.py --noise-after 2015-12")
    code = ROOT / "reference_pipeline/pipeline.py"
    assert RUN.stat().st_mtime >= code.stat().st_mtime, \
        "the noise run is older than pipeline.py: rerun python3 reference_pipeline/pipeline.py --noise-after 2015-12"


@pytest.mark.parametrize("col,two_sided", [("tangency_gross", True), ("ls_net_19bp_scaled_weights", False),
                                           ("tangency_net_19bp_scaled_weights", False)])
def test_other_portfolios_after_cutoff_earn_nothing(col, two_sided):
    """The tangency portfolio's gross Sharpe ratio near zero; net Sharpe ratios not above the
    bar (costs only lower them)."""
    if not RUN.exists():
        pytest.skip("run first: python3 reference_pipeline/pipeline.py --noise-after 2015-12")
    m = pd.read_csv(RUN, parse_dates=["month"])
    s = _sharpe(m.loc[m.month > CUT, col])
    print(f"\n{col} after the cut-off (noise): {s:+.3f}")
    assert (abs(s) if two_sided else s) < BAR, f"{col} Sharpe {s:+.3f} on noise: a look-ahead somewhere"
