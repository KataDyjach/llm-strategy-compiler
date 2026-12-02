"""
Smoke test for the reference pipeline: a --fast run must land on the
recorded metrics.

This is the pipeline's regression guard: an edit that silently changes the
OOS R-squared or the long-short Sharpe fails here rather than at the next
manual target comparison. The recorded fast-mode figures (the project log,
all 29 characteristics) are asserted with tolerances wide
enough for library-version
jitter in the ALS solver and narrow enough that a look-ahead defect (Sharpe
moved by ~1) or a return-space defect (volatility moved 25x) fails loudly.

Marked integration: needs duckdb, the ipca package, and the OSBAP parquet,
and runs for a few minutes. Runs under ./check.sh --full, the pre-family
gate, which is exactly when an unnoticed reference-pipeline regression would
be most costly.
"""

from __future__ import annotations

from pathlib import Path

import pytest

pytestmark = pytest.mark.integration

DATA = Path(__file__).resolve().parents[1] / "data" / "main_panel_2025.parquet"

#: Recorded fast-mode results, under minimum-observation package B (12 of 24 /
#: 12 of 60 / 12 of 36 / 12 of 60). The estimation sample spans 2003-08 to
#: 2020-09, 206 months, first out-of-sample month 2006-08, 170 out-of-sample
#: months: the KP2022 footprint exactly.
#:
#: The run these come from: --fast --window kp2022 --spread-objects kpp, which
#: is what main does by default. 170 out-of-sample months, 2006-08 to
#: 2020-09, 342,191 observations, 29 characteristics plus the constant.
#:
#: The comparators, Kelly and Pruitt (2022): OOS R-squared 0.595, gross Sharpe 4.17, net Sharpe 1.54, spread
#: turnover 1.04.
#: The asserted values come from the fast run recorded in results/reference_run_fast.json (written by this test's own run
#: in the full suite): 0.4871 / 1.6795 / 0.2956, net_sharpe at 19 bp on the dollar positions.
EXPECTED_OOS_R2 = 0.4871
EXPECTED_GROSS_SHARPE = 1.68
EXPECTED_NET_SHARPE = 0.30


@pytest.fixture(scope="module")
def fast_run_metrics():
    pytest.importorskip("duckdb")
    pytest.importorskip("ipca")
    if not DATA.exists():
        pytest.skip(f"OSBAP panel not present at {DATA}")
    from reference_pipeline.pipeline import main
    # main returns THREE values: (oos_r2, gross_sharpe, net_sharpe). The
    # first version of this test unpacked two, written from the docstring
    # rather than the return statement; the gate caught it on first run.
    return main(fast=True)


class TestFastRunReproducesRecordedMetrics:

    def test_oos_r_squared(self, fast_run_metrics):
        oos_r2, _, _ = fast_run_metrics
        assert oos_r2 == pytest.approx(EXPECTED_OOS_R2, abs=0.02), (
            f"OOS R-squared {oos_r2:.4f} departs from the recorded "
            f"{EXPECTED_OOS_R2}; either the pipeline changed behaviourally "
            "or the data file was replaced. Both must be deliberate."
        )

    def test_gross_sharpe(self, fast_run_metrics):
        _, sharpe, _ = fast_run_metrics
        assert sharpe == pytest.approx(EXPECTED_GROSS_SHARPE, abs=0.30), (
            f"gross Sharpe {sharpe:.2f} departs from the recorded "
            f"{EXPECTED_GROSS_SHARPE}. The look-ahead defect moved this "
            "figure by ~1.0, so a drift beyond the tolerance is the "
            "signature of a formation-timing or return-space change."
        )

    def test_net_sharpe(self, fast_run_metrics):
        _, _, net = fast_run_metrics
        assert net == pytest.approx(EXPECTED_NET_SHARPE, abs=0.30), (
            f"net Sharpe {net:.2f} departs from the recorded "
            f"{EXPECTED_NET_SHARPE}; the gross-net gap is tied to turnover "
            "and volatility by the drag identity, so an isolated move here "
            "implicates the cost model."
        )

    def test_r_squared_is_not_the_sharpe_path(self, fast_run_metrics):
        """
        The two metrics come from different series (y_fit vs y_expected).

        If a future edit conflates them again, R-squared and Sharpe move
        together toward the look-ahead signature; asserting both against
        independent targets is what makes this smoke test sensitive to that
        specific defect class.
        """
        oos_r2, sharpe, _ = fast_run_metrics
        assert oos_r2 < 0.75, "R-squared at look-ahead levels"
        assert sharpe < 6.0, "Sharpe at fitted-value (look-ahead) levels"
