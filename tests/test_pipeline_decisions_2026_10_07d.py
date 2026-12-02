"""
Four features, on small synthetic frames and the source (no data files are read).

  Months kept: a month is kept only with MORE complete-case bond-months than characteristics, as Kelly and
     Pruitt's JF2_pubdata.m line 162 ("loc = sum(NONMISSING_OBS)>L;").
  Rows 13 and 14: --kp2022-rows-13-14 primary keeps rows 13 and 14 of the primary inside a KP2022 comparison run;
     results suffix _r1314p.
  Rank bounds: the --rank-all-available check must accept -0.5 and +0.5, which KPP's rank formula
     gives to the lowest and highest bond.
  No ridge: the tangency gross Sharpe without the ridge is reported.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "reference_pipeline"))

import pipeline as P  # noqa: E402

SRC = (ROOT / "reference_pipeline" / "pipeline.py").read_text(encoding="utf-8")


def _panel(counts: dict[str, int]) -> pd.DataFrame:
    rows = []
    for d, n in counts.items():
        rows += [{"date": pd.Timestamp(d), "cusip": f"B{i:04d}"} for i in range(n)]
    return pd.DataFrame(rows)


def test_mk_keeps_a_month_only_with_more_bonds_than_characteristics():
    """Three characteristics: a month with 3 bonds is dropped (3 > 3 is false), 4 is kept, 10 is kept."""
    df = _panel({"2010-01-31": 3, "2010-02-28": 4, "2010-03-31": 10})
    out, dropped, mn, mn_date = P.drop_thin_months(df, n_chars=3)
    assert dropped == [pd.Timestamp("2010-01-31")]
    assert sorted(out["date"].unique()) == [pd.Timestamp("2010-02-28"), pd.Timestamp("2010-03-31")]
    assert mn == 4 and mn_date == pd.Timestamp("2010-02-28")
    assert len(out) == 14


def test_mk_drops_nothing_when_every_month_is_thick():
    df = _panel({"2010-01-31": 31, "2010-02-28": 40})
    out, dropped, mn, _ = P.drop_thin_months(df, n_chars=29)
    assert dropped == [] and len(out) == len(df) and mn == 31


def test_mk_is_applied_before_the_panel_is_built():
    i_mk = SRC.index("df, _mk_dropped, _mk_min, _mk_min_date = drop_thin_months(df, len(chars))")
    i_s4 = SRC.index("# Stage 4: Build panel")
    assert i_mk < i_s4
    assert '"months_dropped_thin"' in SRC and '"smallest_month_bond_count"' in SRC


def test_t13_t14_primary_switch_is_wired():
    assert P.KP2022_ROWS_13_14 == ("as_built", "primary")
    assert '"--kp2022-rows-13-14"' in SRC
    assert '("_r1314p" if kp2022_rows_13_14 == "primary" else "")' in SRC
    assert "kp2022_rows_13_14=args.kp2022_rows_13_14" in SRC
    assert '_skip = {"mom6_ind", "mom6_rat"} if kp2022_rows_13_14 == "primary" else set()' in SRC


def test_t13_t14_primary_needs_a_t_run():
    import pytest
    with pytest.raises(SystemExit):
        P.main(kp2022_rows_13_14="primary")          # no --kp2022-constructions: stops before reading any data
    with pytest.raises(SystemExit):
        P.main(kp2022_constructions="w005", kp2022_rows_13_14="neither")


def test_rank_all_check_accepts_the_closed_interval():
    from reference_pipeline.utils import rank_scale_within_month
    d = pd.Series([pd.Timestamp("2010-01-31")] * 3)
    r = rank_scale_within_month(pd.Series([10.0, 20.0, 30.0]), d).to_numpy()
    assert r.min() == -0.5 and r.max() == 0.5
    assert "assert np.all((_rk_vals >= -0.5) & (_rk_vals <= 0.5))" in SRC
    assert "(_rk_vals > -0.5) & (_rk_vals < 0.5)" not in SRC


def test_no_ridge_tangency_is_reported():
    assert "_w0 = tangency_weights(_mu, _S, ridge=0.0)" in SRC
    assert '"tangency_gross_sharpe_noridge"' in SRC
    k = (ROOT / "tools" / "kp2022_run_2026_10_06.py").read_text(encoding="utf-8")
    assert '"tangency_gross_sharpe_noridge"' in k


def test_no_ridge_weights_equal_ridged_weights_on_a_well_conditioned_matrix():
    from reference_pipeline.utils import tangency_weights
    mu = np.array([0.01, 0.005, 0.002])
    S = np.diag([0.0004, 0.0003, 0.0002])
    w0 = tangency_weights(mu, S, ridge=0.0)
    w1 = tangency_weights(mu, S, ridge=1e-6)
    assert np.max(np.abs(w0 - w1)) / np.max(np.abs(w0)) < 1e-5
