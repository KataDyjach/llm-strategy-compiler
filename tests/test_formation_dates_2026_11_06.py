"""Regression cases with dates fixed independently of the production builders."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'reference_pipeline'))
import build_oas as O
import build_ice_universe_inputs as I


def test_adjusted_yield_uses_only_a_curve_already_observed(monkeypatch, tmp_path):
    monkeypatch.setattr(O, 'DATA', tmp_path)
    curves = pd.DataFrame({'date': pd.to_datetime(['2007-01-26', '2007-01-29', '2007-01-31']),
                           'm1': [1., 2., 99.]})
    curves.to_parquet(tmp_path / 'liu_wu_yields.parquet', index=False)
    p = pd.DataFrame({'date': pd.to_datetime(['2007-01-31'] * 4),
                      'sig_dt': pd.to_datetime(['2007-01-28', '2007-01-29', None, '2007-01-25'])})
    dates, _, missing = O.signal_date_curves(p, ['m1'])
    assert list(pd.to_datetime(dates[:2])) == [pd.Timestamp('2007-01-26'), pd.Timestamp('2007-01-29')]
    assert pd.isna(dates[2:]).all() and missing == 2
    curves.loc[2, 'm1'] = -999
    curves.to_parquet(tmp_path / 'liu_wu_yields.parquet', index=False)
    altered, _, _ = O.signal_date_curves(p, ['m1'])
    np.testing.assert_array_equal(dates, altered)
    assert O.CURVE_DATE == 'signal'


def test_signal_after_formation_is_rejected(monkeypatch, tmp_path):
    monkeypatch.setattr(O, 'DATA', tmp_path)
    pd.DataFrame({'date': pd.to_datetime(['2007-01-31']), 'm1': [1.]}).to_parquet(
        tmp_path / 'liu_wu_yields.parquet', index=False)
    p = pd.DataFrame({'date': pd.to_datetime(['2007-01-31']), 'sig_dt': pd.to_datetime(['2007-02-01'])})
    with pytest.raises(ValueError, match='after its formation month'):
        O.signal_date_curves(p, ['m1'])


def test_cashflow_clock_uses_signal_date():
    p = pd.DataFrame({'sig_dt': pd.to_datetime(['2007-01-29']),
                      'date': pd.to_datetime(['2007-01-31']),
                      'maturity': pd.to_datetime(['2008-01-29']),
                      'first_call_date': pd.to_datetime(['2007-02-28']),
                      'at_par': [True], 'make_whole': [False], 'tmat': [0.9]})
    got = O.signal_cashflows(p).iloc[0]
    assert got.tmat == pytest.approx(365 / 365.25)
    assert got.yrs_to_call == pytest.approx(30 / 365.25)
    assert got.use_call


def test_ice_roster_does_not_require_a_following_return_row():
    panel = pd.DataFrame({'cusip': ['A', 'B', 'A'],
                          'date': pd.to_datetime(['2007-01-31', '2007-01-31', '2007-02-28']),
                          'ret_vw': [.01, .02, .03]})
    got = I.formation_keys(panel, '2007-02', '2007-02')
    assert list(got.cusip) == ['A', 'B']
    assert got.fdate.eq(pd.Timestamp('2007-01-31')).all()
    altered = panel.iloc[:2].assign(ret_vw=np.nan)
    pd.testing.assert_frame_equal(got, I.formation_keys(altered, '2007-02', '2007-02'))


def test_ice_default_window_stops_before_the_last_return_month():
    panel = pd.DataFrame({'cusip': ['A'] * 5,
                          'date': pd.to_datetime(['2003-06-30','2003-07-31','2020-08-31','2020-09-30','2025-01-31'])})
    got = I.formation_keys(panel)
    assert list(got.fdate) == [pd.Timestamp('2003-07-31'), pd.Timestamp('2020-08-31')]
