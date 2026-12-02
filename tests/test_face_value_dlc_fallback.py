"""In the row 23 face value F_q = dlcq + 0.5 dlttq, a missing
quarterly dlcq takes the annual dlc usable at the month; with no usable annual dlc it still counts
as zero. Tests reference_pipeline.build_accounting_chars._face_value_q."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reference_pipeline.build_accounting_chars import _face_value_q  # noqa: E402

NA = np.nan


def _call(dlcq, dlttq, dlc, fx=None):
    n = len(dlcq)
    fx = [1.0] * n if fx is None else fx
    return _face_value_q(pd.Series(dlcq, dtype="float64"), pd.Series(dlttq, dtype="float64"),
                         pd.Series(dlc, dtype="float64"), pd.Series(fx, dtype="float64"))


def test_quarterly_pair_present_is_untouched():
    f, sub = _call([10.0, 0.0], [100.0, 40.0], [999.0, 999.0])
    assert f.tolist() == [60.0, 20.0]
    assert not sub.any()


def test_missing_dlcq_takes_annual_dlc():
    # the CAD case: no dlcq, dlttq 100, annual dlc 30 -> F = 30 + 50, not 50
    f, sub = _call([NA], [100.0], [30.0])
    assert f.tolist() == [80.0]
    assert sub.tolist() == [True]


def test_missing_dlcq_and_no_annual_dlc_counts_as_zero():
    f, sub = _call([NA], [100.0], [NA])
    assert f.tolist() == [50.0]
    assert sub.tolist() == [False]


def test_annual_dlc_of_zero_substitutes_without_changing_f():
    f, sub = _call([NA], [100.0], [0.0])
    assert f.tolist() == [50.0]
    assert sub.tolist() == [True]


def test_no_substitution_when_dlttq_missing():
    # dlcq and dlttq both missing: F stays missing, the annual dlc is not pulled in
    f, sub = _call([NA, NA], [NA, NA], [30.0, NA])
    assert f.isna().all()
    assert not sub.any()


def test_fx_applies_to_the_substituted_value_too():
    f, sub = _call([NA], [100.0], [30.0], fx=[0.75])
    assert abs(f.iloc[0] - 80.0 * 0.75) < 1e-12
    assert sub.tolist() == [True]
