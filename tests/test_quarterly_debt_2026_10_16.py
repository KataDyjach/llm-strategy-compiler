"""Quarterly total debt for rows 5, 11, 15 and 16, a missing dlcq taking the annual dlc:
reference_pipeline/build_accounting_chars._debt_q. One helper serves four rows, so one test guards all four."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reference_pipeline"))
from build_accounting_chars import _debt_q  # noqa: E402

N = np.nan


def test_missing_dlcq_takes_the_annual_dlc():
    debt, sub = _debt_q(pd.Series([100.0, 100.0, 100.0, N, N]), pd.Series([20.0, N, N, 5.0, N]),
                        pd.Series([7.0, 7.0, N, 7.0, 7.0]))
    assert debt.tolist()[:4] == [120.0, 107.0, 100.0, 5.0]       # present; substituted; no annual dlc; no dlttq
    assert np.isnan(debt.iloc[4])                                 # both quarterly items missing: missing
    assert sub.tolist() == [False, True, False, False, False]


def test_a_quarter_with_dlcq_never_uses_the_annual_dlc():
    debt, sub = _debt_q(pd.Series([50.0]), pd.Series([0.0]), pd.Series([999.0]))
    assert debt.iloc[0] == 50.0 and not sub.iloc[0]
