"""The ICE universe switch (pipeline.py --ice, ice_index_rules) and its inputs
(reference_pipeline/build_ice_universe_inputs.py). Every rule reads the FORMATION month (the month before the row's return
month), the size limits switch at the stated months, no option reproduces the current rules, and the lock-out date follows ICE."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "reference_pipeline"))
import pipeline as P  # noqa: E402  (a failed import fails the test file; it does not skip)
import build_ice_universe_inputs as B  # noqa: E402

ME = lambda s: pd.Timestamp(s) + pd.offsets.MonthEnd(0)


def _frames(dates, rating, fv):
    n = len(dates)
    df = pd.DataFrame({"cusip": [f"C{i:08d}" for i in range(n)], "date": [ME(d) for d in dates], "rating": rating, "fce_val": fv})
    ct = pd.DataFrame({"cusip": df["cusip"], "coupon_type": "F"})
    iss = pd.DataFrame({"cusip": df["cusip"], "offering_date": pd.Timestamp("2000-01-01"), "maturity": pd.Timestamp("2030-01-01"),
                        "private_placement": "N", "rule_144a": "N"})
    return df, ct, iss


def _inputs(df, **cols):
    """ICE inputs keyed on each row's formation month, filled with given values; the row's own (return) month gets the opposite."""
    f = df[["cusip"]].copy()
    f["fdate"] = df["date"] - pd.offsets.MonthEnd(1)
    base = {"rating_spm_me": df["rating"], "comp_me": df["rating"], "amt_me": df["fce_val"], "in_default_me": False,
            "rating_spm_lo": df["rating"], "comp_lo": df["rating"], "amt_lo": df["fce_val"], "in_default_lo": False}
    base.update(cols)
    for k, v in base.items():
        f[k] = v
    decoy = f.copy()
    decoy["fdate"] = df["date"]                              # values dated at the return month must never be read
    for k in base:
        decoy[k] = (~decoy[k]) if decoy[k].dtype == bool else 999.0
    return pd.concat([f, decoy], ignore_index=True)


def _kept(rules):
    return ~np.logical_or.reduce(list(rules.values()))


def test_no_option_reproduces_the_current_rules():
    df, ct, iss = _frames(["2010-05"] * 4, [5, 12, 9, 15], [300_000, 120_000, 200_000, 90_000])
    a = _kept(P.kpp_index_rules(df, ct, iss))
    b = _kept(P.ice_index_rules(df, ct, iss, _inputs(df), ()))
    assert (a == b).all() and list(a) == [True, True, False, False]


@pytest.mark.parametrize("ret_month, rating, fv, kept", [
    ("2004-11", 5, 200_000, True), ("2004-12", 5, 200_000, False),        # IG: 150m up to Nov 2004, 250m after
    ("2016-09", 12, 200_000, True), ("2016-10", 12, 200_000, False),      # HY: 100m up to Sep 2016, 250m after
    ("2016-10", 12, 250_000, True), ("2004-11", 5, 149_999, False)])
def test_size_limits_switch_at_the_stated_return_months(ret_month, rating, fv, kept):
    df, ct, iss = _frames([ret_month], [rating], [fv])
    assert _kept(P.ice_index_rules(df, ct, iss, _inputs(df), ("size",)))[0] == kept


def test_rating_cutoff_and_default_read_the_formation_month_only():
    df, ct, iss = _frames(["2012-03"] * 3, [12, 12, 5], [200_000, 200_000, 300_000])
    inp = _inputs(df, comp_me=pd.Series([9, 12, 5]), in_default_me=pd.Series([False, True, False]),
                  amt_lo=pd.Series([90_000, 300_000, 300_000]))
    # rating: bond 0's composite is investment grade (9), so 200m is under the 250m minimum; the decoy (return month) value is ignored
    assert list(_kept(P.ice_index_rules(df, ct, iss, inp, ("rating",)))) == [False, True, True]
    assert list(_kept(P.ice_index_rules(df, ct, iss, inp, ("default",)))) == [True, False, True]
    # cutoff: the lock-out amount of bond 0 (90m) is under the 100m HY minimum
    assert list(_kept(P.ice_index_rules(df, ct, iss, inp, ("cutoff",)))) == [False, True, True]


@pytest.mark.parametrize("month_end, lockout", [
    ("2003-08-31", "2003-08-26"),      # month ends on a Sunday: last business day Fri 29, three back is Tue 26
    ("2003-07-31", "2003-07-28"),
    ("2010-12-31", "2010-12-28"),      # Fri 31 is the last business day; three back: Thu 30, Wed 29, Tue 28
    ("2021-04-30", "2021-04-27")])
def test_lockout_date_is_the_third_global_business_day_before_the_last(month_end, lockout):
    hol = B.global_holidays(range(2000, 2026))
    assert B.lockout_date(pd.Timestamp(month_end), hol) == pd.Timestamp(lockout)


def test_good_friday_is_not_a_business_day():
    hol = B.global_holidays([2018])
    # 2018: Good Friday 30 March is the month's last weekday, so the last business day is Thu 29 and three back is Mon 26
    assert B.lockout_date(pd.Timestamp("2018-03-31"), hol) == pd.Timestamp("2018-03-26")


def test_composite_rounds_a_half_to_the_lower_grade():
    assert list(B.round_half_up(pd.Series([10.5, 10.4, 10.667, 21.5]))) == [11, 10, 11, 22]


def test_cutoff_reads_the_lockout_sources():
    """With cutoff: rating_spm_lo (not the panel rating), amt_lo, in_default_lo, and with rating comp_lo (not comp_me)."""
    df, ct, iss = _frames(["2012-03"] * 4, [12, 12, 12, 12], [200_000] * 4)
    inp = _inputs(df, rating_spm_lo=pd.Series([9, 12, 12, 12]), comp_lo=pd.Series([12, 9, 12, 12]), comp_me=pd.Series([12, 12, 12, 12]),
                  in_default_lo=pd.Series([False, False, True, False]), amt_lo=pd.Series([200_000, 200_000, 200_000, 90_000]))
    assert list(_kept(P.ice_index_rules(df, ct, iss, inp, ("cutoff",)))) == [False, True, True, False]
    assert list(_kept(P.ice_index_rules(df, ct, iss, inp, ("cutoff", "rating")))) == [True, False, True, False]
    assert list(_kept(P.ice_index_rules(df, ct, iss, inp, ("cutoff", "default")))) == [False, True, False, False]


def test_combination_and_the_investment_grade_boundary():
    """size with rating: the composite decides the limit; 10 (BBB-) is investment grade, 11 (BB+) high yield."""
    df, ct, iss = _frames(["2017-06"] * 3, [12, 12, 12], [200_000, 200_000, 260_000])
    inp = _inputs(df, comp_me=pd.Series([10, 11, 10]))
    # after Sep 2016 both limits are 250m: bonds 0 and 1 fail, bond 2 passes
    assert list(_kept(P.ice_index_rules(df, ct, iss, inp, ("size", "rating")))) == [False, False, True]
    df2, ct2, iss2 = _frames(["2010-06"] * 2, [12, 12], [200_000, 200_000])
    inp2 = _inputs(df2, comp_me=pd.Series([10, 11]))
    # 2010: investment grade needs 250m (bond 0 fails), high yield 100m (bond 1 passes)
    assert list(_kept(P.ice_index_rules(df2, ct2, iss2, inp2, ("rating",)))) == [False, True]


def test_a_bond_month_missing_from_the_inputs_stops_the_run():
    df, ct, iss = _frames(["2012-03"] * 2, [5, 5], [300_000, 300_000])
    inp = _inputs(df).iloc[[0, 2, 3]]                     # drops bond 1's formation-month row
    with pytest.raises(ValueError, match="not in data/ice_universe_inputs"):
        P.ice_index_rules(df, ct, iss, inp, ("rating",))

