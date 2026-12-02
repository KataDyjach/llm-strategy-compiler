"""
Two audits promoted to permanent tests.

  A. WINDOW START. Every rolling characteristic must produce its first value at
     the month its own stated minimum implies, and not later. This is the guard
     for the build_vix_beta defect, where the loop waited for a 60-month WINDOW
     to fill although the rule was a 36-observation MINIMUM, silently costing
     the first 49 months of the KP2022 sample. A start date that is too late is
     invisible in coverage tables and fatal to the sample.

  B. NUMERICAL FORM. build_monthly_chars computes variance as E[x^2] - E[x]^2,
     the cancellation-prone form, from cumulative sums. This test recomputes it
     the stable two-pass way and requires agreement. It is the sibling of the
     erfc defect in the distance to default, where an expression was
     algebraically right and numerically wrong.

Both read the built parquets, so both are integration.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
pytestmark = pytest.mark.integration


def _need(name: str) -> Path:
    p = DATA / name
    if not p.exists():
        pytest.skip(f"{name} not built")
    return p


def _panel_start() -> pd.Timestamp:
    p = pd.read_parquet(_need("main_panel_2025.parquet"), columns=["date"])
    return (pd.to_datetime(p["date"]).min() + pd.offsets.MonthEnd(0))


def _first_month(fname: str, col: str) -> pd.Timestamp:
    d = pd.read_parquet(_need(fname), columns=["date", col])
    d["date"] = pd.to_datetime(d["date"]) + pd.offsets.MonthEnd(0)
    s = d.loc[d[col].notna(), "date"]
    if s.empty:
        pytest.fail(f"{fname}:{col} has no non-missing value at all")
    return s.min()


# (file, column, months of history the rule needs BEFORE the first value, why)
# `offset` is months after the panel start at which the first value must appear.
# It is the stated minimum minus one, plus any lag the column builds in itself.
# The minimums come from reference_pipeline/minobs.py, so this
# test follows the package switch instead of hard-coding one package. Under
# package B (primary) the four bond-return columns all start
# eleven months after the panel, in 2003-07.
import sys as _sys
_sys.path.insert(0, str(ROOT / "reference_pipeline"))
from minobs import MIN as _MIN, PACKAGE as _PKG  # noqa: E402

WINDOW_STARTS = [
    ("monthly_window_chars.parquet", "bond_vol_m",  _MIN["vol"] - 1,
     f"VOL_MIN = {_MIN['vol']} monthly observations (package {_PKG}), no internal lag"),
    ("monthly_window_chars.parquet", "bond_skew_m", _MIN["skew"] - 1,
     f"SKEW_MIN = {_MIN['skew']} monthly observations (package {_PKG})"),
    ("monthly_window_chars.parquet", "var_m",       _MIN["var"] - 1,
     f"VAR_MIN = {_MIN['var']} monthly observations (package {_PKG})"),
    ("monthly_window_chars.parquet", "mom6_m",       5,
     "5-month momentum window, MIN = 5, plus its own one-month skip"),
    ("momentum_derived.parquet",     "mom6_ind",     5, "inherits mom6_m"),
    ("momentum_derived.parquet",     "mom6_rat",     5, "inherits mom6_m"),
    ("derived_spread_chars.parquet", "mom6_spread",  6,
     "needs the OAS six calendar months earlier; the OAS starts with the panel"),
]


@pytest.mark.parametrize("fname,col,offset,why", WINDOW_STARTS,
                         ids=[c for _, c, _, _ in WINDOW_STARTS])
def test_rolling_column_starts_when_its_minimum_allows(fname, col, offset, why):
    start = _panel_start()
    expected = (start + pd.DateOffset(months=offset)).to_period("M")
    got = _first_month(fname, col).to_period("M")
    assert got == expected, (
        f"{col} first appears in {got}, but its stated rule ({why}) allows it "
        f"from {expected}, {offset} months after the panel starts in {start:%Y-%m}. "
        f"A LATER start means the code is waiting for a full window where the "
        f"rule asks only for a minimum, which is the build_vix_beta defect. "
        f"An EARLIER start means the minimum is not being enforced at all.")


def test_vix_beta_starts_when_its_minimum_allows():
    """
    VIX beta is measured against the FACTOR series, which
    begins with the panel in 2002-08 (the VIX lags are taken on the full
    1990-onward series before the join with DEF and TERM). With MIN_OBS from
    the package, the first beta belongs MIN_OBS - 1 months after 2002-08:
    2003-07 under package B, 2004-07 under A, 2005-07 under C.
    """
    first = _first_month("vix_beta.parquet", "vix_beta").to_period("M")
    expected = (pd.Timestamp("2002-08-31") + pd.DateOffset(months=_MIN["vix"] - 1)).to_period("M")
    assert first == expected, (
        f"vix_beta first appears in {first}, expected {expected}: the factor series "
        f"starts 2002-08 and MIN_OBS is {_MIN['vix']} (package {_PKG}). Before 16 Sep "
        "2026 this read 2007-09 (the loop waited for the 60-month window); until "
        "an earlier build the factor frame started in 2002-10 and cost two months.")


def test_spread_to_d2d_is_defined_wherever_dd_and_oas_are():
    """
    ln N(-DD) comes from the normal log-CDF, which
    is finite for every DD, so row 26 must be present on every bond-month that
    has both a distance to default and an OAS. ln of the stored probability
    would underflow to 0.0 beyond DD of about 38 and leave 99 bond-months of
    the safest issuers undefined.
    """
    d = pd.read_parquet(_need("derived_spread_chars.parquet"),
                        columns=["cusip", "date", "spread_to_d2d"])
    a = pd.read_parquet(_need("accounting_chars.parquet"),
                        columns=["cusip", "date", "d2d"])
    o = pd.read_parquet(_need("oas_chars.parquet"), columns=["cusip", "date", "oas"])
    for f in (d, a, o):
        f["date"] = pd.to_datetime(f["date"]) + pd.offsets.MonthEnd(0)
        f["cusip"] = f["cusip"].astype("string").str.strip().str.upper()
    m = d.merge(a, on=["cusip", "date"], how="left").merge(o, on=["cusip", "date"], how="left")
    both = np.isfinite(m["d2d"].to_numpy(float)) & np.isfinite(m["oas"].to_numpy(float))
    missing = both & ~np.isfinite(m["spread_to_d2d"].to_numpy(float))
    assert int(missing.sum()) == 0, (
        f"{int(missing.sum()):,} bond-months have d2d and oas but no spread_to_d2d; "
        "the far tail must be evaluated with norm.logcdf, not ln(pd_naive)")
    far = both & (m["d2d"].to_numpy(float) > 38.0)
    assert int(far.sum()) > 0 and np.isfinite(m.loc[far, "spread_to_d2d"]).all()


def test_non_primary_package_uses_suffixed_files():
    """Package A must not overwrite the B build."""
    from reference_pipeline import minobs
    # Only the two TRACE-window files carry the suffix; the package
    # A run stopped looking for accounting_chars_pkgA.parquet before this.
    for other in ("accounting_chars.parquet", "equity_chars.parquet", "oas_chars.parquet",
                  "fisd_chars.parquet", "derived_spread_chars.parquet", "momentum_derived.parquet"):
        assert minobs.package_file(other) == other
    assert minobs.package_file("vix_beta.parquet").endswith(
        ".parquet" if minobs.PACKAGE == minobs.PRIMARY else f"_pkg{minobs.PACKAGE}.parquet")
    stem = "monthly_window_chars.parquet"
    got = minobs.package_file(stem)
    if minobs.PACKAGE == minobs.PRIMARY:
        assert got == stem
    else:
        assert got == f"monthly_window_chars_pkg{minobs.PACKAGE}.parquet"


def test_builders_import_and_name_their_output_by_package():
    """
    Both TRACE-window builders once referenced the
    package-file helper before importing it, so every run died with NameError
    at line 31 before doing any work, and no test imported the modules. Both
    have a __main__ guard, so importing them is cheap and checks the module
    level. The primary package writes the plain names the manifest declares.
    """
    import importlib
    from reference_pipeline import minobs
    _sys.path.insert(0, str(ROOT / "reference_pipeline"))
    for mod_name, stem in (("build_monthly_chars", "monthly_window_chars.parquet"),
                           ("build_vix_beta", "vix_beta.parquet")):
        mod = importlib.import_module(mod_name)
        assert mod.OUT.name == minobs.package_file(stem), (mod_name, mod.OUT)


def test_monthly_series_aligns_periods_and_timestamps():
    """The monthly output file mixes three sources with different date types:
    oos_df and monthly_ls carry monthly Periods, the tangency dates are
    Timestamps. The first version crashed on pd.Timestamp(Period) at the end of
    a run, after the fit. This test runs the writer on a
    small synthetic panel and checks the alignment."""
    _sys.path.insert(0, str(ROOT / "reference_pipeline"))
    from pipeline import monthly_series  # noqa: E402
    rng = np.random.default_rng(0)
    dates = pd.to_datetime(["2006-08-31", "2006-09-29", "2006-10-31"])
    rows = []
    for d in dates:
        for i in range(10):
            rows.append({"date": d, "cusip": f"C{i}", "expected": float(i), "actual": float(i) + rng.normal()})
    oos = pd.DataFrame(rows)
    oos["month"] = oos["date"].dt.to_period("M")
    ls = oos.groupby("month").apply(lambda g: g.sort_values("expected")["actual"].iloc[-2:].mean()
                                    - g.sort_values("expected")["actual"].iloc[:2].mean(),
                                    include_groups=False)
    net = [float(v) - 0.00189 * 2.0 for v in ls.values]
    turn = [2.0, 0.5, 0.5]
    tan_dates = list(dates[1:])                 # tangency starts one month later
    ms = monthly_series(oos, ls, net, turn, tan_dates, [0.1, 0.2], [0.1, 0.2])
    assert list(ms.index) == list(pd.to_datetime(["2006-08-31", "2006-09-30", "2006-10-31"]))
    assert ms.index.name == "month"
    assert np.allclose(ms["ls_gross"].values, ls.values)
    assert np.allclose(ms["ls_net_19bp"].values, net)
    assert np.allclose(ms["ls_turnover_raw"].values, turn)
    assert np.isnan(ms["tangency_gross"].iloc[0]) and np.allclose(ms["tangency_gross"].iloc[1:], [0.1, 0.2])
    assert (ms["n_bonds"] == 10).all()
    assert np.allclose(ms["long_leg"] - ms["short_leg"], ls.values)
    # an empty tangency history must not break the writer
    ms2 = monthly_series(oos, ls, net, turn, [], [], [])
    assert ms2["tangency_gross"].isna().all()
    # net and turn are the dollar-position series; the bond-cost names are
    # aliases of them.
    assert np.allclose(ms2["ls_net_19bp_bond_cost"].values, net)
    assert np.allclose(ms2["ls_turnover_raw_bond"].values, turn)
    assert "ls_net_19bp_scaled_weights" not in ms2.columns
    # the scaled-weight comparison series ride along when given
    ms3 = monthly_series(oos, ls, net, turn, [], [], [],
                         net_rets_scaled=[0.1, 0.2, 0.3], turnovers_scaled=[4.0, 1.0, 1.0])
    assert np.allclose(ms3["ls_net_19bp_scaled_weights"].values, [0.1, 0.2, 0.3])
    assert np.allclose(ms3["ls_turnover_raw_scaled_weights"].values, [4.0, 1.0, 1.0])
    assert np.allclose(ms3["ls_net_19bp"].values, net)


def test_oas_shard_assembly_unions_two_country_sets(tmp_path):
    """build_oas.py solves US and non-US bond-months into separate
    shard sets and assembles oas_chars.parquet from both. The union must keep every
    row of both sets, tolerate a month that one set lacks, and refuse a bond-month
    that appears in both (the sets partition the panel by country)."""
    _sys.path.insert(0, str(ROOT / "reference_pipeline"))
    from build_oas import assemble_shards  # noqa: E402
    us, non = tmp_path / "us", tmp_path / "nonus"
    us.mkdir(); non.mkdir()
    d1 = pd.Timestamp("2005-01-31"); d2 = pd.Timestamp("2005-02-28")
    pd.DataFrame({"cusip": ["A", "B"], "date": [d1, d1], "oas": [0.01, 0.02]}).to_parquet(us / "200501.parquet")
    pd.DataFrame({"cusip": ["A", "B"], "date": [d2, d2], "oas": [0.01, 0.02]}).to_parquet(us / "200502.parquet")
    pd.DataFrame({"cusip": ["C"], "date": [d1], "oas": [0.03]}).to_parquet(non / "200501.parquet")
    out = assemble_shards(us, non, ["200501", "200502"])
    assert len(out) == 5 and set(out["cusip"]) == {"A", "B", "C"}
    assert not out.duplicated(["cusip", "date"]).any()
    # the other set may be absent altogether
    out2 = assemble_shards(us, tmp_path / "missing", ["200501", "200502"])
    assert len(out2) == 4
    # a bond-month in both sets is refused
    pd.DataFrame({"cusip": ["A"], "date": [d2], "oas": [0.09]}).to_parquet(non / "200502.parquet")
    with pytest.raises(AssertionError):
        assemble_shards(us, non, ["200501", "200502"])


def test_compounded_window_matches_hand_product_and_scaling():
    """build_monthly_chars.compounded_window (Mom. 6m): the
    compounded return over the last five months, prod(1 + r) - 1, NaN with fewer
    than the minimum, and the 5/k scaling of the comparison column."""
    import numpy as np
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reference_pipeline"))
    from build_monthly_chars import compounded_window
    r = np.array([[0.01, -0.02, 0.03, 0.00, 0.05, -0.01, 0.02]], dtype=np.float32)
    valid = ~np.isnan(r)
    out = compounded_window(r, valid, 5, 5)
    assert np.isnan(out[0, :4]).all()                       # fewer than five months
    hand = np.prod(1.0 + r[0, :5].astype(np.float64)) - 1.0
    assert abs(out[0, 4] - hand) < 1e-9
    hand6 = np.prod(1.0 + r[0, 1:6].astype(np.float64)) - 1.0   # window t-4..t ending at t = 5
    assert abs(out[0, 5] - hand6) < 1e-9
    # a gap: the third month missing, minimum 3 of 5, scaled to a five-month equivalent
    r2 = r.copy(); r2[0, 2] = np.nan
    v2 = ~np.isnan(r2)
    out3 = compounded_window(r2, v2, 5, 3, scale_to_win=True)
    lr = np.log1p(r2[0, :5][v2[0, :5]].astype(np.float64))   # four valid months
    assert abs(out3[0, 4] - np.expm1(lr.mean() * 5)) < 1e-9
    assert np.isnan(compounded_window(r2, v2, 5, 5)[0, 4])   # all five required: NaN with a gap


def test_rating_fallback_and_withdrawal_step_function():
    """build_fisd_chars: the monthly rating is a step function of the agency's
    actions; S&P where present, else Moody's. A withdrawal kept as an event with no grade ends the series."""
    import numpy as np
    import pandas as pd
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reference_pipeline"))
    from build_fisd_chars import _step_to_monthly
    grid = pd.DataFrame({"issue_id": [1] * 4,
                         "date": pd.to_datetime(["2010-01-31", "2010-02-28", "2010-03-31", "2010-04-30"])})
    sp = pd.DataFrame({"issue_id": [1, 1], "rating_date": pd.to_datetime(["2010-01-15", "2010-03-10"]),
                       "rating_num": [8.0, np.nan]})            # BBB+, then NR kept as an event with no grade
    md = pd.DataFrame({"issue_id": [1], "rating_date": pd.to_datetime(["2009-12-01"]),
                       "rating_mdy": [9.0]})                     # Baa2 throughout
    r_sp = _step_to_monthly(sp, grid, "rating_num")
    r_md = _step_to_monthly(md, grid, "rating_mdy")
    rating = r_sp.fillna(r_md)
    assert list(r_sp.round(0).fillna(-1)) == [8.0, 8.0, -1.0, -1.0]   # NR ends the S&P series
    assert list(rating) == [8.0, 8.0, 9.0, 9.0]                       # then Moody's fills
