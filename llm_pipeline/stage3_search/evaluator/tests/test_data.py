"""Characteristic transformations, divisors, keys and the sealing of the last return (protocol pages 2 and 6)."""
import numpy as np
import pandas as pd
import pytest

from llm_pipeline.stage3_search.evaluator import config as C, data, synthetic


def test_clipped_z_follows_page_2():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(200, 3)); x[0, 0] = 50.0; x[1, 0] = -40.0        # two outliers
    x[:, 2] = 7.0                                                         # a column with no dispersion
    z = data.clipped_z(x)
    for j in (0, 1):
        lo, hi = np.percentile(x[:, j], [1, 99])                          # linear interpolation (numpy default)
        c = np.clip(x[:, j], lo, hi)                                      # clip BEFORE standardising
        expect = (c - c.mean()) / c.std(ddof=0)                           # population standard deviation
        np.testing.assert_allclose(z[:, j], expect, rtol=0, atol=1e-14)
        assert abs(z[:, j].mean()) < 1e-12 and abs(z[:, j].std(ddof=0) - 1) < 1e-12
    assert (z[:, 2] == 0).all()                                           # zero dispersion -> zero
    assert z[0, 0] == z[:, 0].max() and z[1, 0] == z[:, 0].min()          # outliers sit at the clip points
    wrong = (x[:, 0] - x[:, 0].mean()) / x[:, 0].std()                    # standardise without clipping: must differ
    assert np.abs(wrong - z[:, 0]).max() > 0.1


def test_constant_columns_become_zero_whatever_the_constant():
    """A column of identical numbers such as 0.1 has a computed standard deviation of rounding size, not zero."""
    for v in (0.1, 0.2, 0.3, 0.7, 1 / 3, -0.1, 7.0):
        assert (data.clipped_z(np.full((50, 1), v)) == 0.0).all()
    x = np.full((300, 2), 0.1); x[:2, :] = -1e6; x[-2:, :] = 1e6          # constant only after clipping (0.67% outliers per end)
    assert (data.clipped_z(x) == 0.0).all()
    r = np.random.default_rng(0).normal(size=(200, 1))
    z = data.clipped_z(np.hstack([np.full((200, 1), 0.1), r]))
    assert (z[:, 0] == 0.0).all() and abs(z[:, 1].mean()) < 1e-12 and abs(z[:, 1].std() - 1) < 1e-12
    tiny = 1.0 + 1e-12 * np.random.default_rng(1).normal(size=(200, 1))  # tiny but real variation is standardised, not zeroed
    zt = data.clipped_z(tiny)
    assert (zt != 0.0).any() and abs(zt.std() - 1) < 1e-3


def test_percentile_is_linear_between_order_statistics():
    x = np.arange(1.0, 102.0).reshape(-1, 1)                              # 1..101: 1st percentile 2, 99th percentile 100
    z = data.clipped_z(x)
    c = np.clip(x[:, 0], 2.0, 100.0)
    np.testing.assert_allclose(z[:, 0], (c - c.mean()) / c.std(), atol=1e-14)


def test_panel_uses_same_rows_for_both_transformations_and_keeps_constant():
    p = synthetic.panel()
    zr, zz = p.instruments("cross_sectional_rank"), p.instruments("clipped_z_score")
    assert zr.shape == zz.shape == (len(p.r_exc), p.L)
    assert (zr[:, -1] == 1).all() and (zz[:, -1] == 1).all()
    s = p.rows(10)
    np.testing.assert_array_equal(zr[s, :-1], data.rank_scale(p.raw[s]))  # ranked file = rank of the raw rows
    np.testing.assert_allclose(zz[s, :-1], data.clipped_z(p.raw[s]), atol=0)
    # raw fields needed for scaling and amount weighting are kept untransformed
    assert (p.amount > 0).all() and p.den_vol.min() == C.VOL_FLOOR and p.den_dts.min() >= C.DTS_FLOOR


def test_divisors():
    p = synthetic.panel()
    j = {n: i for i, n in enumerate(p.chars)}
    np.testing.assert_allclose(p.divisor("duration_spread"),
                               np.maximum(0.25, 4.25 * p.raw[:, j["spread_dur"]] * p.raw[:, j["oas"]]), rtol=1e-12)
    np.testing.assert_array_equal(p.divisor("historical_volatility"), np.maximum(0.01, p.raw[:, j["bond_vol_m"]]))
    assert (p.divisor("none") == 1).all()
    assert (p.raw[:, j["bond_vol_m"]] < 0.01).any()                       # the floor binds somewhere in the fixture


def test_duplicate_or_mismatched_keys_stop_the_build():
    rk, un = synthetic.frames()
    rk, un = synthetic.cut(rk, synthetic.SMALL), synthetic.cut(un, synthetic.SMALL)
    with pytest.raises(ValueError, match="duplicate"):
        data.build_panel(pd.concat([rk, rk.iloc[:1]]), un, synthetic.SMALL, n_chars=None)
    with pytest.raises(ValueError, match="same"):
        data.build_panel(rk, un.iloc[1:], synthetic.SMALL, n_chars=None)
    bad = rk.copy(); bad.loc[0, "scale_den"] *= 1.01
    with pytest.raises(ValueError, match="divisor"):
        data.build_panel(bad, un, synthetic.SMALL, n_chars=None)
    with pytest.raises(ValueError, match="consecutive"):
        data.build_panel(rk[rk.date != rk.date.unique()[5]], un[un.date != un.date.unique()[5]], synthetic.SMALL, n_chars=None)


def test_last_return_is_hidden_and_never_enters_a_managed_portfolio_used_by_a_fit():
    p = synthetic.panel()
    last = p.T - 1
    assert np.isnan(p.r_exc[p.rows(last)]).all() and np.isfinite(p.r_exc[: p.offsets[last]]).all()
    Q, W, n = p.managed("cross_sectional_rank", "duration_spread")
    assert np.isnan(Q[last]).all() and np.isfinite(Q[:last]).all() and np.isfinite(W).all()


def test_loader_reads_search_months_only(tmp_path):
    cal = synthetic.SMALL
    rk, un = synthetic.frames(cal, extra_months=6)
    (tmp_path / "results").mkdir()
    rk.to_parquet(tmp_path / C.PANEL_RANKED); un.to_parquet(tmp_path / C.PANEL_UNRANKED)
    # the loader insists on 29 characteristics for the real files; read through its date filter with the test count
    months = pd.period_range(cal.first_month, periods=cal.n_months, freq="M")
    end = months[-1].to_timestamp(how="end").normalize()
    got = pd.read_parquet(tmp_path / C.PANEL_RANKED, filters=[("date", "<=", end)])
    assert got["date"].max() == end and len(got) < len(rk)
    with pytest.raises(ValueError, match="expected 29"):
        data.load_search_panel(tmp_path, cal)
    # the loader itself, run to the end on files that hold six later months
    p = data.load_search_panel(tmp_path, cal, n_chars=None)
    kept = int((rk["date"] <= end).sum())
    assert p.T == cal.n_months and str(p.months[-1]) == str(months[-1]) and len(p.r_exc) == kept < len(rk)
    assert p.sealed_from == cal.n_months - 1 and np.isnan(p.r_exc[p.rows(p.T - 1)]).all() and np.isfinite(p.r_exc[: p.offsets[p.T - 1]]).all()
    assert p.fingerprint["last_month"] == str(months[-1]) and len(p.fingerprint["ranked_sha256"]) == 64
    # the same loader on files where every later row has other values gives the same arrays
    rk2, un2 = rk.copy(), un.copy()
    later = rk2["date"] > end
    rk2.loc[later, "r_exc"] = 9.0; un2.loc[later, "c5"] = -3.0; rk2.loc[rk2["date"] == end, "r_exc"] = 5.0
    (tmp_path / "b" / "results").mkdir(parents=True)
    rk2.to_parquet(tmp_path / "b" / C.PANEL_RANKED); un2.to_parquet(tmp_path / "b" / C.PANEL_UNRANKED)
    q = data.load_search_panel(tmp_path / "b", cal, n_chars=None)
    np.testing.assert_array_equal(p.raw, q.raw); np.testing.assert_array_equal(p.ranked, q.ranked)
    np.testing.assert_array_equal(p.r_exc[: p.offsets[p.T - 1]], q.r_exc[: q.offsets[q.T - 1]]); assert np.isnan(q.r_exc[q.rows(q.T - 1)]).all()


def test_final_month_return_is_masked_before_the_finiteness_check():
    """Rows (the eligible bond-months) fixed. A missing return in the last book month is not an error and changes nothing;
    a missing return in any earlier month is an error."""
    cal = synthetic.SMALL
    rk, un = synthetic.frames(cal)
    rk, un = synthetic.cut(rk, cal), synthetic.cut(un, cal)
    last = rk["date"].max()
    a = data.build_panel(rk, un, cal, n_chars=None)
    miss = rk.copy(); miss.loc[miss["date"] == last, "r_exc"] = np.nan          # every final-month return missing
    b = data.build_panel(miss, un, cal, n_chars=None)
    part = rk.copy(); part.loc[part.index[part["date"] == last][:5], "r_exc"] = np.nan   # some missing, some finite
    c = data.build_panel(part, un, cal, n_chars=None)
    for q in (b, c):
        np.testing.assert_array_equal(a.r_exc, q.r_exc); np.testing.assert_array_equal(a.bond, q.bond); np.testing.assert_array_equal(a.offsets, q.offsets)
    early = rk.copy(); early.loc[early.index[early["date"] < last][7], "r_exc"] = np.nan
    with pytest.raises(ValueError, match="needed for the score"):
        data.build_panel(early, un, cal, n_chars=None)


def test_real_data_loader_refuses_a_calendar_beyond_the_search_period(tmp_path):
    later = C.Calendar(scored=77)                                             # one month past December 2013
    with pytest.raises(ValueError, match="sealed"):
        data.load_search_panel(tmp_path, later)
    assert C.Calendar().n_months == 125 and str(pd.period_range(C.SEARCH.first_month, periods=125, freq="M")[-1]) == C.SEARCH_LAST_MONTH


def test_reference_file_reader_stops_at_the_last_search_month(tmp_path):
    from llm_pipeline.stage3_search.evaluator import validate_reference as vr
    f = tmp_path / "m.csv"
    f.write_text("month,a,b\n2013-10-31,1.5,2\n2013-11-30,2.5,3\n2013-12-31,3.5,4\n2014-01-31,not-a-number,5\n2014-02-28,9,9\n")
    got = vr.read_reference_months(f, "2013-12")
    assert len(got) == 3 and got["a"].tolist() == [1.5, 2.5, 3.5] and str(got["month"].max().date()) == "2013-12-31"
    assert len(vr.read_reference_months(f, "2013-11")) == 2
    (tmp_path / "bad.csv").write_text("date,a\n2013-10-31,1\n")
    with pytest.raises(ValueError):
        vr.read_reference_months(tmp_path / "bad.csv", "2013-12")


def test_reference_file_reader_refuses_a_month_it_cannot_recognise(tmp_path):
    from llm_pipeline.stage3_search.evaluator import validate_reference as vr
    for bad in ('month,a\n"2013-10-31",1\n"2014-01-31",9\n', "month,a\n 2013-10-31,1\n 2014-01-31,9\n", "month,a\n31/10/2013,1\n"):
        f = tmp_path / "q.csv"; f.write_text(bad)
        with pytest.raises(ValueError, match="plain YYYY-MM"):
            vr.read_reference_months(f, "2013-12")
