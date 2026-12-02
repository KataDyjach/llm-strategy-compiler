"""Future return availability may affect measurement, never the current formation book."""
import numpy as np
import pandas as pd
import pytest

from reference_pipeline import formation_reference as ref
from llm_pipeline.stage2_codegen import formation_grading as fg


def test_missing_entire_future_row_cannot_change_ranks_forecasts_or_weights():
    n = 12
    keys = pd.DataFrame({"cusip": [f"{i:09}" for i in range(n)], "date": pd.Timestamp("2019-08-31")})
    features = keys.assign(oas=np.linspace(.01,.02,n), spread_dur=3., rating=5., fce_val=500_000.,
                           signal=[0,2,1,3,4,5,6,7,8,9,10,11])
    coupon = keys[["cusip"]].assign(coupon_type="F")
    issue = keys[["cusip"]].assign(offering_date="2010-01-01", maturity="2030-01-01",
                                   private_placement="N", rule_144a="N")
    ice = keys.rename(columns={"date":"fdate"}).assign(rating_spm_lo=5.,comp_lo=5.,amt_lo=500_000.,in_default_lo=False,retired_at_formation=False)
    cols = list(features.columns[2:])
    formation, _ = ref.formation_panel(features, cols, coupon, issue, ice)
    assert len(formation) == n
    closed = ice.copy()
    closed.loc[0, "retired_at_formation"] = True
    survivor, _ = ref.formation_panel(features, cols, coupon, issue, closed)
    assert len(survivor) == n-1 and keys.cusip[0] not in set(survivor.cusip)
    assert survivor.signal.nunique() == n-1 and survivor.signal.min() == -.5
    pay = keys.assign(date=pd.Timestamp("2019-09-30"),ret_vw=np.arange(n)/100,tret=.001)
    complete = ref.attach_outcomes(formation, pay)
    late = pay.iloc[1:].copy().assign(ret_vw=100.)
    late.loc[late.index[-1], "tret"] = np.nan
    incomplete = ref.attach_outcomes(formation, late)
    assert len(incomplete) == n and incomplete.r_dts.isna().sum() == 2
    pd.testing.assert_frame_equal(complete.drop(columns=["r_exc","r_dts"]), incomplete.drop(columns=["r_exc","r_dts"]))
    g = np.array([[.8,.2], [.3,.9]])
    hist = np.array([[.01,-.02,.03,.04], [.02,.01,-.03,.04]])
    def weights(panel):
        return ref.target_weights(panel[["signal"]].assign(const=1.),g,hist)
    w, other = weights(complete), weights(incomplete)
    for a,b in zip(w,other):
        np.testing.assert_array_equal(a,b)
    assert w[2][0] != 0 and abs(w[3][0]) > 0
    bad = incomplete.dropna(subset=["r_dts"])
    assert set(bad.cusip) != set(complete.cusip)


def test_unpriced_short_and_long_and_zero_positions():
    book = pd.Series([-.3, .5, 0.],index=["a","b","c"])
    observed, n, exposure, gross = ref.payoff(book,pd.Series({"b":.1}))
    assert observed == pytest.approx(.05) and n==1 and exposure == pytest.approx(.3) and np.isnan(gross)
    assert ref.payoff(book,pd.Series({"a":-.1,"b":.1})) == pytest.approx((.08,0,0,.08))
    component, n, exposure, gross = ref.payoff(book,pd.Series(dtype=float))
    assert np.isnan(component) and n==2 and exposure==pytest.approx(.8) and np.isnan(gross)


def test_grader_rejects_fabricated_payoff_and_dropped_holding_when_sharpes_unknown():
    m = pd.Timestamp("2020-01-31")
    ref_out = {"monthly.csv": pd.DataFrame({"month": [m], **{c:[1.] for c in fg.FORMATION_MONTHLY}}),
               "smoothing.csv": pd.DataFrame({"portfolio":["spread"], "gamma":[0.], "gross_sharpe":[np.nan],
                                              "net_sharpe":[np.nan], "turnover":[.3]}),
               "portfolio_weights.parquet": pd.DataFrame({"month":[m,m],"cusip":["a","b"],"portfolio":["spread","spread"],
                                                         "scaled_weight":[-.1,.5],"dollar_position":[-.3,.5]}),
               "tangency_factor_weights.parquet": pd.DataFrame({"month":[m],"factor":[1],"weight":[.75]})}
    for c in ("ls_gross","tangency_gross"):
        ref_out["monthly.csv"][c] = np.nan
    correct = fg.score(ref_out,ref_out)
    assert correct["outcome"]=="equivalent" and not correct["full_performance_verifiable"]
    fabricated = dict(ref_out, **{"monthly.csv":ref_out["monthly.csv"].assign(ls_gross=0.)})
    assert fg.score(fabricated,ref_out)["outcome"]=="ran_but_wrong"
    removed = dict(ref_out, **{"portfolio_weights.parquet":ref_out["portfolio_weights.parquet"].iloc[1:]})
    assert fg.score(removed,ref_out)["outcome"]=="ran_but_wrong"


def test_unsealed_reference_refused(tmp_path):
    with pytest.raises(ValueError,match="Formation-first"):
        fg.check_seal(tmp_path)


def test_retirement_uses_session_and_public_date_before_formation():
    from reference_pipeline.formation_retirements import mark_retirements
    # Friday is the last trading day. The month ends on Sunday.
    frame = pd.DataFrame({"cusip": [f"{i:09}" for i in range(7)], "fdate": pd.Timestamp("2019-03-31")})
    records = pd.DataFrame({
        "cusip": frame.cusip[:6],
        "public_date": ["2019-03-20", "2019-03-20", "2019-03-20", "2019-03-29", "2019-04-02", "2019-03-27"],
        "effective_date": ["2019-03-27", "2019-03-29", "2019-03-30", "2019-03-28", "2019-03-28", "2019-04-02"],
    })
    got = mark_retirements(frame, records, ["2019-03-28", "2019-03-29"])
    assert got.retired_at_formation.tolist() == [True, True, False, False, False, False, False]
    bad = pd.concat([records, records.iloc[[0]]])
    with pytest.raises(ValueError, match="each final retirement"):
        mark_retirements(frame, bad, ["2019-03-29"])
