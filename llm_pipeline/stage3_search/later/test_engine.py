"""Synthetic later-period regressions. These tests never open the researcher's prepared files."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from llm_pipeline.stage3_search.evaluator import als, config as C, data, interface, model, synthetic
from llm_pipeline.stage3_search.later import engine


SPREAD = dict(factors=1, return_scaling="none", characteristics="cross_sectional_rank",
              fit_history="expanding", pricing_alpha="restricted", factor_mean="full",
              smoothing=0.5, entry_fraction="one_fifth", leg_weights="equal", retention_buffer=10)
TANGENCY = {key: value for key, value in SPREAD.items()
            if key not in ("entry_fraction", "leg_weights", "retention_buffer")}
TANGENCY.update(covariance_history="full", covariance_estimator="sample")


def hand_frames():
    """Ten named bonds and known ranks, with a former long in the buffer from December onwards."""
    months = engine.MONTHS
    n = 10
    t = np.repeat(np.arange(len(months)), n)
    b = np.tile(np.arange(n), len(months))
    dates = months.to_timestamp(how="end").normalize().repeat(n)
    raw = pd.DataFrame(dict(cusip=np.take(list("ABCDEFGHIJ"), b), date=dates, spread_dur=3 + b / 20,
                            oas=.01 + b / 1000, bond_vol_m=.01 + b / 1000, fce_val=100 + b))
    # Include the full schema expected from the production prepared files.
    for j in range(25):
        raw[f"synthetic_{j}"] = b + 0.001 * j
    ranked = raw.copy()
    # Descending ranks. A,B initially long; C overtakes B in December. I,J remain short.
    order = np.tile(np.arange(10, 0, -1), (len(months), 1))
    order[months >= "2013-12"] = [10, 8, 9, 7, 6, 5, 4, 3, 2, 1]
    order[-1] = [7, 6, 5, 10, 9, 8, 4, 3, 2, 1]  # now D,E enter, old longs fall below buffer
    ranked["spread_dur"] = order[t, b]
    ranked["r_exc"] = 0.001 * (b + 1) + 0.00001 * (t % 5) * b
    ranked["scale_den"] = np.maximum(.25, 4.25 * raw.spread_dur * raw.oas)
    return ranked, raw


def ranked_fit(panel, path, t, previous):
    # Transparent model for the hand-calculated cash flows. Only the first rank loads on the factor.
    gamma = np.zeros((panel.L, 1))
    gamma[0, 0] = 1.0
    return SimpleNamespace(gamma=gamma, factors=np.ones((1, t)), t=t)


def test_loader_projects_returns_through_august_and_boundary_features_only(tmp_path, monkeypatch):
    ranked, raw = hand_frames()
    (tmp_path / "results").mkdir()
    # A later poison row; another poison value in the last book's return.
    for frame, path in [(ranked, C.PANEL_RANKED), (raw, C.PANEL_UNRANKED)]:
        beyond = frame.iloc[[-1]].assign(date=pd.Timestamp("2020-10-31"), spread_dur=np.inf)
        if "r_exc" in frame:
            frame.loc[frame.date >= "2020-09-01", "r_exc"] = np.inf
        pd.concat([frame, beyond], ignore_index=True).to_parquet(tmp_path / path)
    received = []
    real_read = pd.read_parquet

    def traced(path, **kwargs):
        result = real_read(path, **kwargs)
        received.append((set(result.columns), result.date.max(), result.date.min()))
        return result

    monkeypatch.setattr(pd, "read_parquet", traced)
    panel = engine.load_later_panel(tmp_path)
    assert len(received) == 3
    assert all(end <= pd.Timestamp("2020-09-30") for _, end, _ in received)
    assert [(end, start) for cols, end, start in received if "r_exc" in cols] == [
        (pd.Timestamp("2020-08-31"), pd.Timestamp("2003-08-31"))]
    assert panel.months.equals(engine.MONTHS)
    assert np.isnan(panel.r_exc[panel.rows(engine.LATER.last_book)]).all()
    assert np.isfinite(panel.r_exc[panel.rows(engine.LATER.last_book - 1)]).all()


def test_january_retains_december_membership_and_dollars_and_september_finishes_august(monkeypatch):
    ranked, raw = hand_frames()
    panel = data.build_panel(ranked, raw, engine.LATER)
    seen = []

    def traced(panel, path, t, previous):
        assert t == engine.LATER.first_book if previous is None else t == previous.t + 1
        seen.append(t)
        return ranked_fit(panel, path, t, previous)

    monkeypatch.setattr(model, "fit_month", traced)
    result = engine.evaluate_later(panel, "spread", SPREAD)
    assert result["error"] is None and len(result["search_rows"]) == 76
    assert seen == list(range(36, 206))
    jan, aug = result["rows"][0], result["rows"][-1]
    assert [row["month"] for row in result["rows"]] == list(pd.period_range("2014-01", "2020-08", freq="M").astype(str))
    # November held +1/2 A, +1/2 B. Dec held +5/12 A, +5/12 B, +1/6 C.
    # January A,B,C hold 3/8, 3/8 and 1/4. B is outside the entry group but within retention.
    jan_t = 125
    weights = np.array([.375, .375, .25, 0, 0, 0, 0, 0, -.5, -.5])
    assert jan["gross"] == pytest.approx(weights @ panel.r_exc[panel.rows(jan_t)])
    assert jan["n_held"] == 5 and jan["n_eligible"] == 10
    assert jan["holding_hhi"] == pytest.approx((weights @ weights) / 4)
    assert jan["exposure"] == pytest.approx(2)
    assert jan["concentration"] == pytest.approx(.25)
    assert jan["trade"] == pytest.approx(1 / 12)
    assert jan["turnover"] == pytest.approx(1 / 24)
    # No gross September return exists. September replaces the three longs by D/E,
    # trading half the long side out and half in. This cost belongs to August.
    assert aug["trade"] == pytest.approx(1)
    assert aug["cost"] == pytest.approx(.00189)
    assert aug["net"] == pytest.approx(aug["gross"] - .00189)


@pytest.mark.parametrize("strategy,cfg", [("spread", SPREAD), ("tangency", TANGENCY)])
def test_causal_actual_fits_reproduce_search_and_future_perturbation_cannot_change_earlier_rows(strategy, cfg, tmp_path):
    ranked, raw = synthetic.frames(engine.LATER, n_bonds=35, n_factors=1, n_chars=4, seed=17)
    base = data.build_panel(ranked, raw, engine.LATER, n_chars=None)
    # A shock to one bond in June 2014 can affect June's payoff and June's forward cost,
    # but cannot affect any result through May, including the cost of forming the June book.
    altered = ranked.copy()
    hit = altered.index[altered.date == "2014-06-30"][0]
    altered.loc[hit, "r_exc"] += 0.25
    perturbed = data.build_panel(altered, raw, engine.LATER, n_chars=None)
    cfg = dict(cfg, fit_history="rolling_60")
    before = engine.evaluate_later(base, strategy, cfg)
    after = engine.evaluate_later(perturbed, strategy, cfg)
    assert before["error"] == after["error"] is None
    cut = data.build_panel(synthetic.cut(ranked, C.SEARCH), synthetic.cut(raw, C.SEARCH), C.SEARCH,
                           n_chars=None, fingerprint={"test": "fixed synthetic holdout pair"})
    original = interface.BondEvaluator(tmp_path, panel=cut)
    assert original(strategy, cfg) == (before["search_score_millionths"], None)
    assert before["search_score_millionths"] == after["search_score_millionths"]
    # BLAS dot products can differ at the final binary digit with a fresh array alignment.
    pd.testing.assert_frame_equal(pd.DataFrame(before["search_rows"]), pd.DataFrame(after["search_rows"]),
                                  rtol=1e-12, atol=1e-13)
    pd.testing.assert_frame_equal(pd.DataFrame(before["rows"][:5]), pd.DataFrame(after["rows"][:5]),
                                  rtol=1e-12, atol=1e-13)
    assert any(abs(a["net"] - b["net"]) > 1e-8 for a, b in zip(before["rows"][5:], after["rows"][5:]))


def test_later_failure_preserves_search_performance_and_technical_errors_propagate(monkeypatch):
    ranked, raw = hand_frames()
    panel = data.build_panel(ranked, raw, engine.LATER)

    def later_failure(panel, path, t, prev):
        if t == engine.LATER.first_scored + 9:
            raise als.FitFailed("synthetic injected failure")
        return ranked_fit(panel, path, t, prev)

    monkeypatch.setattr(model, "fit_month", later_failure)
    result = engine.evaluate_later(panel, "spread", SPREAD)
    assert result["error"] == "FIT_FAILED" and "2014-10" in result["detail"]
    assert result["rows"] == [] and len(result["search_rows"]) == 76
    assert isinstance(result["search_score_millionths"], int)

    def technical(*args):
        raise OSError("synthetic disk problem")

    monkeypatch.setattr(model, "fit_month", technical)
    with pytest.raises(OSError, match="synthetic disk problem"):
        engine.evaluate_later(panel, "spread", SPREAD)


def test_flat_later_result_keeps_the_eighty_observed_returns(monkeypatch):
    ranked, raw = hand_frames()
    ranked.loc[ranked.date >= "2014-01-01", "r_exc"] = 0
    # Keep holdings fixed across the entire holdout, including the terminal trade.
    ranked["spread_dur"] = ranked.cusip.map(dict(zip("ABCDEFGHIJ", range(10, 0, -1))))
    panel = data.build_panel(ranked, raw, engine.LATER)
    monkeypatch.setattr(model, "fit_month", ranked_fit)
    result = engine.evaluate_later(panel, "spread", SPREAD)
    assert result["error"] == "UNDEFINED_SCORE" and len(result["rows"]) == 80
    assert all(row["net"] == 0 for row in result["rows"])


def test_later_tied_signals_cannot_silently_shorten_the_scored_sample(monkeypatch):
    ranked, raw = hand_frames()
    # With all spread signals identical, the frozen construction removes bonds that
    # would belong to both legs. It must fail this selection instead of omitting April.
    ranked.loc[ranked.date == "2018-04-30", "spread_dur"] = 1.0
    panel = data.build_panel(ranked, raw, engine.LATER)
    monkeypatch.setattr(model, "fit_month", ranked_fit)
    result = engine.evaluate_later(panel, "spread", SPREAD)
    assert result["error"] == "PORTFOLIO_FAILED" and "2018-04" in result["detail"]
    assert result["rows"] == [] and len(result["search_rows"]) == 76
    assert isinstance(result["search_score_millionths"], int)
