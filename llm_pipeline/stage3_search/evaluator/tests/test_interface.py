"""The evaluator interface, its caches, the search-period dates and temporal isolation (protocol pages 6, 9, 14, 17)."""
import dataclasses
import json

import numpy as np
import pandas as pd
import pytest

from llm_pipeline.stage3_search.evaluator import als, catalogue, config as C, data, interface, model, portfolio as P, synthetic

CAL = synthetic.SMALL
SPREAD = {"factors": 2, "return_scaling": "duration_spread", "characteristics": "cross_sectional_rank", "fit_history": "expanding",
          "pricing_alpha": "restricted", "factor_mean": "full", "smoothing": 0.3, "entry_fraction": "one_fifth",
          "leg_weights": "equal", "retention_buffer": 5}
TANGENCY = {"factors": 2, "return_scaling": "historical_volatility", "characteristics": "clipped_z_score", "fit_history": "rolling_60",
            "pricing_alpha": "unrestricted", "factor_mean": "half_blend", "smoothing": 0.5, "covariance_history": "recent_36",
            "covariance_estimator": "ledoit_wolf"}


@pytest.fixture(scope="module")
def pan():
    return synthetic.panel(CAL, alpha_scale=0.05)


def make(tmp_path, pan, name="cache", **kw):
    return interface.BondEvaluator(tmp_path / name, panel=pan, calendar=CAL, **kw)


def test_returns_integer_millionths_or_a_fixed_code(tmp_path, pan):
    ev = make(tmp_path, pan)
    for strategy, cfg in (("spread", SPREAD), ("tangency", TANGENCY)):
        score, err = ev(strategy, dict(cfg))
        assert err is None and type(score) is int
        rec = ev.private_record(strategy, dict(cfg))
        assert score == P.millionths(float(rec["score_repr"])) and rec["private"]["scored_months"] == CAL.scored
    assert isinstance(ev.version, str) and ev.version.startswith("stage3-bond-evaluator/")
    assert callable(ev) and getattr(ev, "version", "unnamed") != "unnamed"    # what the v46 runner records in meta.json


def test_score_is_the_net_sharpe_of_the_scored_months_only(tmp_path, pan):
    ev = make(tmp_path, pan)
    score, _ = ev("spread", dict(SPREAD))
    acc = ev.series("spread", dict(SPREAD))
    assert len(acc.t) == CAL.warmup + CAL.scored and acc.t[0] == CAL.first_book and acc.t[-1] == CAL.last_scored
    sel = P.scored(acc, CAL)
    assert sel.sum() == CAL.scored and not sel[: CAL.warmup].any()            # the warm-up books are unscored
    net = acc.gross - C.COST_RATE * acc.trade
    assert score == P.millionths(np.sqrt(12) * net[sel].mean() / net[sel].std(ddof=1))
    assert np.isfinite(acc.trade[-1])                                         # the last scored month has its forward cost


def test_fresh_and_cached_scores_are_identical(tmp_path, pan):
    cfgs = [("spread", dict(SPREAD, smoothing=g / 10, retention_buffer=b)) for g in (0, 4, 9) for b in (0, 10)] + \
           [("tangency", dict(TANGENCY, smoothing=g / 10)) for g in (0, 7)]
    a = make(tmp_path, pan, "a")
    first = [a(s, dict(c)) for s, c in cfgs]
    assert a.stats["fresh"] == len(cfgs) and a.stats["cache_hits"] == 0
    again = [a(s, dict(c)) for s, c in cfgs]                                  # in-memory cache
    b = make(tmp_path, pan, "a")                                              # warm cache on disk, new object
    warm = [b(s, dict(c)) for s, c in cfgs]
    assert b.stats["fresh"] == 0 and b.stats["cache_hits"] == len(cfgs) and b.stats["fits_computed"] == 0
    c = make(tmp_path, pan, "c")                                              # cold cache, recomputed from nothing
    cold = [c(s, dict(cc)) for s, cc in cfgs]
    assert first == again == warm == cold and a.version == b.version == c.version
    assert all(type(x[0]) is int for x in first)


def test_one_factor_alias_and_non_canonical_input(tmp_path, pan):
    ev = make(tmp_path, pan)
    d = catalogue.domain()
    base = dict(TANGENCY, factors=1)
    canon = [d.read_proposal("tangency", x)[0] for x in
             (dict(base, covariance_estimator="sample"), dict(base, covariance_estimator="ledoit_wolf"),
              dict(base, covariance_estimator=None), {k: v for k, v in base.items() if k != "covariance_estimator"})]
    assert all(c == canon[0] for c in canon) and canon[0]["covariance_estimator"] == "sample"
    r = [ev("tangency", c) for c in canon]
    assert len(set(r)) == 1 and ev.stats["fresh"] == 1 and ev.stats["cache_hits"] == 3
    with pytest.raises(ValueError):                                           # the runner canonicalises; the evaluator insists
        ev("tangency", dict(base, covariance_estimator="ledoit_wolf"))
    with pytest.raises(ValueError):
        ev("spread", dict(SPREAD, covariance_history="full"))
    with pytest.raises(ValueError):
        ev("spread", dict(SPREAD, smoothing=0.35))


def test_deterministic_failures_are_cached_codes(tmp_path, pan):
    small = synthetic.panel(CAL, n_chars=6)                                   # 7 instruments: 8 factors cannot be fitted
    ev = interface.BondEvaluator(tmp_path / "f", panel=small, calendar=CAL)
    bad = dict(SPREAD, factors=8)
    assert ev("spread", dict(bad)) == (None, "FIT_FAILED")
    assert ev("spread", dict(bad, smoothing=0.9)) == (None, "FIT_FAILED")     # every setting on the failed path fails
    assert ev("tangency", dict(TANGENCY, factors=8, return_scaling="duration_spread", characteristics="cross_sectional_rank",
                               fit_history="expanding", pricing_alpha="restricted")) == (None, "FIT_FAILED")
    ev2 = interface.BondEvaluator(tmp_path / "f", panel=small, calendar=CAL)
    assert ev2("spread", dict(bad)) == (None, "FIT_FAILED") and ev2.stats["cache_hits"] == 1 and ev2.stats["fits_computed"] == 0
    assert ev("spread", dict(SPREAD))[1] is None                              # other paths stay available
    cov = ev.coverage("spread")
    assert cov["valid"] == 1 and cov["failed"] == 2 and cov["failed_by_code"] == {"FIT_FAILED": 2} and not cov["complete"]
    assert cov["unevaluated"] == cov["catalogue"] - 3 == 103680 - 3


def test_portfolio_failure_and_undefined_score_codes(tmp_path, pan, monkeypatch):
    ev = make(tmp_path, pan)
    real = P.spread_scaled_targets
    def empty_side(signal, *a, **k):
        if len(signal) % 2 == 0:
            raise P.PortfolioFailed("spread: a side of the portfolio is empty")
        return real(signal, *a, **k)
    monkeypatch.setattr(P, "spread_scaled_targets", empty_side)
    assert ev("spread", dict(SPREAD)) == (None, "PORTFOLIO_FAILED")
    monkeypatch.setattr(P, "spread_scaled_targets", real)
    monkeypatch.setattr(P, "sharpe", lambda *a, **k: (_ for _ in ()).throw(P.UndefinedScore("zero dispersion")))
    assert ev("spread", dict(SPREAD, smoothing=0.1)) == (None, "UNDEFINED_SCORE")
    monkeypatch.undo()
    assert ev("spread", dict(SPREAD)) == (None, "PORTFOLIO_FAILED")           # a deterministic failure stays cached


def test_technical_incident_is_logged_not_cached_and_raised(tmp_path, pan, monkeypatch):
    ev = make(tmp_path, pan)
    monkeypatch.setattr(P, "account", lambda *a, **k: (_ for _ in ()).throw(OSError("disk")))
    with pytest.raises(OSError):
        ev("spread", dict(SPREAD))
    monkeypatch.undo()
    lines = (tmp_path / "cache" / "incidents.jsonl").read_text().splitlines()
    assert len(lines) == 1 and json.loads(lines[0])["type"] == "OSError"
    assert ev.stats["fresh"] == 0 and ev("spread", dict(SPREAD))[1] is None and ev.stats["fresh"] == 1


def test_fit_cache_is_by_path_and_month_and_resumes(tmp_path, pan):
    ev = make(tmp_path, pan)
    path = model.ModelPath.of(SPREAD)
    full = ev.fits(path)
    d = ev._path_dir(path)
    files = sorted(p.name for p in d.glob("t*.npz"))
    assert files == [f"t{t:03d}.npz" for t in range(CAL.first_book, CAL.last_book + 1)]
    status = json.loads((d / "path.json").read_text())
    assert status["status"] == "complete" and len(status["fits"]) == len(files) and all(f["converged"] for f in status["fits"])
    assert status["fits"][0]["start"] == "svd" and all(f["start"] == "previous fit" for f in status["fits"][1:])
    # a second cache holding only the first three months: the rest is computed from the stored third month
    ev2 = make(tmp_path, pan, "partial")
    d2 = ev2._path_dir(path); d2.mkdir(parents=True)
    for name in files[:3]:
        (d2 / name).write_bytes((d / name).read_bytes())
    again = ev2.fits(path)
    assert ev2.stats["fits_loaded"] == 3 and ev2.stats["fits_computed"] == len(files) - 3
    status2 = json.loads((d2 / "path.json").read_text())                     # the record also lists the fits found on disk
    assert [r["t"] for r in status2["fits"]] == list(range(CAL.first_book, CAL.last_book + 1)) and status2["status"] == "complete"
    for t in full:
        np.testing.assert_array_equal(full[t].gamma, again[t].gamma); np.testing.assert_array_equal(full[t].payoffs, again[t].payoffs)
    assert ev2("spread", dict(SPREAD)) == ev("spread", dict(SPREAD))


def test_in_memory_targets_are_kept_apart_by_every_setting(tmp_path, pan):
    ev = make(tmp_path, pan)
    base = dict(TANGENCY, fit_history="expanding")
    path = model.ModelPath.of(base)
    seen = {}
    for mean in ("full", "half_blend", "recent_36"):
        for hist in ("full", "recent_36"):
            for est in ("sample", "ledoit_wolf"):
                cfg = dict(base, factor_mean=mean, covariance_history=hist, covariance_estimator=est)
                seen[(mean, hist, est)] = ev._targets_of("tangency", cfg, path)[-1].scaled
    keys = list(seen)
    for a in range(len(keys)):
        for b in range(a + 1, len(keys)):
            assert np.abs(seen[keys[a]] - seen[keys[b]]).max() > 0, (keys[a], keys[b])
    sp = model.ModelPath.of(SPREAD)
    fits = ev.fits(sp)
    got = {}
    for m in ("full", "recent_36"):
        for e in ("one_tenth", "one_third"):
            for w in ("equal", "amount_outstanding"):
                for b in (0, 10):                                             # filled in one pass, then read back from the cache
                    got[(m, e, w, b)] = ev._targets_of("spread", dict(SPREAD, factor_mean=m, entry_fraction=e, leg_weights=w, retention_buffer=b), sp)
    for (m, e, w, b), cached in got.items():                                  # each cached entry is the direct result for ITS settings
        direct = P.spread_targets(pan, fits, sp, CAL, m, e, w, b)
        again = ev._targets_of("spread", dict(SPREAD, factor_mean=m, entry_fraction=e, leg_weights=w, retention_buffer=b), sp)
        assert again is cached
        for x, y in zip(cached, direct):
            np.testing.assert_array_equal(x.scaled, y.scaled)
    assert not np.array_equal(got[("full", "one_tenth", "equal", 0)][-1].scaled, got[("full", "one_third", "equal", 0)][-1].scaled)
    assert not np.array_equal(got[("full", "one_third", "equal", 0)][-1].scaled, got[("full", "one_third", "amount_outstanding", 0)][-1].scaled)
    assert any(not np.array_equal(x.scaled, y.scaled) for x, y in zip(got[("full", "one_third", "equal", 0)], got[("full", "one_third", "equal", 10)]))


def test_cache_namespace_follows_code_and_data(tmp_path, pan, monkeypatch):
    a = make(tmp_path, pan)
    other = synthetic.panel(CAL, alpha_scale=0.05, seed=2)
    b = interface.BondEvaluator(tmp_path / "cache", panel=other, calendar=CAL)
    assert a.result_ns != b.result_ns and a.fit_ns != b.fit_ns and a.version != b.version
    monkeypatch.setattr(C, "code_fingerprint", lambda files=C.SOURCE_FILES: "changed" + str(len(files)))
    c = make(tmp_path, pan)
    assert c.result_ns != a.result_ns and c.fit_ns != a.fit_ns


def test_retention_uses_last_months_target_membership(tmp_path, pan):
    ev = make(tmp_path, pan)
    path = model.ModelPath.of(SPREAD)
    fits = ev.fits(path)
    tg = P.spread_targets(pan, fits, path, CAL, "full", "one_fifth", "equal", 10)
    Z = pan.instruments(path.characteristics)
    for i in range(1, len(tg)):
        t = tg[i].t; rows = pan.rows(t); f = fits[t]
        s = (Z[rows] @ f.gamma[:, :2]) @ f.factors.mean(axis=1)
        prev_long = np.isin(tg[i].bond, tg[i - 1].bond[tg[i - 1].scaled > 0])
        keep = prev_long & (s >= P.reference_percentile(s, 70.0)) & ~(s <= P.reference_percentile(s, 20.0))
        expect = (s >= P.reference_percentile(s, 80.0)) | keep
        np.testing.assert_array_equal(tg[i].scaled > 0, expect)
    assert sum(mt.log["kept_long"] for mt in tg) > 0
    i = next(i for i in range(1, len(tg)) if len(np.setdiff1d(tg[i].bond, tg[i - 1].bond)))    # bonds absent last month ...
    newcomers = np.isin(tg[i].bond, np.setdiff1d(tg[i].bond, tg[i - 1].bond))
    rows = pan.rows(tg[i].t); f = fits[tg[i].t]
    s = (Z[rows] @ f.gamma[:, :2]) @ f.factors.mean(axis=1)
    np.testing.assert_array_equal((tg[i].scaled > 0)[newcomers], (s >= P.reference_percentile(s, 80.0))[newcomers])   # ... enter by the entry rule only


# ---------------------------------------------------------------- temporal isolation (page 14)
def _evaluator_from_frames(tmp_path, rk, un, name):
    p = data.build_panel(synthetic.cut(rk, CAL), synthetic.cut(un, CAL), CAL, seal_last=True, n_chars=None,
                         fingerprint={"synthetic": name})
    return interface.BondEvaluator(tmp_path / name, panel=p, calendar=CAL), p


def test_later_data_and_the_last_return_cannot_change_a_search_result(tmp_path):
    rk, un = synthetic.frames(CAL, extra_months=8, alpha_scale=0.05)
    months = np.sort(rk["date"].unique())
    last_search = months[CAL.n_months - 1]
    a, pa = _evaluator_from_frames(tmp_path, rk, un, "a")
    rk2, un2 = rk.copy(), un.copy()
    later = rk2["date"] > last_search                                         # same rows (the mask is fixed), other values
    rk2.loc[later, "r_exc"] = rk2.loc[later, "r_exc"] * -5 + 1
    for c in un2.columns[2:]:
        if c not in ("spread_dur", "oas"):
            un2.loc[later, c] = un2.loc[later, c].to_numpy()[::-1]
            rk2.loc[later, c] = rk2.loc[later, c].to_numpy()[::-1]
    rk2.loc[rk2["date"] == last_search, "r_exc"] = 9.99                       # December's return is never used
    b, pb = _evaluator_from_frames(tmp_path, rk2, un2, "b")
    for strategy, cfg in (("spread", SPREAD), ("tangency", TANGENCY)):
        assert a(strategy, dict(cfg)) == b(strategy, dict(cfg))
        ra, rb = a.private_record(strategy, dict(cfg)), b.private_record(strategy, dict(cfg))
        assert ra["score_repr"] == rb["score_repr"] and ra["private"]["series"] == rb["private"]["series"]
        (_, ha), (_, hb) = a.series(strategy, dict(cfg), keep_holdings=True), b.series(strategy, dict(cfg), keep_holdings=True)
        for (t1, b1, h1), (t2, b2, h2) in zip(ha, hb):
            np.testing.assert_array_equal(b1, b2); np.testing.assert_array_equal(h1, h2)


def test_changing_a_future_month_leaves_earlier_forecasts_and_holdings_unchanged(tmp_path):
    """Inside the search months: change returns and characteristics from month m on, eligibility rows fixed. Fits, forecasts
    and holdings of every month before m are identical; month m's own book may use its (lagged) characteristics."""
    rk, un = synthetic.frames(CAL, alpha_scale=0.05)
    months = np.sort(rk["date"].unique())
    m = CAL.first_book + 5
    a, pa = _evaluator_from_frames(tmp_path, rk, un, "a")
    rk2, un2 = rk.copy(), un.copy()
    fut = rk2["date"] >= months[m]
    rk2.loc[fut, "r_exc"] = rk2.loc[fut, "r_exc"] * 2 - 0.01
    for c in ("c5", "c6", "fce_val", "bond_vol_m"):
        v = un2.loc[fut, c].to_numpy(); un2.loc[fut, c] = v * 1.7
        rk2.loc[fut, c] = -rk2.loc[fut, c].to_numpy()
    b, pb = _evaluator_from_frames(tmp_path, rk2, un2, "b")
    for cfg_s, cfg_t in ((SPREAD, TANGENCY), (dict(SPREAD, leg_weights="amount_outstanding", characteristics="clipped_z_score",
                                                   pricing_alpha="unrestricted"), dict(TANGENCY, fit_history="expanding"))):
        for strategy, cfg in (("spread", cfg_s), ("tangency", cfg_t)):
            path = model.ModelPath.of(cfg)
            fa, fb = a.fits(path), b.fits(path)
            for t in range(CAL.first_book, m + 1):                            # the fit serving month m uses months < m only
                np.testing.assert_array_equal(fa[t].gamma, fb[t].gamma); np.testing.assert_array_equal(fa[t].payoffs, fb[t].payoffs)
            assert np.abs(fa[m + 1].gamma - fb[m + 1].gamma).max() > 0        # and the change does reach later fits
            (aa, ha), (ab, hb) = a.series(strategy, dict(cfg), keep_holdings=True), b.series(strategy, dict(cfg), keep_holdings=True)
            for (t1, b1, h1), (t2, b2, h2) in zip(ha, hb):
                if t1 < m:
                    np.testing.assert_array_equal(h1, h2)
            k = m - CAL.first_book
            np.testing.assert_array_equal(aa.gross[: k], ab.gross[: k])
            np.testing.assert_array_equal(aa.trade[: k - 1], ab.trade[: k - 1])


def test_finite_or_missing_final_return_gives_identical_holdings_trades_costs_and_scores(tmp_path):
    rk, un = synthetic.frames(CAL, alpha_scale=0.05)
    last = np.sort(rk["date"].unique())[CAL.n_months - 1]
    miss = rk.copy(); miss.loc[miss["date"] == last, "r_exc"] = np.nan
    a, _ = _evaluator_from_frames(tmp_path, rk, un, "finite")
    b, _ = _evaluator_from_frames(tmp_path, miss, un, "missing")
    for strategy, cfg in (("spread", SPREAD), ("tangency", TANGENCY)):
        assert a(strategy, dict(cfg)) == b(strategy, dict(cfg)) and a(strategy, dict(cfg))[1] is None
        ra, rb = a.private_record(strategy, dict(cfg)), b.private_record(strategy, dict(cfg))
        assert ra["score_repr"] == rb["score_repr"] and ra["private"]["series"] == rb["private"]["series"]
        (xa, ha), (xb, hb) = a.series(strategy, dict(cfg), keep_holdings=True), b.series(strategy, dict(cfg), keep_holdings=True)
        np.testing.assert_array_equal(xa.trade, xb.trade); np.testing.assert_array_equal(xa.cost, xb.cost)
        assert len(ha) == len(hb) == CAL.warmup + CAL.scored + 1
        for (t1, b1, h1), (t2, b2, h2) in zip(ha, hb):
            np.testing.assert_array_equal(b1, b2); np.testing.assert_array_equal(h1, h2)
        tv = ra["private"]["series"]["turnover"]
        assert len(tv) == CAL.warmup + CAL.scored and all(x is None or x >= 0 for x in tv)
        np.testing.assert_allclose([x for x in tv], xa.trade / xa.exposure)


def test_constant_profit_through_the_public_call_is_undefined_not_a_huge_score(tmp_path):
    """Ten bonds whose characteristics and returns never change: 0.1 every month and no trade."""
    cal = CAL
    n, chars = 10, ["spread_dur", "oas", "bond_vol_m", "fce_val"]
    raw = np.random.default_rng(26).uniform(0.05, 0.1, (n, 4)); raw[:, 0] = np.linspace(1, 2, n)
    ranks = data.rank_scale(raw)
    rks, uns = [], []
    for month in pd.period_range(cal.first_month, periods=cal.n_months, freq="M"):
        rk, un = pd.DataFrame(ranks, columns=chars), pd.DataFrame(raw, columns=chars)
        for f in (rk, un):
            f["date"] = month.to_timestamp(how="end").normalize(); f["cusip"] = [f"B{i}" for i in range(n)]
        rk["r_exc"] = np.linspace(-0.05, 0.05, n); rk["scale_den"] = np.maximum(C.DTS_FLOOR, C.DTS_FACTOR * raw[:, 0] * raw[:, 1])
        rks.append(rk); uns.append(un)
    panel = data.build_panel(pd.concat(rks), pd.concat(uns), cal, n_chars=None, fingerprint={"synthetic": "constant"})
    ev = interface.BondEvaluator(tmp_path / "c", panel=panel, calendar=cal)
    cfg = dict(factors=1, return_scaling="none", characteristics="cross_sectional_rank", fit_history="expanding", pricing_alpha="restricted",
               factor_mean="full", smoothing=0.0, entry_fraction="one_tenth", leg_weights="equal", retention_buffer=0)
    acc = ev.series("spread", cfg)
    net = acc.net[P.scored(acc, cal)]
    assert np.unique(net).tolist() == [0.1] and (acc.trade == 0).all()
    assert ev("spread", cfg) == (None, "UNDEFINED_SCORE")
    tan = dict(factors=1, return_scaling="none", characteristics="cross_sectional_rank", fit_history="expanding", pricing_alpha="restricted",
               factor_mean="full", smoothing=0.0, covariance_history="full", covariance_estimator="sample")
    fits = ev.fits(model.ModelPath.of(tan))                                   # the fit succeeds; the failure is the zero-risk portfolio
    pay = fits[cal.first_book].payoffs
    assert P.no_dispersion(pay[0]) and P.sample_covariance(pay).tolist() == [[0.0]]
    assert ev("tangency", tan) == (None, "PORTFOLIO_FAILED")
    assert "no predicted variance" in ev.private_record("tangency", tan)["error_detail"]


def test_two_objects_on_one_cache_never_store_a_setting_twice(tmp_path, pan):
    a = make(tmp_path, pan)
    first = dict(SPREAD, smoothing=0.0)
    second = dict(SPREAD, smoothing=0.1)
    a("spread", first)                                                        # a now holds this path's records in memory
    b = make(tmp_path, pan)
    rb = b("spread", second)                                                  # another writer adds a record to the same file
    ra = a("spread", second)                                                  # a's memory is stale: it must not append a duplicate
    assert ra == rb and a.stats["stored_by_another_writer"] == 1
    f = a._result_file("spread", model.ModelPath.of(SPREAD))
    lines = f.read_text().splitlines()
    assert len(lines) == 2 and len({json.loads(l)["key"] for l in lines}) == 2
    assert a("spread", second) == rb and a.stats["cache_hits"] == 1


def test_read_only_table_serves_hits_and_refuses_misses_without_writing(tmp_path, pan):
    w = make(tmp_path, pan)
    got = w("spread", dict(SPREAD))
    before = sorted((str(p), p.stat().st_size) for p in (tmp_path / "cache").rglob("*") if p.is_file())
    r = interface.BondEvaluator(tmp_path / "cache", panel=pan, calendar=CAL, read_only=True)
    assert r("spread", dict(SPREAD)) == got and r.version == w.version
    with pytest.raises(interface.FrozenTableMiss):
        r("spread", dict(SPREAD, smoothing=0.9))
    assert sorted((str(p), p.stat().st_size) for p in (tmp_path / "cache").rglob("*") if p.is_file()) == before
    empty = interface.BondEvaluator(tmp_path / "nothing", panel=pan, calendar=CAL, read_only=True)
    with pytest.raises(interface.FrozenTableMiss):
        empty("spread", dict(SPREAD))
    assert not (tmp_path / "nothing").exists()


def test_environment_is_part_of_the_cache_namespace(tmp_path, pan, monkeypatch):
    a = make(tmp_path, pan)
    monkeypatch.setattr(C, "environment", lambda: {"system": "Other", "machine": "m", "python": "3", "numpy": "9", "pandas": "9"})
    b = make(tmp_path, pan)
    assert a.fit_ns != b.fit_ns and a.result_ns != b.result_ns and a.fingerprints["environment"]["numpy"] == np.__version__


def test_public_interface_exposes_nothing_but_score_or_code(tmp_path, pan):
    ev = make(tmp_path, pan)
    out = ev("spread", dict(SPREAD))
    assert isinstance(out, tuple) and len(out) == 2 and out[1] is None and type(out[0]) is int
    public = [n for n in dir(ev) if not n.startswith("_")]
    assert set(public) >= {"evaluate", "version"}
    # no later-period entry point exists on the object, and the panel holds no row after the calendar's last month
    assert not any("later" in n for n in public) and ev.panel.T == CAL.n_months
    assert np.isnan(ev.panel.r_exc[ev.panel.rows(CAL.last_book)]).all()
    with pytest.raises(ValueError):
        interface.BondEvaluator(tmp_path / "x", panel=dataclasses.replace(pan, sealed_from=None), calendar=CAL)
