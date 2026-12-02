"""Random search and TPE adapters: encodings, streams, shared openings, slot accounting, resume (protocol pages 8, 9, 16)."""
import importlib.util
import json
import random
import sys
from collections import Counter

import pytest

from llm_pipeline.stage3_search.evaluator import catalogue, config as C, interface, search, synthetic

optuna = pytest.importorskip("optuna")


def _load(name):
    spec = importlib.util.spec_from_file_location(f"_v46_{name}", C.V46 / f"{name}.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


ES = _load("evaluator_synthetic")                       # the declared synthetic surface: no financial information


class Surface:
    version = ES.VERSION
    def __init__(self, fail=None, crash_at=None):
        self.calls, self.fail, self.crash_at = [], fail, crash_at
    def __call__(self, strategy, config):
        self.calls.append(json.dumps(config, sort_keys=True))
        if self.crash_at and len(self.calls) == self.crash_at:
            raise KeyboardInterrupt("simulated stop")
        if self.fail and self.fail(config, len(self.calls)):
            return None, "FIT_FAILED"
        return ES.evaluate(strategy, config)


def test_random_draws_are_uniform_and_skip_the_estimator_at_one_factor():
    rng = random.Random(1)
    draws = [search.random_proposal("tangency", rng) for _ in range(8000)]
    k = Counter(d["factors"] for d in draws)
    assert set(k) == set(range(1, 9)) and max(k.values()) / min(k.values()) < 1.25      # factor counts equiprobable
    assert all(("covariance_estimator" in d) == (d["factors"] != 1) for d in draws)
    assert Counter(d["smoothing"] for d in draws).keys() == {round(i / 10, 1) for i in range(10)}
    d = catalogue.domain()
    assert all(d.read_proposal("tangency", x)[1] is None for x in draws)
    s = [search.random_proposal("spread", random.Random(2)) for _ in range(3)]
    assert s[0] == s[1] == s[2] and "covariance_history" not in s[0] and set(s[0]) == set(d.settings_of("spread"))


def test_streams_are_independent_and_recorded():
    seeds = {(s, b, st): search.seed_of(46, s, b, st) for s in ("spread", "tangency") for b in ("b01", "b02")
             for st in ("random_opening", "random", "tpe_random_start", "tpe_llm_start", "random_llm_start")}
    assert len(set(seeds.values())) == len(seeds) and all(0 <= v < 2 ** 32 for v in seeds.values())
    assert search.seed_of(46, "spread", "b01", "random") == seeds[("spread", "b01", "random")]
    assert search.seed_of(47, "spread", "b01", "random") != seeds[("spread", "b01", "random")]


@pytest.mark.parametrize("strategy", ["spread", "tangency"])
def test_encoding_round_trip_and_ordered_integers(strategy):
    from optuna.distributions import CategoricalDistribution, IntDistribution
    rng = random.Random(3)
    d = catalogue.domain()
    for _ in range(300):
        cfg = d.read_proposal(strategy, search.random_proposal(strategy, rng))[0]
        params, dist = search.encode(strategy, cfg)
        trial = optuna.trial.FixedTrial(params)
        assert d.read_proposal(strategy, search.suggest(trial, strategy))[0] == cfg       # decode(encode(x)) == x
        assert ("covariance_estimator" in params) == (strategy == "tangency" and cfg["factors"] > 1)
        for name in ("factors", "smoothing", "factor_mean"):
            assert isinstance(dist[name], IntDistribution)
        assert (dist["factors"].low, dist["factors"].high) == (1, 8) and (dist["smoothing"].low, dist["smoothing"].high) == (0, 9)
        assert params["factor_mean"] == ["full", "half_blend", "recent_36"].index(cfg["factor_mean"])
        if strategy == "spread":
            assert (dist["retention_buffer"].low, dist["retention_buffer"].high, dist["retention_buffer"].step) == (0, 10, 5)
            assert params["entry_fraction"] == ["one_tenth", "one_fifth", "one_third"].index(cfg["entry_fraction"])
            assert isinstance(dist["leg_weights"], CategoricalDistribution)
        for name in ("return_scaling", "characteristics", "fit_history", "pricing_alpha"):
            assert isinstance(dist[name], CategoricalDistribution)


def test_first_of_tied_best_scores_keeps_the_incumbent():
    rows = [{"slot": i + 1, "score_millionths": v, "config": {"i": i}} for i, v in enumerate([5, None, 9, 9, 3, 9, 12, 12])]
    inc = search.incumbents(rows, checkpoints=(2, 4, 6, 8))
    assert inc[2]["slot"] == 1 and inc[4] == {"score_millionths": 9, "slot": 3, "config": {"i": 2}}
    assert inc[6]["slot"] == 3 and inc[8]["slot"] == 7 and search.incumbents(rows[1:2], checkpoints=(2,))[2] is None
    assert search.incumbents(rows[1:2], checkpoints=(8,))[8] == {"reached": False}      # a checkpoint that was never reached says so


def test_seeds_and_sampler_defaults_are_written_down(tmp_path):
    ev = Surface()
    search.run_block("spread", "b07", ev, 46, tmp_path, arms=["random", "tpe_random_start"], cap=12)
    d = tmp_path / "spread" / "b07"
    seeds = json.loads((d / "seeds.json").read_text())
    assert seeds["master_seed"] == "46" and seeds["streams"]["random_opening"] == search.seed_of(46, "spread", "b07", "random_opening")
    assert set(seeds["streams"]) == {"random_opening", *search.ARMS}
    head = json.loads((d / "tpe_random_start.jsonl").read_text().splitlines()[0])
    assert head["seed"] == seeds["streams"]["tpe_random_start"]
    for name in ("consider_prior", "prior_weight", "consider_magic_clip", "consider_endpoints", "constant_liar", "warn_independent_sampling"):
        assert name in head["tpe"]                                            # the remaining defaults, frozen in the header
    assert head["tpe"]["multivariate"] is True and head["tpe"]["n_startup_trials"] == 8 and head["tpe"]["constant_liar"] is False
    with pytest.raises(RuntimeError, match="master seed"):                    # the same block under another master seed stops
        search.run_block("spread", "b07", ev, 47, tmp_path, arms=["random"], cap=12)


def test_sampler_settings():
    s = search._sampler(5)
    assert s._multivariate is True and s._group is True and s._n_ei_candidates == 24 and s._n_startup_trials == 8
    assert optuna.__version__ == "4.9.0" and search.TPE_SETTINGS == {"multivariate": True, "group": True, "n_ei_candidates": 24, "n_startup_trials": 8}


@pytest.mark.parametrize("strategy", ["spread", "tangency"])
def test_block_ledgers_slots_and_checkpoints(tmp_path, strategy):
    ev = Surface()
    out = search.run_block(strategy, "b01", ev, 46, tmp_path, arms=["random", "tpe_random_start"])
    led = {a: [json.loads(l) for l in (tmp_path / strategy / "b01" / f"{a}.jsonl").read_text().splitlines()] for a in out}
    for a, lines in led.items():
        slots = [l for l in lines if l["type"] == "slot"]
        assert [s["slot"] for s in slots] == list(range(1, 65)) and lines[0]["type"] == "header" and lines[0]["cap"] == 64
        assert out[a]["slots"] == 64 and set(out[a]["incumbents"]) == {8, 16, 32, 64}
        best = [out[a]["incumbents"][c]["score_millionths"] for c in (8, 16, 32, 64)]
        assert best == sorted(best)                                              # an incumbent never falls
        fin = [s for s in slots if s["score_millionths"] is not None]
        top = max(s["score_millionths"] for s in fin)
        assert out[a]["incumbents"][64]["slot"] == min(s["slot"] for s in fin if s["score_millionths"] == top)   # first tied best wins
        assert out[a]["finite"] + out[a]["errors"] == 64
    op_r = [s for s in led["random"] if s.get("phase") == "opening"]
    op_t = [s for s in led["tpe_random_start"] if s.get("phase") == "opening"]
    assert [(s["slot"], s["proposal"], s["score_millionths"], s["error"]) for s in op_r] == \
           [(s["slot"], s["proposal"], s["score_millionths"], s["error"]) for s in op_t]    # the same ordered batch and responses
    assert led["random"][0]["opening_sha256"] == led["tpe_random_start"][0]["opening_sha256"]
    assert led["random"][0]["seed"] != led["tpe_random_start"][0]["seed"]
    cont_t = [s for s in led["tpe_random_start"] if s.get("phase") == "continuation"]
    assert all(s["trial_state"] in ("COMPLETE", "FAIL") for s in cont_t) and led["tpe_random_start"][0]["tpe"]["optuna"] == "4.9.0"
    assert [s["proposal"] for s in cont_t] != [s["proposal"] for s in led["random"] if s.get("phase") == "continuation"]


def test_opening_requests_exactly_the_shortfall_and_forks_at_the_eighth_finite_score():
    ev = Surface(fail=lambda cfg, n: n in (3, 6, 9))                          # slots 3 and 6 fail, then one replacement fails
    rows = search.random_opening("spread", ev, 7)
    assert [r["error"] for r in rows[:8]].count("FIT_FAILED") == 2            # six of the first eight are finite
    assert len(rows) == 11 and search.finite(rows) == 8 and rows[-1]["score_millionths"] is not None
    assert [r["slot"] for r in rows] == list(range(1, 12))                    # 8, then the shortfall 2 (one fails), then 1
    rng = random.Random(7)                                                    # one stream: later draws continue it
    assert [r["proposal"] for r in rows] == [search.random_proposal("spread", rng) for _ in range(11)]


def test_tpe_counts_only_finite_scores_as_startup_and_charges_every_slot(tmp_path):
    ev = Surface(fail=lambda cfg, n: n in (3, 6, 9))
    opening = search.random_opening("spread", ev, 7)
    opening[0] = dict(opening[0])
    rows = search.run_arm("tpe_random_start", "spread", "b", opening, ev, 11, tmp_path / "t.jsonl")
    assert len(rows) == 64 and rows[10]["phase"] == "opening" and rows[11]["phase"] == "continuation" and rows[11]["slot"] == 12
    assert rows[11]["trial"] == 11                                            # 8 COMPLETE + 3 FAIL opening trials precede it


def test_malformed_opening_entries_spend_slots_and_have_no_trial(tmp_path):
    ev = Surface()
    rng = random.Random(9)
    d = catalogue.domain()
    opening = []
    raw = [search.random_proposal("tangency", rng) for _ in range(10)]
    raw[1] = {"factors": "many"}; raw[4] = None                               # two malformed positions
    for i, p in enumerate(raw):
        cfg, score, err = search.grade("tangency", p, ev)
        opening.append({"slot": i + 1, "proposal": p, "config": cfg, "score_millionths": score, "error": err})
    opening = opening[: next(i for i in range(len(opening)) if search.finite(opening[: i + 1]) == 8) + 1]
    assert [r["error"] for r in opening].count("INVALID_CONFIGURATION") == 2 and search.finite(opening) == 8
    for arm in ("tpe_llm_start", "random_llm_start"):
        rows = search.run_arm(arm, "tangency", "b", opening, ev, 3, tmp_path / f"{arm}.jsonl")
        assert len(rows) == 64 and [r["slot"] for r in rows] == list(range(1, 65))
        assert [r["proposal"] for r in rows[: len(opening)]] == [r["proposal"] for r in opening]
        if arm.startswith("tpe"):
            assert rows[len(opening)]["trial"] == len(opening) - 2            # the malformed entries created no Optuna trial


def test_opening_that_reaches_slot_64_is_kept_flagged_and_stops(tmp_path):
    ev = Surface(fail=lambda cfg, n: True)
    out = search.run_block("spread", "b", ev, 1, tmp_path, arms=["random", "tpe_random_start"])
    for arm in out:
        assert out[arm]["slots"] == 64 and out[arm]["finite"] == 0 and out[arm]["incumbents"][64] is None
        lines = [json.loads(l) for l in (tmp_path / "spread" / "b" / f"{arm}.jsonl").read_text().splitlines()]
        assert lines[-1]["type"] == "flag" and all(l["phase"] == "opening" for l in lines if l["type"] == "slot")
    ev2 = Surface(fail=lambda cfg, n: n > 5)                                  # five finite, then failures to the cap
    rows = search.random_opening("spread", ev2, 1, cap=20)
    assert len(rows) == 20 and search.finite(rows) == 5


def test_repeats_and_aliases_spend_slots_and_return_the_same_result(tmp_path):
    ev = Surface()
    opening = search.random_opening("tangency", ev, 5)
    k1 = dict(opening[0]["config"], factors=1, covariance_estimator="sample")
    extra = []
    for j, est in enumerate(("ledoit_wolf", None, "sample")):                  # three spellings of one setting
        p = dict(k1, covariance_estimator=est)
        cfg, score, err = search.grade("tangency", p, ev)
        extra.append({"slot": 0, "proposal": p, "config": cfg, "score_millionths": score, "error": err})
    assert len({json.dumps(e["config"], sort_keys=True) for e in extra}) == 1 and len({e["score_millionths"] for e in extra}) == 1
    rows = search.run_arm("random_llm_start", "tangency", "b", opening, ev, 5, tmp_path / "r.jsonl")
    rows2 = search.run_arm("random_llm_start", "tangency", "b2", opening + [], ev, 5, tmp_path / "r2.jsonl")
    assert [r["score_millionths"] for r in rows] == [r["score_millionths"] for r in rows2]      # identical settings, identical results
    s = search.summary(rows)
    assert s["slots"] == 64 and s["distinct_valid_settings"] + s["repeats"] == 64 - s["invalid"]


@pytest.mark.parametrize("arm", ["tpe_random_start", "random"])
def test_resume_rechecks_the_stored_ledger_without_spending_extra_slots(tmp_path, arm):
    full_ev = Surface()
    opening = search.random_opening("spread", full_ev, 21)
    full = search.run_arm(arm, "spread", "b", opening, full_ev, 22, tmp_path / "full.jsonl")
    ev = Surface(crash_at=25)
    with pytest.raises(KeyboardInterrupt):
        search.run_arm(arm, "spread", "b", opening, ev, 22, tmp_path / "part.jsonl")
    stored = [json.loads(l) for l in (tmp_path / "part.jsonl").read_text().splitlines()]
    n_stored = sum(l["type"] == "slot" for l in stored)
    assert len(opening) < n_stored < 64                                       # a partial history
    ev2 = Surface()
    resumed = search.run_arm(arm, "spread", "b", opening, ev2, 22, tmp_path / "part.jsonl")
    strip = lambda rows: [(r["slot"], r["proposal"], r["score_millionths"], r["error"]) for r in rows]
    assert strip(resumed) == strip(full) and len(resumed) == 64
    assert len(ev2.calls) == 64 - len(opening)                                # continuation scores are verified without additional slots
    final = [json.loads(l) for l in (tmp_path / "part.jsonl").read_text().splitlines()]
    assert [l["slot"] for l in final if l["type"] == "slot"] == list(range(1, 65))
    with pytest.raises(RuntimeError, match="other settings"):                 # a search record is resumed only under the same settings
        search.run_arm(arm, "spread", "b", opening, ev2, 23, tmp_path / "part.jsonl")
    tampered = [dict(o) for o in opening]; tampered[2] = dict(tampered[2], proposal=dict(tampered[2]["proposal"], factors=1 + tampered[2]["proposal"]["factors"] % 8))
    with pytest.raises(RuntimeError):
        search.run_arm(arm, "spread", "b", tampered, ev2, 22, tmp_path / "part.jsonl")


def test_cold_and_warm_evaluator_caches_give_the_same_ledgers(tmp_path):
    cal = synthetic.SMALL
    pan = synthetic.panel(cal, alpha_scale=0.05)
    cold = interface.BondEvaluator(tmp_path / "cache", panel=pan, calendar=cal)
    a = search.run_block("tangency", "b01", cold, 5, tmp_path / "run_a", arms=["random", "tpe_random_start"], cap=14)
    warm = interface.BondEvaluator(tmp_path / "cache", panel=pan, calendar=cal)
    b = search.run_block("tangency", "b01", warm, 5, tmp_path / "run_b", arms=["random", "tpe_random_start"], cap=14)
    assert a == b and warm.stats["fresh"] == 0 and warm.stats["cache_hits"] > 0 and cold.stats["fresh"] > 0
    for arm in a:
        la = (tmp_path / "run_a" / "tangency" / "b01" / f"{arm}.jsonl").read_text()
        lb = (tmp_path / "run_b" / "tangency" / "b01" / f"{arm}.jsonl").read_text()
        assert la == lb
    assert a["random"]["slots"] == 14 and a["tpe_random_start"]["slots"] == 14


def test_end_to_end_with_the_v46_runner_offline(tmp_path):
    """One block through the v46 runner with scripted replies (no network) and the bond evaluator on a synthetic panel; the
    classical arms then start from the runner's recorded opening."""
    sys.path.insert(0, str(C.V46))
    try:
        import runner as R                                                    # read-only use of the existing component
    finally:
        pass
    cal = synthetic.SMALL
    pan = synthetic.panel(cal, alpha_scale=0.05)
    ev = interface.BondEvaluator(tmp_path / "cache", panel=pan, calendar=cal)
    strategy = "spread"

    class Scripted:
        def __init__(self): self.bodies = []
        def send(self, body):
            self.bodies.append(body)
            d = json.loads(body); req = d["request"]
            rng = random.Random(f"{strategy}:{d['slots_used']}")
            if req.startswith("Submit exactly"):
                n = int(req.split()[2])
                items = [search.random_proposal(strategy, rng) for _ in range(n)]
                if d["slots_used"] == 0:
                    items[2] = {"factors": 99}                                # one invalid position in the first batch
                text = json.dumps(items)
            else:
                text = json.dumps(search.random_proposal(strategy, rng))
            usage = {"input_tokens": len(body) // 4, "output_tokens": 50}
            return text, {"content": [{"type": "text", "text": text}], "stop_reason": "end_turn", "usage": usage}, usage

    b = R.Block(tmp_path / "llm", strategy, "dev1", 11, ev, Scripted(), R.Spend(tmp_path / "spend.json", 100.0), sleep=lambda s: None)
    opening_obs = b.opening()
    meta = json.loads((tmp_path / "llm" / strategy / "dev1" / "meta.json").read_text())
    assert meta["evaluator"] == ev.version                                    # the runner records the evaluator's explicit version
    assert sum(o.score_millionths is not None for o in opening_obs) == 8 and len(opening_obs) == 9
    assert opening_obs[2].error == "INVALID_CONFIGURATION" and all(type(o.score_millionths) is int for o in opening_obs if o.error is None)
    opening = search.llm_opening(tmp_path / "llm" / strategy / "dev1", strategy)
    assert [(r["slot"], r["score_millionths"], r["error"]) for r in opening] == [(o.slot, o.score_millionths, o.error) for o in opening_obs]
    out = search.run_block(strategy, "dev1", ev, 46, tmp_path / "classical", llm_block_dir=tmp_path / "llm" / strategy / "dev1", cap=16)
    assert set(search.ARMS) <= set(out) and all(out[a]["slots"] == 16 for a in search.ARMS)
    assert out["llm_shown"]["slots"] == 9 and out["llm_shown"]["checkpoints"][16] == {"reached": False}      # only the opening exists so far
    for arm in ("tpe_llm_start", "random_llm_start"):
        rows = [json.loads(l) for l in (tmp_path / "classical" / strategy / "dev1" / f"{arm}.jsonl").read_text().splitlines()][1:]
        assert [(r["slot"], r["proposal"], r["score_millionths"], r["error"]) for r in rows[:9]] == \
               [(r["slot"], r["proposal"], r["score_millionths"], r["error"]) for r in opening]
        assert rows[9]["slot"] == 10 and rows[9]["phase"] == "continuation"
    assert out["tpe_llm_start"]["invalid"] == 1 and out["random"]["invalid"] == 0
    # the runner's two continuations to slot 64, scored by the bond evaluator (synthetic data)
    b.continue_arms()
    s = b.summary()
    for arm in ("shown", "withheld"):
        obs = opening_obs + b.obs(arm)
        assert len(obs) == 64 and [o.slot for o in obs] == list(range(1, 65))
        assert all((o.score_millionths is None) != (o.error is None) for o in obs)
        assert all(type(o.score_millionths) is int for o in obs if o.error is None)
        assert all(o.error in ("FIT_FAILED", "PORTFOLIO_FAILED", "UNDEFINED_SCORE", "INVALID_CONFIGURATION") for o in obs if o.error)
        assert s[arm]["slots"] == 55 and s[arm]["best_by_slot64_millionths"] is not None


# ============================================================================ assignment of 26 November, items 1 and 3
import re


def _runner():
    if str(C.V46) not in sys.path:
        sys.path.insert(0, str(C.V46))
    import runner as R
    return R


class Scripted:
    """Stands in for the language model at the send boundary: scripted replies, every outgoing body kept."""
    def __init__(self, strategy, first_batch=None, repeat_at=None, second_batch=None):
        self.strategy, self.first_batch, self.repeat_at, self.bodies, self.second_batch = strategy, first_batch, repeat_at, [], second_batch
    def send(self, body):
        self.bodies.append(body)
        d = json.loads(body); req = d["request"]
        rng = random.Random(f"{self.strategy}:{d['slots_used']}")
        if req.startswith("Submit exactly"):
            n = int(req.split()[2])
            items = [search.random_proposal(self.strategy, rng) for _ in range(n)]
            if d["slots_used"] == 0 and self.first_batch is not None:
                items = self.first_batch
            elif d["slots_used"] == 8 and self.second_batch is not None:
                items = self.second_batch[:n]
            text = json.dumps(items)
        elif self.repeat_at and d["slots_used"] == self.repeat_at:
            text = json.dumps(d["history"][0]["proposal"])                  # proposes the setting of slot 1 again
        else:
            text = json.dumps(search.random_proposal(self.strategy, rng))
        usage = {"input_tokens": len(body) // 4, "output_tokens": 50}
        return text, {"content": [{"type": "text", "text": text}], "stop_reason": "end_turn", "usage": usage}, usage


def _block(tmp, strategy, ev, name="rep01", adapter=None):
    R = _runner()
    adapter = adapter or Scripted(strategy)
    return R.Block(tmp, strategy, name, 11, ev, adapter, R.Spend(tmp / "spend.json", 100.0), sleep=lambda s: None), adapter


def _no_ledger(d):
    return not d.exists() or not any(d.rglob("*"))                        # nothing at all: no search record, no opening file, no seeds


def test_opening_from_the_wrong_portfolio_repetition_or_evaluator_is_refused_before_anything_is_written(tmp_path):
    surf = Surface()
    b, _ = _block(tmp_path / "llm", "spread", surf); b.opening()
    src = tmp_path / "llm" / "spread" / "rep01"
    ok = search.llm_opening(src, "spread", block="rep01", evaluate=surf, order_seed=11)
    assert search.opening_state(ok) == "complete"
    cases = {"other portfolio": dict(strategy="tangency", block="rep01", evaluate=surf),
             "other repetition": dict(strategy="spread", block="rep02", evaluate=surf),
             "other order seed": dict(strategy="spread", block="rep01", evaluate=surf, order_seed=12)}
    for name, kw in cases.items():
        with pytest.raises(search.OpeningError, match="another run"):
            search.llm_opening(src, kw.pop("strategy"), **kw)
    # a synthetic-surface opening offered to a financial run
    pan = synthetic.panel(synthetic.SMALL, alpha_scale=0.05)
    bond = interface.BondEvaluator(tmp_path / "cache", panel=pan, calendar=synthetic.SMALL)
    with pytest.raises(search.OpeningError, match="evaluator"):
        search.llm_opening(src, "spread", block="rep01", evaluate=bond)
    for strategy, block, ev in (("tangency", "rep01", surf), ("spread", "rep02", surf), ("spread", "rep01", bond)):
        dest = tmp_path / f"dest_{strategy}_{block}_{ev is bond}"
        with pytest.raises(search.OpeningError):
            search.run_block(strategy, block, ev, 46, dest, llm_block_dir=src, arms=["tpe_llm_start", "random_llm_start"])
        assert _no_ledger(dest)                                               # no destination history was written
    # the same version string but other scores (a copied or edited file) is caught by re-evaluation
    ev2 = Surface(); ev2.version = surf.version
    tampered = tmp_path / "tampered"; tampered.mkdir()
    (tampered / "meta.json").write_text((src / "meta.json").read_text())
    lines = [json.loads(l) for l in (src / "events.jsonl").read_text().splitlines()]
    k = next(i for i, e in enumerate(lines) if e["type"] == "observation" and e.get("score_millionths") is not None)
    lines[k]["score_millionths"] += 1
    (tampered / "events.jsonl").write_text("\n".join(json.dumps(l) for l in lines) + "\n")
    with pytest.raises(search.OpeningError, match="differs from this evaluator"):
        search.llm_opening(tampered, "spread", block="rep01", evaluate=ev2)
    (tampered / "meta.json").unlink() if False else None
    with pytest.raises(search.OpeningError, match="no meta.json"):
        (tmp_path / "bare").mkdir(); (tmp_path / "bare" / "events.jsonl").write_text((src / "events.jsonl").read_text())
        search.llm_opening(tmp_path / "bare", "spread", block="rep01", evaluate=surf)


def test_random_opening_resume_checks_its_owner(tmp_path):
    surf = Surface()
    f = tmp_path / "random_opening.jsonl"
    rows = search.random_opening("spread", surf, 5, path=f, block="rep01")
    head = json.loads(f.read_text().splitlines()[0])
    assert head["strategy"] == "spread" and head["block"] == "rep01" and head["seed"] == 5 and head["evaluator"] == surf.version
    assert head["opening_id"] == search.opening_identity("random", "spread", "rep01", 5, surf.version)
    other = Surface(); other.version = "another-evaluator"
    for kw in (dict(strategy="tangency", seed=5, block="rep01", ev=surf), dict(strategy="spread", seed=5, block="rep02", ev=surf),
               dict(strategy="spread", seed=6, block="rep01", ev=surf), dict(strategy="spread", seed=5, block="rep01", ev=other)):
        with pytest.raises(search.OpeningError, match="another run"):
            search.random_opening(kw["strategy"], kw["ev"], kw["seed"], path=f, block=kw["block"])
    n = len(surf.calls)
    again = search.random_opening("spread", surf, 5, path=f, block="rep01")       # the rightful owner: replayed and verified
    assert again == rows and len(surf.calls) == n + sum(r["config"] is not None for r in rows)     # lookups to verify, no new slot
    lines = f.read_text().splitlines()
    k = next(i for i, l in enumerate(lines) if i and json.loads(l)["score_millionths"] is not None)
    row = json.loads(lines[k]); row["score_millionths"] += 1                       # a saved score edited afterwards
    g = tmp_path / "edited.jsonl"; g.write_text("\n".join(lines[:k] + [json.dumps(row)] + lines[k + 1:]) + "\n")
    with pytest.raises(search.OpeningError, match="no longer matches"):
        search.random_opening("spread", surf, 5, path=g, block="rep01")


def test_three_saved_slots_complete_opening_and_exhaustion_are_told_apart(tmp_path):
    # (a) three saved slots under a ten-slot cap: unfinished. A random opening resumes; an imported one signals its producer.
    full = search.random_opening("spread", Surface(), 9, cap=10, path=tmp_path / "full.jsonl", block="r")
    crash = Surface(crash_at=4)
    with pytest.raises(KeyboardInterrupt):
        search.random_opening("spread", crash, 9, cap=10, path=tmp_path / "part.jsonl", block="r")
    saved = [json.loads(l) for l in (tmp_path / "part.jsonl").read_text().splitlines()][1:]
    assert len(saved) == 3 and search.opening_state(saved, cap=10) == "unfinished"
    with pytest.raises(search.OpeningUnfinished, match="has not finished"):
        search.run_arm("tpe_llm_start", "spread", "r", saved, Surface(), 1, tmp_path / "dest.jsonl", cap=10)
    assert not (tmp_path / "dest.jsonl").exists()                             # nothing written for an unfinished opening
    ev = Surface()
    resumed = search.random_opening("spread", ev, 9, cap=10, path=tmp_path / "part.jsonl", block="r")
    assert resumed == full and len(ev.calls) == len(full)                     # identical history: 3 verifying lookups + the new slots
    extra = dict(full[-1], slot=len(full) + 1)
    with pytest.raises(search.OpeningError, match="must end exactly there"):  # an opening may not run on after its eighth finite score
        search.opening_state(full + [extra], cap=20)
    # (b) a completed opening: eight finite scores
    assert search.opening_state(full, cap=10) == "complete" and search.finite(full) == 8
    rows = search.run_arm("random", "spread", "r", full, Surface(), 2, tmp_path / "ok.jsonl", cap=10)
    assert len(rows) == 10 and search.summary(rows)["opening"]["end_slot"] == len(full)
    # (c) exhaustion at the actual cap: ten slots spent, fewer than eight finite
    failing = Surface(fail=lambda cfg, n: n % 2 == 0)
    ex = search.random_opening("spread", failing, 9, cap=10)
    assert len(ex) == 10 and search.finite(ex) == 5 and search.opening_state(ex, cap=10) == "exhausted"
    rows = search.run_arm("tpe_random_start", "spread", "r", ex, Surface(), 3, tmp_path / "ex.jsonl", cap=10)
    last = json.loads((tmp_path / "ex.jsonl").read_text().splitlines()[-1])
    assert len(rows) == 10 and last["type"] == "flag" and "exhausted at the cap of 10" in last["what"]
    assert search.opening_state(ex, cap=64) == "unfinished"                   # the same ten slots under the real cap are not exhausted
    with pytest.raises(search.OpeningError):
        search.opening_state(ex + ex, cap=10)


def test_interrupted_and_uninterrupted_blocks_agree_on_histories_charges_and_incumbents(tmp_path):
    one = search.run_block("tangency", "rep03", Surface(), 46, tmp_path / "one", arms=["random", "tpe_random_start"])
    for crash_at in (5, 30, 90):                                              # in the opening, in the first and in the second search
        try:
            search.run_block("tangency", "rep03", Surface(crash_at=crash_at), 46, tmp_path / "two", arms=["random", "tpe_random_start"])
        except KeyboardInterrupt:
            pass
    two = search.run_block("tangency", "rep03", Surface(), 46, tmp_path / "two", arms=["random", "tpe_random_start"])
    assert one == two
    strip = lambda p: [(r["slot"], r["proposal"], r["score_millionths"], r["error"]) for r in map(json.loads, p.read_text().splitlines()) if r.get("type") != "header" and "slot" in r]
    for name in ("random_opening", "random", "tpe_random_start"):
        assert strip(tmp_path / "one" / "tangency" / "rep03" / f"{name}.jsonl") == strip(tmp_path / "two" / "tangency" / "rep03" / f"{name}.jsonl")


def test_summary_counts_at_checkpoints_and_opening_facts():
    rows = [{"slot": i + 1, "phase": "opening" if i < 9 else "continuation", "config": None if i == 3 else {"k": i % 20},
             "proposal": {}, "score_millionths": None if i in (3, 5) else (-50 + i if i < 9 else 10 * i),
             "error": "INVALID_CONFIGURATION" if i == 3 else ("FIT_FAILED" if i == 5 else None)} for i in range(64)]
    s = search.summary(rows)
    assert s["opening"] == {"slots": 9, "finite": 7, "errors": 2, "invalid": 1, "distinct_valid_settings": 8, "repeats": 0, "end_slot": 9,
                            "best_millionths": -42, "gain_after_opening_millionths": 630 + 42}
    assert s["opening"]["best_millionths"] < 0 and s["checkpoints"][8]["finite"] == 6      # negative finite scores count as successes
    assert s["checkpoints"][16]["slots"] == 16 and s["checkpoints"][32]["distinct_valid_settings"] == 20 and s["checkpoints"][32]["repeats"] == 11
    assert s["checkpoints"][64]["incumbent_millionths"] == 630 and s["checkpoints"][8]["incumbent_millionths"] == -43


@pytest.mark.parametrize("strategy", ["spread", "tangency"])
def test_six_routes_to_slot_64_with_the_26_november_opening_rule(tmp_path, strategy):
    """Random opening -> random, TPE. Language-model opening -> scored, score-withheld, TPE, random. Synthetic data, scripted
    replies, the bond evaluator. Slot 4 fails and slot 9 completes the opening."""
    cal = synthetic.SMALL
    pan = synthetic.panel(cal, n_chars=6, alpha_scale=0.05)                   # 7 instruments: 7 or 8 factors are fixed failures
    ev = interface.BondEvaluator(tmp_path / "cache", panel=pan, calendar=cal)
    rng = random.Random(3)
    first = []
    while len(first) < 9:
        p = search.random_proposal(strategy, rng)
        if p["factors"] <= 4 and p not in first:
            first.append(p)
    first, second = first[:8], first[8:]                                      # the ninth valid proposal is the replacement
    first[3] = dict(first[3], factors=8, **({"covariance_estimator": "sample"} if strategy == "tangency" else {}))   # slot 4: FIT_FAILED
    if strategy == "tangency":
        first[0] = {k: v for k, v in dict(first[0], factors=1).items() if k != "covariance_estimator"}              # one-factor alias, estimator omitted
    b, ad = _block(tmp_path / "llm", strategy, ev, adapter=Scripted(strategy, first_batch=first, repeat_at=20, second_batch=second))
    op = b.opening()
    assert op[3].error == "FIT_FAILED" and op[3].score_millionths is None and len(op) == 9 and op[8].score_millionths is not None
    assert len(ad.bodies) == 2
    rep = json.loads(ad.bodies[1])                                            # the replacement request: slot 4 and all scores hidden
    assert rep["request"].startswith("Submit exactly 1 ") and [h["slot"] for h in rep["history"]] == [1, 2, 3, 5, 6, 7, 8]
    assert all(h == {"slot": h["slot"], "proposal": h["proposal"], "status": "EVALUATED"} for h in rep["history"])
    assert "FIT_FAILED" not in json.dumps(rep["history"]) and not re.search(r"-?\d+\.\d{6}", json.dumps(rep["history"]))
    n_before = len(ad.bodies)
    b.continue_arms()
    firsts = {}
    for body in ad.bodies[n_before:]:
        d = json.loads(body)
        if d["slots_used"] == len(op) and "one JSON object" in d["request"]:
            firsts["shown" if any("score" in h for h in d["history"]) else "withheld"] = d
    assert set(firsts) == {"shown", "withheld"}
    canon4 = catalogue.domain().read_proposal(strategy, first[3])[0]
    for mode, d in firsts.items():                                            # both first continuation requests show slot 4 and its code
        h4 = d["history"][3]
        assert h4 == {"slot": 4, "proposal": canon4, "error": "FIT_FAILED"} and len(d["history"]) == len(op)
        fin = [h for h in d["history"] if "error" not in h]
        assert len(fin) == 8
        if mode == "shown":                                                   # eight six-decimal scores
            want = {o.slot: o.score_millionths for o in op if o.error is None}
            assert all(re.fullmatch(r"-?\d+\.\d{6}", h["score"]) and round(float(h["score"]) * 1e6) == want[h["slot"]] for h in fin)
        else:                                                                 # EVALUATED for those eight slots, and no score anywhere
            assert all(h["status"] == "EVALUATED" and "score" not in h for h in fin) and not re.search(r"\"-?\d+\.\d{6}\"", json.dumps(d["history"]))
    llm = {arm: op + b.obs(arm) for arm in ("shown", "withheld")}
    for arm, obs in llm.items():
        assert [o.slot for o in obs] == list(range(1, 65)) and all((o.score_millionths is None) != (o.error is None) for o in obs)
    rep_slot = next(o for o in llm["shown"] if o.slot == 21)                  # the scripted repeat of slot 1: charged, same result
    assert (rep_slot.score_millionths, rep_slot.error) == (op[0].score_millionths, op[0].error)
    out = search.run_block(strategy, "rep01", ev, 46, tmp_path / "classical", llm_block_dir=tmp_path / "llm" / strategy / "rep01", llm_order_seed=11)
    six = {"random", "tpe_random_start", "tpe_llm_start", "random_llm_start", "llm_shown", "llm_withheld"}
    assert set(out) == six
    shape = lambda s: (sorted(s), sorted(s["opening"]), {cp: sorted(v) for cp, v in s["checkpoints"].items()})
    assert len({json.dumps(shape(out[r]), sort_keys=True) for r in six}) == 1          # one output contract for all six routes
    for r in ("llm_shown", "llm_withheld"):
        assert out[r]["slots"] == 64 and out[r]["opening"]["end_slot"] == 9 and out[r]["checkpoints"][64]["reached"]
        assert out[r]["checkpoints"][64]["repeats"] >= (1 if r == "llm_shown" else 0) and out[r]["opening"]["gain_after_opening_millionths"] >= 0
    part = search.summary(search.llm_rows(tmp_path / "llm" / strategy / "rep01", strategy, "shown")[:8])    # a partial eight-slot run
    assert part["checkpoints"][8]["reached"] and all(part["checkpoints"][cp] == {"reached": False} and part["incumbents"][cp] == {"reached": False} for cp in (16, 32, 64))
    d = tmp_path / "classical" / strategy / "rep01"
    assert set(json.loads((d / "summary.json").read_text())) == six
    for arm in search.ARMS:
        s = out[arm]
        rows = [r for r in map(json.loads, (d / f"{arm}.jsonl").read_text().splitlines()) if r["type"] == "slot"]
        assert len(rows) == 64 and s["slots"] == 64 and set(s["checkpoints"]) == {8, 16, 32, 64}
        assert s["checkpoints"][64]["distinct_valid_settings"] + s["checkpoints"][64]["repeats"] + s["checkpoints"][64]["invalid"] == 64
        assert s["opening"]["finite"] == 8 and s["opening"]["end_slot"] >= 8 and s["opening"]["gain_after_opening_millionths"] >= 0
        if arm.endswith("llm_start"):                                         # the exact recorded opening: slots, failures, scores
            assert [(r["slot"], r["proposal"], r["score_millionths"], r["error"]) for r in rows[: len(op)]] == \
                   [(o.slot, o.proposal, o.score_millionths, o.error) for o in op]
            assert rows[3]["error"] == "FIT_FAILED" and s["opening"]["end_slot"] == len(op)
        if arm.startswith("tpe"):                                             # TPE imported the actual finite configuration/score pairs
            head = json.loads((d / f"{arm}.jsonl").read_text().splitlines()[0])
            assert head["opening_id"].startswith(("llm|", "random|")) and rows[s["opening"]["end_slot"]]["trial"] == sum(r["config"] is not None for r in rows[: s["opening"]["end_slot"]])
    assert json.loads((d / "tpe_llm_start.jsonl").read_text().splitlines()[0])["opening_id"] != json.loads((d / "tpe_random_start.jsonl").read_text().splitlines()[0])["opening_id"]
    assert any(r["error"] == "FIT_FAILED" for arm in search.ARMS for r in map(json.loads, (d / f"{arm}.jsonl").read_text().splitlines()) if r["type"] == "slot")


def test_a_destination_block_is_bound_to_one_opening_per_source(tmp_path):
    """Two genuine openings with the same portfolio, repetition, order seed and evaluator version but other contents: the
    second is refused for every later search method of the block, and a fingerprint pinned by the caller is enforced."""
    surf = Surface()
    first = [search.random_proposal("spread", random.Random(100 + i)) for i in range(8)]
    b1, _ = _block(tmp_path / "A", "spread", surf, adapter=Scripted("spread", first_batch=first)); b1.opening()
    b2, _ = _block(tmp_path / "B", "spread", surf); b2.opening()
    src_a, src_b = tmp_path / "A" / "spread" / "rep01", tmp_path / "B" / "spread" / "rep01"
    op_a, op_b = search.llm_opening(src_a, "spread", block="rep01", evaluate=surf), search.llm_opening(src_b, "spread", block="rep01", evaluate=surf)
    assert search.opening_digest(op_a) != search.opening_digest(op_b)
    assert json.loads((src_a / "meta.json").read_text()) == json.loads((src_b / "meta.json").read_text())      # indistinguishable by metadata
    dest = tmp_path / "dest"
    with pytest.raises(search.OpeningError, match="pinned"):                  # a pin from elsewhere is checked first; nothing is written
        search.run_block("spread", "rep01", surf, 46, dest, llm_block_dir=src_b, arms=["tpe_llm_start"], expected_llm_opening_sha256=search.opening_digest(op_a))
    assert _no_ledger(dest)
    one = search.run_block("spread", "rep01", surf, 46, dest, llm_block_dir=src_a, arms=["tpe_llm_start"], cap=12,
                           expected_llm_opening_sha256=search.opening_digest(op_a))
    d = dest / "spread" / "rep01"
    before = sorted(p.name for p in d.iterdir())
    with pytest.raises(search.OpeningError, match="already bound"):           # another search method of the block, another opening
        search.run_block("spread", "rep01", surf, 46, dest, llm_block_dir=src_b, arms=["random_llm_start"], cap=12)
    assert sorted(p.name for p in d.iterdir()) == before and not (d / "random_llm_start.jsonl").exists()
    two = search.run_block("spread", "rep01", surf, 46, dest, llm_block_dir=src_a, arms=["random_llm_start"], cap=12)
    heads = [json.loads((d / f"{a}.jsonl").read_text().splitlines()[0]) for a in ("tpe_llm_start", "random_llm_start")]
    assert heads[0]["opening_sha256"] == heads[1]["opening_sha256"] == search.opening_digest(op_a) == json.loads((d / "openings.json").read_text())["llm"]["sha256"]
    kept = json.loads((d / "summary.json").read_text())                       # the earlier summary is still there
    assert {"tpe_llm_start", "random_llm_start"} <= set(kept) and kept["tpe_llm_start"]["slots"] == one["tpe_llm_start"]["slots"] == 12
    assert two["random_llm_start"]["slots"] == 12


@pytest.mark.parametrize("arm,field,value", [
    ("random", "opening_score", 1_000_000),
    ("random", "score_millionths", 1_000_000),
    ("random", "config", None),
    ("tpe_random_start", "error", "FIT_FAILED"),
    ("tpe_random_start", "trial_state", "FAIL"),
    ("random", "phase", "opening"),
])
def test_resume_compares_saved_trial_to_source_or_evaluator(tmp_path, arm, field, value):
    surface = Surface()
    opening = search.random_opening("spread", surface, 13)
    path = tmp_path / "arm.jsonl"
    rows = search.run_arm(arm, "spread", "rep2", opening, surface, 72, path, cap=14)
    records = [json.loads(line) for line in path.read_text().splitlines()]
    index = 1 if field == "opening_score" else len(opening) + 1
    key = "score_millionths" if field == "opening_score" else field
    assert records[index][key] != value and len(rows) == 14
    records[index][key] = value
    altered = "".join(json.dumps(record) + "\n" for record in records)
    path.write_text(altered)
    with pytest.raises(RuntimeError, match="differs from the stored ledger"):
        search.run_arm(arm, "spread", "rep2", opening, surface, 72, path, cap=14)
    assert path.read_text() == altered


def test_random_only_summary_import_is_pinned_and_rejects_stale_history(tmp_path):
    strategy = "spread"
    surface = Surface()
    runner, _ = _block(tmp_path / "primary", strategy, surface)
    runner.opening()
    source = tmp_path / "primary" / strategy / "rep01"
    early_events = (source / "events.jsonl").read_bytes()
    runner.continue_arms()
    dest = tmp_path / "out"
    kwargs = dict(strategy=strategy, block="rep01", evaluate=surface, master_seed=7,
                  out_dir=dest, llm_block_dir=source, arms=["random"], llm_order_seed=11)
    digest = search.opening_digest(search.llm_opening(source, strategy))
    with pytest.raises(search.OpeningError, match="pinned"):
        search.run_block(**kwargs, expected_llm_opening_sha256="another")
    assert _no_ledger(dest)
    first = search.run_block(**kwargs, expected_llm_opening_sha256=digest)
    sf = dest / strategy / "rep01" / "summary.json"
    expected = sf.read_bytes()
    assert first["llm_shown"]["slots"] == first["llm_withheld"]["slots"] == 64
    (source / "events.jsonl").write_bytes(early_events)
    with pytest.raises(search.OpeningError, match="stale summary"):
        search.run_block(**kwargs, expected_llm_opening_sha256=digest)
    assert sf.read_bytes() == expected
    rng = random.Random(91)
    other, _ = _block(tmp_path / "other", strategy, surface, adapter=Scripted(
        strategy, first_batch=[search.random_proposal(strategy, rng) for _ in range(8)]))
    other.opening()
    kwargs["llm_block_dir"] = tmp_path / "other" / strategy / "rep01"
    with pytest.raises(search.OpeningError, match="already bound"):
        search.run_block(**kwargs)
    assert sf.read_bytes() == expected


def test_random_opening_replays_memory_prefix_into_a_new_persistent_ledger(tmp_path):
    path = tmp_path / "random_opening.jsonl"
    source = search.random_opening("spread", Surface(), seed=14, block="r02")
    replayed = search.random_opening("spread", Surface(), seed=14, block="r02", stored=source[:3], path=path)
    assert replayed == source == [json.loads(line) for line in path.read_text().splitlines()[1:]]
    assert search.random_opening("spread", Surface(), seed=14, block="r02", path=path) == source
    with pytest.raises(search.OpeningError, match="differs"):
        search.random_opening("spread", Surface(), seed=14, block="r02", path=path, stored=source[:-1])
