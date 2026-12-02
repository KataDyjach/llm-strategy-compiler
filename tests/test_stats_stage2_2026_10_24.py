"""Tests of tools/stats_stage2_2026_10_24.py: every estimator against hand-computed values on small synthetic inputs,
and the row selections of the pairings."""
import importlib.util
import json
import math
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("stats_stage2", ROOT / "tools" / "stats_stage2_2026_10_24.py")
S = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(S)


# ---------------------------------------------------------------- Wilson
def test_wilson_5_of_10():
    # z = 1.959964: centre 0.5, half width 1.959964 / 13.841459 * sqrt(2.5 + 0.960365) = 0.263407
    lo, hi = S.wilson(5, 10)
    assert lo == pytest.approx(0.236593, abs=1e-6)
    assert hi == pytest.approx(0.763407, abs=1e-6)


def test_wilson_0_of_5_and_5_of_5():
    # x = 0: interval (0, z^2 / (n + z^2)) = (0, 3.841459 / 8.841459) = (0, 0.434482)
    lo, hi = S.wilson(0, 5)
    assert lo == pytest.approx(0.0, abs=1e-12)
    assert hi == pytest.approx(0.434482, abs=1e-6)
    lo, hi = S.wilson(5, 5)
    assert lo == pytest.approx(1 - 0.434482, abs=1e-6)
    assert hi == pytest.approx(1.0, abs=1e-12)


# ---------------------------------------------------------------- pass@k and pass^k
def test_pass_at_k_and_hat_k_hand_values():
    # n = 5, c = 2: pass@1 = 0.4; pass@2 = 1 - C(3,2)/C(5,2) = 1 - 3/10 = 0.7; pass@3 = 1 - C(3,3)/C(5,3) = 0.9; pass@4 = 1
    assert S.pass_at_k(5, 2, 1) == pytest.approx(0.4)
    assert S.pass_at_k(5, 2, 2) == pytest.approx(0.7)
    assert S.pass_at_k(5, 2, 3) == pytest.approx(0.9)
    assert S.pass_at_k(5, 2, 4) == pytest.approx(1.0)
    # pass^1 = 0.4; pass^2 = C(2,2)/C(5,2) = 0.1; pass^3 = 0
    assert S.pass_hat_k(5, 2, 1) == pytest.approx(0.4)
    assert S.pass_hat_k(5, 2, 2) == pytest.approx(0.1)
    assert S.pass_hat_k(5, 2, 3) == pytest.approx(0.0)
    # n = 5, c = 4: pass^3 = C(4,3)/C(5,3) = 4/10
    assert S.pass_hat_k(5, 4, 3) == pytest.approx(0.4)
    # all pass, none pass
    assert S.pass_at_k(5, 5, 3) == 1.0 and S.pass_hat_k(5, 5, 5) == 1.0
    assert S.pass_at_k(5, 0, 5) == 0.0 and S.pass_hat_k(5, 0, 1) == 0.0
    # k larger than the number of runs is undefined
    assert math.isnan(S.pass_at_k(3, 1, 4)) and math.isnan(S.pass_hat_k(3, 1, 4))


# ---------------------------------------------------------------- Holm
def test_holm_hand_values():
    # sorted 0.01, 0.03, 0.04: 3 x 0.01 = 0.03; max(0.03, 2 x 0.03) = 0.06; max(0.06, 1 x 0.04) = 0.06
    assert S.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    # capped at 1
    assert S.holm([0.5, 0.6, 0.9]) == pytest.approx([1.0, 1.0, 1.0])


def test_holm_missing_pair_counts_as_one():
    # two computed pairs out of three: 3 x 0.01 = 0.03; max(0.03, 2 x 0.02) = 0.04 (the missing p = 1 ranks last)
    assert S.holm([0.01, 0.02], m=3) == pytest.approx([0.03, 0.04])


# ---------------------------------------------------------------- beta-binomial posterior
def test_beta_binomial_one_row_5_of_5_vs_0_of_5():
    # posteriors Beta(6, 1) and Beta(1, 6): mean difference 6/7 - 1/7 = 5/7
    # P(pA > pB) = 1 - 6 B(6, 7) = 1 - 6 x 5! 6! / 12! = 1 - 518400 / 479001600 = 0.998918
    r = S.beta_binomial_paired([(5, 5)], [(0, 5)])
    assert r["post_mean_exact"] == pytest.approx(5 / 7)
    assert r["post_mean_mc"] == pytest.approx(5 / 7, abs=2e-3)
    assert r["p_gt0"] == pytest.approx(1 - 518400 / 479001600, abs=5e-4)
    # variance: 2 x (6 x 1) / (49 x 8) = 12 / 392
    assert r["post_sd_exact"] == pytest.approx(math.sqrt(12 / 392))


def test_beta_binomial_identical_runs_give_zero_difference():
    r = S.beta_binomial_paired([(3, 5), (5, 5)], [(3, 5), (0, 5)], same=[True, False])
    # row 1 contributes exactly 0; row 2 contributes 5/7; mean over 2 rows = 5/14
    assert r["post_mean_exact"] == pytest.approx(5 / 14)
    assert r["post_mean_mc"] == pytest.approx(5 / 14, abs=2e-3)
    r0 = S.beta_binomial_paired([(3, 5)], [(3, 5)], same=[True])
    assert r0["cri_lo"] == 0.0 and r0["cri_hi"] == 0.0


def test_beta_binomial_is_deterministic():
    a, b = [(2, 5), (4, 5)], [(1, 5), (5, 5)]
    first, second = S.beta_binomial_paired(a, b), S.beta_binomial_paired(a, b)
    assert first == second


# ---------------------------------------------------------------- bootstrap
def test_bootstrap_constant_differences():
    r = S.bootstrap_rows([0.2, 0.2, 0.2])
    assert r["boot_lo"] == pytest.approx(0.2) and r["boot_hi"] == pytest.approx(0.2) and r["boot_p"] == 0.0
    z = S.bootstrap_rows([0.0, 0.0])
    assert z["boot_p"] == 1.0


# ---------------------------------------------------------------- cumulative pass rate after each repair
def test_cumulative_rates_hand_values():
    # runs: pass on attempt 0; pass on repair 2; never (4 attempts); never (stopped after 2 attempts)
    assert S.cumulative_rates([0, 2, None, None]) == [(1, 4), (1, 4), (2, 4), (2, 4)]


def _write_run(base: Path, outcomes: list[str]):
    for j, o in enumerate(outcomes):
        d = base / f"attempt{j}"
        d.mkdir(parents=True)
        (d / "grade.json").write_text(json.dumps({"outcome": o, "passes_at_99": o == "equivalent", "passes_at_127": False}))
        (d / "record.json").write_text(json.dumps({"usd": 0.5, "name": "X"}))


def test_score_run_recomputes_repairgate(tmp_path):
    run = tmp_path / "run1"
    _write_run(run, ["crashed", "ran_but_wrong", "equivalent"])
    s = S.score_run(run)
    assert s["passes"] and s["first_pass"] == 2 and s["attempts"] == 3 and s["usd"] == pytest.approx(1.5)
    assert s["score_json_mismatch"] == "no score.json"
    (run / "score.json").write_text(json.dumps({"passes_at_999": True, "first_passing_attempt": 2,
                                                "cumulative_pass": {"0": False, "1": False, "2": True}}))
    assert S.score_run(run)["score_json_mismatch"] == ""


# ---------------------------------------------------------------- the pairing row sets
def test_pairing_row_sets():
    assert S.O1_COUNTED == sorted(set(range(1, 30)) - {1, 3, 6, 18}) and len(S.O1_COUNTED) == 25
    assert S.O2_GENERATED == sorted(set(range(1, 30)) - {2, 3, 6, 18, 22}) and len(S.O2_GENERATED) == 24
    assert len(S.O2_COUNTED) == 26 and 1 in S.O2_COUNTED and {2, 22} <= set(S.O2_COUNTED)
    assert S.PAIR_25 == sorted(set(range(2, 30)) - {3, 6, 18}) and len(S.PAIR_25) == 25
    assert S.PAIR_23 == sorted(set(range(2, 30)) - {2, 3, 6, 18, 22}) and len(S.PAIR_23) == 23


def test_pairing_on_synthetic_results(tmp_path):
    """Oracle 1 passes every run; Oracle 2 fails every run of its own rows; rows 2 and 22 of Oracle 2 are Oracle 1's runs.
    25-row pairing: 23 rows differ by 1 and 2 rows by exactly 0, so the observed difference is 23/25; 23-row pairing: 1."""
    m = "model_x"
    for r in S.O1_COUNTED:
        for k in range(1, 3):
            _write_run(tmp_path / m / "oracle_1" / "ledger" / f"row{r:02d}" / f"run{k}", ["equivalent"])
    for r in S.O2_GENERATED:
        for k in range(1, 3):
            _write_run(tmp_path / m / "oracle_2" / "ledger" / f"row{r:02d}" / f"run{k}", ["ran_but_wrong"] * 4)
    res = S.analyse(tmp_path)
    fam = res["families"].set_index(["oracle", "source"])
    assert fam.loc[("oracle_2", "ledger"), "rows_with_runs"] == 26
    assert fam.loc[("oracle_2", "ledger"), "passes_999"] == 4          # rows 2 and 22 x 2 runs, borrowed from Oracle 1
    p = res["pairs"].set_index("pairing")
    assert p.loc["25 shared rows", "n_rows"] == 25 and p.loc["25 shared rows", "rows_identical_runs"] == 2
    assert p.loc["25 shared rows", "observed_diff"] == pytest.approx(23 / 25)
    assert p.loc["23 independent rows", "n_rows"] == 23 and p.loc["23 independent rows", "rows_identical_runs"] == 0
    assert p.loc["23 independent rows", "observed_diff"] == pytest.approx(1.0)
    # name-only families absent: those two pairs are not computed and Holm counts them as p = 1
    assert not p.loc["O1 counted 25", "available"] and not p.loc["O2 counted 26", "available"]
    t = p.loc["25 shared rows", "tail_two_sided"]
    assert p.loc["25 shared rows", "holm_bayes_f25"] == pytest.approx(min(1.0, 3 * t))
    cum = res["cumulative"]
    o2 = cum[(cum.oracle == "oracle_2")]
    assert list(o2["passes"]) == [4, 4, 4, 4] and list(o2["runs"]) == [52] * 4
