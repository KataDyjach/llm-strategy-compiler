"""Tests of tools/stats_stage2_2026_10_25.py (statistics, version 2) on a synthetic results tree: both models, both oracles, specification ('ledger') and name only, an incomplete family, a missing
family and an 'assumptions' family. Checks the bootstrap over characteristics on hand cases, Holm's m, the 23-row Oracle 1 vs
Oracle 2 line in Holm and the 25-row line outside, the cost table arithmetic and the error-group counts."""
import importlib.util
import json
import math
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("stats_stage2_v2", ROOT / "tools" / "stats_stage2_2026_10_25.py")
S = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(S)

SON, OPU = "claude-sonnet-5-5", "claude-opus-5-5"
CRASH_MSG = "Traceback (most recent call last):\n  File 'module.py', line 12\nValueError: cannot convert NA to integer"
ASSUME_ROWS = S.O1_COUNTED[:5]          # rows 2, 4, 5, 7, 8
ASSUME_FAIL_ROW = ASSUME_ROWS[0]        # row 2: every run fails


def write_run(root, model, oracle, source, row, run, outcomes, usd=0.01, crash_msg=None, tool_errors=None):
    """One run folder: attempt j has outcome outcomes[j]; tool_errors maps attempt index -> list of error texts."""
    rd = root / model / oracle / source / f"row{row:02d}" / f"run{run}"
    tool_errors = tool_errors or {}
    for j, o in enumerate(outcomes):
        ad = rd / f"attempt{j}"
        ad.mkdir(parents=True)
        g = {"outcome": o, "check": "execution", "passes_at_99": o == "equivalent", "passes_at_127": o == "equivalent"}
        if o == "crashed":
            g["message"] = crash_msg or "Error"
        (ad / "grade.json").write_text(json.dumps(g))
        msgs = []
        if tool_errors.get(j):
            msgs.append({"role": "user", "content": [{"type": "tool_result", "is_error": True, "content": t}
                                                     for t in tool_errors[j]]})
        (ad / "record.json").write_text(json.dumps({"usd": usd, "name": f"char{row}", "messages_after": msgs}))
    eq = [j for j, o in enumerate(outcomes) if o == "equivalent"]
    fp = min(eq) if eq else None
    (rd / "score.json").write_text(json.dumps({
        "passes_at_999": bool(eq), "first_passing_attempt": fp,
        "cumulative_pass": {str(j): fp is not None and fp <= j for j in range(len(outcomes))}}))


PASS = ["equivalent"]
PASS2 = ["ran_but_wrong", "equivalent"]
FAIL4 = ["ran_but_wrong"] * 4


def name_only_outcome(row, run):
    """Name only: run passes when run <= row % 3 (row % 3 == 0: no run passes)."""
    return PASS2 if run <= row % 3 else FAIL4


@pytest.fixture(scope="module")
def tree(tmp_path_factory):
    root = tmp_path_factory.mktemp("results")
    for model in (SON, OPU):
        for row in S.O1_COUNTED:
            for run in range(1, 6):
                write_run(root, model, "oracle_1", "ledger", row, run, PASS)
        for row in S.O2_GENERATED:
            for run in range(1, 6):
                write_run(root, model, "oracle_2", "ledger", row, run, PASS)
    # Sonnet: both name-only families complete
    for row in S.O1_COUNTED:
        for run in range(1, 6):
            write_run(root, SON, "oracle_1", "name_only", row, run, name_only_outcome(row, run))
    for row in S.O2_GENERATED:
        for run in range(1, 6):
            write_run(root, SON, "oracle_2", "name_only", row, run, name_only_outcome(row, run))
    # a name-only folder outside the count (row 1 is a served input under Oracle 1): 1 attempt at 0.50 dollars
    write_run(root, SON, "oracle_1", "name_only", 1, 1, PASS, usd=0.50)
    # Opus: Oracle 1 name only incomplete (first 10 counted rows, 3 runs each, run 1 passes); Oracle 2 name only missing
    for row in S.O1_COUNTED[:10]:
        for run in range(1, 4):
            write_run(root, OPU, "oracle_1", "name_only", row, run, PASS if run == 1 else FAIL4)
    # Sonnet 'assumptions' family on Oracle 1: 5 rows x 5 runs, 0.02 dollars per attempt; row 2 fails every run with
    # two crashed attempts each; the passing runs each have one 'Unknown tool: python' error; run 1 of row 2 has two
    # get_characteristic errors that differ only in a number
    for row in ASSUME_ROWS:
        for run in range(1, 6):
            if row == ASSUME_FAIL_ROW:
                te = {0: ["Error executing tool get_characteristic: row 12", "Error executing tool get_characteristic: row 7"]} \
                    if run == 1 else {}
                write_run(root, SON, "oracle_1", "assumptions", row, run,
                          ["crashed", "crashed", "ran_but_wrong", "ran_but_wrong"], usd=0.02, crash_msg=CRASH_MSG,
                          tool_errors=te)
            else:
                write_run(root, SON, "oracle_1", "assumptions", row, run, PASS, usd=0.02,
                          tool_errors={0: ["Unknown tool: python"]})
    return root


@pytest.fixture(scope="module")
def res(tree):
    return S.analyse(tree)


def pair(res, model, pair_name, pairing=None):
    p = res["pairs"]
    sel = p[(p.model == model) & (p.pair == pair_name)]
    if pairing:
        sel = sel[sel.pairing == pairing]
    assert len(sel) == 1, (model, pair_name, pairing, len(sel))
    return sel.iloc[0]


def fam(res, model, oracle, source, table="families"):
    t = res[table]
    sel = t[(t.model == model) & (t.oracle == oracle) & (t.source == source)]
    assert len(sel) == 1
    return sel.iloc[0]


# ---------------------------------------------------------------- bootstrap over characteristics, hand cases
def test_bootstrap_hand_case_half_zeros_half_ones():
    # 10 rows, 5 at rate 0 and 5 at rate 1: a resampled mean is Binomial(10, 0.5) / 10. Exact CDF: P(X <= 1) = 11/1024 =
    # 0.0107, P(X <= 2) = 56/1024 = 0.0547, so the 2.5% quantile is 0.2; by symmetry the 97.5% quantile is 0.8.
    b = S.bootstrap_rows([0.0] * 5 + [1.0] * 5)
    assert b["boot_lo"] == pytest.approx(0.2)
    assert b["boot_hi"] == pytest.approx(0.8)
    # the p-value tests the mean against 0: P(resampled mean <= 0) = P(X = 0) = 1/1024, so p = 2/1024 = 0.00195
    # (10000 resamples: about 10 hits at 0, standard error about 0.0009)
    assert b["boot_p"] == pytest.approx(2 / 1024, abs=0.0015)


def test_bootstrap_constant_difference_and_zero():
    # every row differs by 0.4: every resampled mean is 0.4, interval (0.4, 0.4), p = 2 x min(0, 1) = 0
    b = S.bootstrap_rows([0.4] * 7)
    assert (b["boot_lo"], b["boot_hi"], b["boot_p"]) == pytest.approx((0.4, 0.4, 0.0))
    # every row 0: share <= 0 and share >= 0 are both 1, p capped at 1
    b = S.bootstrap_rows([0.0] * 7)
    assert b["boot_p"] == 1.0 and b["boot_lo"] == 0.0 and b["boot_hi"] == 0.0
    assert math.isnan(S.bootstrap_rows([])["boot_lo"])


def test_family_interval_is_over_rows_not_runs(res):
    # Opus Oracle 1 name only: 10 rows, 3 runs each, 1 pass each: every row rate 1/3, so the mean row rate and both
    # bootstrap bounds are exactly 1/3; the Wilson interval over the 30 runs is wider than a point
    f = fam(res, OPU, "oracle_1", "name_only")
    assert f["mean_row_pass_rate"] == pytest.approx(1 / 3)
    assert f["boot_lo"] == pytest.approx(1 / 3) and f["boot_hi"] == pytest.approx(1 / 3)
    assert f["runs"] == 30 and f["passes_999"] == 10
    assert f["wilson_lo"] < 1 / 3 < f["wilson_hi"]
    # Sonnet Oracle 1 name only: the interval equals bootstrap_rows of its row rates (row % 3 passes of 5)
    f = fam(res, SON, "oracle_1", "name_only")
    rates = [min(r % 3, 5) / 5 for r in S.O1_COUNTED]
    b = S.bootstrap_rows(rates)
    assert f["mean_row_pass_rate"] == pytest.approx(sum(rates) / len(rates))
    assert (f["boot_lo"], f["boot_hi"]) == pytest.approx((b["boot_lo"], b["boot_hi"]))


def test_completeness_flags(res):
    assert bool(fam(res, SON, "oracle_1", "ledger")["complete"])
    assert bool(fam(res, SON, "oracle_2", "name_only")["complete"])        # 24 own rows + rows 2 and 22 from Oracle 1
    f = fam(res, OPU, "oracle_1", "name_only")
    assert not bool(f["complete"])
    assert "rows missing" in f["incomplete_reason"] and "fewer than 5 runs" in f["incomplete_reason"]


# ---------------------------------------------------------------- pairs and Holm
def test_holm_m_equals_number_of_computed_pairs(res):
    p = res["pairs"]
    for model, expected_m in ((SON, 3), (OPU, 2)):
        holm_rows = p[(p.model == model) & (p.role == S.ROLE_HOLM) & (p.status == "computed")]
        assert len(holm_rows) == expected_m
        assert set(holm_rows["holm_m"]) == {expected_m}
        assert list(holm_rows["holm_boot_p"]) == pytest.approx(S.holm(list(holm_rows["boot_p"])))
    # Opus Oracle 2 vs name only: family absent, 'not run', no Holm value
    r = pair(res, OPU, "Oracle 2 vs name only")
    assert r["status"] == "not run" and "B has no graded runs" in r["flag"]
    assert math.isnan(r["holm_boot_p"])


def test_23_row_line_in_holm_and_25_row_line_outside(res):
    for model in (SON, OPU):
        r23 = pair(res, model, "Oracle 1 vs Oracle 2", "23 independent rows")
        r25 = pair(res, model, "Oracle 1 vs Oracle 2", "25 shared rows")
        assert r23["role"] == S.ROLE_HOLM and r23["n_rows"] == 23 and r23["rows_identical_runs"] == 0
        assert not math.isnan(r23["holm_boot_p"])
        assert r25["role"] == S.ROLE_BESIDE and r25["n_rows"] == 25 and r25["rows_identical_runs"] == 2
        assert math.isnan(r25["holm_boot_p"]) and r25["holm_m"] is S.pd.NA


def test_incomplete_pair_computed_on_shared_rows_and_flagged(res):
    r = pair(res, OPU, "Oracle 1 vs name only")
    assert r["status"] == "computed" and r["n_rows"] == 10
    assert "B incomplete" in r["flag"] and "10 of 25 rows" in r["flag"]
    # A passes 5/5 on every row, B 1/3: observed difference 2/3 on every row, so the bootstrap interval is a point
    assert r["observed_diff"] == pytest.approx(2 / 3)
    assert (r["boot_lo"], r["boot_hi"], r["boot_p"]) == pytest.approx((2 / 3, 2 / 3, 0.0))


def test_sonnet_name_only_pairs_computed(res):
    r1 = pair(res, SON, "Oracle 1 vs name only")
    r2 = pair(res, SON, "Oracle 2 vs name only")
    assert r1["status"] == r2["status"] == "computed" and r1["flag"] == "" and r2["flag"] == ""
    assert r1["n_rows"] == 25 and r2["n_rows"] == 26
    rates1 = [1 - min(r % 3, 5) / 5 for r in S.O1_COUNTED]
    assert r1["observed_diff"] == pytest.approx(sum(rates1) / 25)


def test_assumptions_family_is_a_comparison_run_outside_holm(res):
    p = res["pairs"]
    sel = p[(p.model == SON) & (p.A == "oracle_1/assumptions")]
    assert len(sel) == 1
    r = sel.iloc[0]
    assert r["B"] == "oracle_1/ledger" and r["role"] == S.ROLE_COMPARISON and r["status"] == "computed"
    assert r["n_rows"] == 5 and "5 of 25 rows" in r["flag"]
    assert r["observed_diff"] == pytest.approx(-0.2)        # one of 5 rows at 0 against 1
    assert math.isnan(r["holm_boot_p"])
    # no assumptions comparison for Opus (no such family)
    assert len(p[(p.model == OPU) & (p.role == S.ROLE_COMPARISON)]) == 0


# ---------------------------------------------------------------- cost table
def test_cost_table_arithmetic(res):
    c = fam(res, SON, "oracle_1", "assumptions", "cost")
    # 25 runs; row 2: 5 runs x 4 attempts = 20, other rows 20 runs x 1 attempt = 20; 40 attempts x 0.02 = 0.80 dollars;
    # 20 passing runs: 0.04 per passing run, 0.032 per run, 0.02 per attempt
    assert (c["runs"], c["graded_attempts"], c["passing_runs"]) == (25, 40, 20)
    assert c["usd"] == pytest.approx(0.80)
    assert c["usd_per_passing_run"] == pytest.approx(0.04)
    assert c["usd_per_run"] == pytest.approx(0.032)
    assert c["usd_per_attempt"] == pytest.approx(0.02)
    assert c["usd_other_folders"] == pytest.approx(0.0)
    # Sonnet Oracle 1 name only: row 1 (not counted) costs 0.50 and is outside the count
    c = fam(res, SON, "oracle_1", "name_only", "cost")
    att = sum(2 if run <= r % 3 else 4 for r in S.O1_COUNTED for run in range(1, 6))
    passes = sum(min(r % 3, 5) for r in S.O1_COUNTED)
    assert c["graded_attempts"] == att and c["passing_runs"] == passes
    assert c["usd"] == pytest.approx(0.01 * att)
    assert c["usd_other_folders"] == pytest.approx(0.50)
    assert c["usd_per_passing_run"] == pytest.approx(0.01 * att / passes)
    # Sonnet Oracle 2, source 'ledger': borrowed rows 2 and 22 are not costed here: 24 rows x 5 runs x 0.01
    c = fam(res, SON, "oracle_2", "ledger", "cost")
    assert c["runs"] == 120 and c["usd"] == pytest.approx(1.20)


# ---------------------------------------------------------------- error groups
def test_error_group_counts(res):
    g, s = res["error_groups"], res["error_summary"]
    fg = g[(g.model == SON) & (g.oracle == "oracle_1") & (g.source == "assumptions")]
    crash = fg[fg.kind == "crashed attempt"]
    assert len(crash) == 1
    assert crash.iloc[0]["check"] == "execution"
    assert crash.iloc[0]["group"] == "ValueError: cannot convert NA to integer"
    assert crash.iloc[0]["count"] == 10
    tool = dict(zip(fg[fg.kind == "tool error"]["group"], fg[fg.kind == "tool error"]["count"]))
    assert tool == {"Unknown tool: python": 20, "Error executing tool get_characteristic: row N": 2}
    row = s[(s.model == SON) & (s.oracle == "oracle_1") & (s.source == "assumptions")].iloc[0]
    assert (row["graded_attempts"], row["crashed_attempts"], row["tool_errors"]) == (40, 10, 22)
    # no other family has errors
    assert len(g[(g.source != "assumptions")]) == 0
    assert int(s["crashed_attempts"].sum()) == 10 and int(s["tool_errors"].sum()) == 22


def test_norm_matches_v1_error_class_script():
    src = (ROOT / "tools" / "v1_error_classes_2026_10_24.py").read_text()
    assert "re.sub(r\"'[^']{1,40}'\", \"'X'\", s)" in src and "re.sub(r\"\\d+\", \"N\", s)" in src and "s[:150]" in src
    assert S.norm_msg("KeyError: 'abc' at 12") == "KeyError: 'X' at N"


# ---------------------------------------------------------------- report
def test_report_written_without_dashes(res, tree, tmp_path):
    rep = S.write_outputs(res, tree, tmp_path / "out", ROOT)
    assert "old grading rule" in rep
    for ch in (chr(0x2014), chr(0x2013)):
        assert ch not in rep
        assert ch not in (ROOT / "tools" / "stats_stage2_2026_10_25.py").read_text()
        assert ch not in Path(__file__).read_text()
    for f in ("families", "pairs", "cost", "error_groups", "error_summary", "cumulative"):
        assert (tmp_path / "out" / f"{f}.csv").exists()
