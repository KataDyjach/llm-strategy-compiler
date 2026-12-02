"""Allocation evidence: independent examples, mutations, real runner and provenance."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from llm_pipeline.stage2_codegen import portfolio_weights as pw
from llm_pipeline.stage2_codegen import run_levels as runner
from llm_pipeline.stage2_codegen import levels


def world():
    """Four months, entry/exit, two identifiable factors, nonconstant returns."""
    predictions, panels, gs, ts, fs = [], [], [], [], []
    for i, date in enumerate(pd.date_range("2020-01-31", periods=4, freq="ME")):
        cusips = ["a", "b", "c", "d", "e", "f" if i < 2 else "g"]
        signal = np.array([-2., -1., 0., 1., 2., 3.])
        z = np.column_stack([signal, np.ones(6)])
        hist = np.array([[.01, .02], [.02, -.01], [-.01, .01], [.04, .03]]) * (1 + .1 * i)
        actual = np.array([.01, -.02, .04, .02, -.01, .03]) * (i + 1) + signal * .001 * i * i
        den = np.arange(1, 7) * (1 + .05 * i)
        predictions.append(pd.DataFrame({"date": date, "cusip": cusips, "actual": actual,
                                         "r_exc": actual * den, "scale_den": den, "expected": z @ hist.mean(axis=0)}))
        panels.append(pd.DataFrame({"date": date, "cusip": cusips, "signal": signal}))
        gs.append(pd.DataFrame({"refit_month": date, "instrument": ["signal", "signal", "const", "const"],
                               "factor": [1, 2, 1, 2], "gamma": [1., 0., 0., 1.]}))
        ts.append(pd.DataFrame({"date": date, "position": range(4), "f1": hist[:, 0], "f2": hist[:, 1]}))
        realised = np.linalg.lstsq(z, actual, rcond=None)[0]
        fs.append(pd.DataFrame({"date": [date], "f1": [realised[0]], "f2": [realised[1]]}))
    inp = dict(zip(pw.INPUT_FILES, [pd.concat(predictions), pd.concat(panels), pd.concat(gs), pd.concat(ts), pd.concat(fs)]))
    w, f = pw.reconstruct(inp)
    acc = pw.accounting(w, inp["oos_predictions.parquet"])
    spread = acc[acc.portfolio == "spread"].set_index("month")
    tan = acc[acc.portfolio == "tangency"].set_index("month")
    monthly = pd.DataFrame({"ls_gross": spread.gross, "ls_net_19bp_scaled_weights": spread.net,
                            "ls_turnover_raw_scaled_weights": spread.turnover,
                            "tangency_gross": tan.gross, "tangency_net_19bp_scaled_weights": tan.net}).reset_index()
    return inp, w, f, monthly


@pytest.fixture
def installed(tmp_path):
    inp, w, f, monthly = world()
    folder = tmp_path / "L4"
    (folder / "inputs").mkdir(parents=True)
    (folder / "targets").mkdir()
    out = tmp_path / "output"; out.mkdir()
    for name, df in inp.items():
        df.to_parquet(folder / "inputs" / name, index=False)
    monthly.to_csv(folder / "targets/monthly.csv", index=False)
    pw.build_reference(folder, folder / "targets")
    monthly.to_csv(out / "monthly.csv", index=False)
    w.to_parquet(out / pw.WEIGHT_FILE, index=False)
    f.to_parquet(out / pw.FACTOR_FILE, index=False)
    smoothing = pd.DataFrame({"portfolio": ["spread", "tangency"], "gamma": [0., 0.],
                              "gross_sharpe": [1., 2.], "net_sharpe": [.5, 1.5], "turnover": [.3, .4]})
    for dest in [out, folder / "targets"]:
        smoothing.to_csv(dest / "smoothing.csv", index=False)
    return folder, out


def test_reference_and_runner_identity(installed):
    folder, out = installed
    pw.validate_reference(folder)
    g = runner.compare_level("L4", out, folder / "targets")
    assert g["outcome"] == g["returns_outcome"] == "equivalent"
    assert g["weights"]["accounting_passed"]
    assert g["weights"]["factor_checks"]["months_checked"] == 4


@pytest.mark.parametrize("mutation", ["sign", "dollar_scale", "omit", "duplicate", "infinity", "extra", "wrong_factor", "risk"])
def test_weight_mutations_fail(mutation):
    inp, w, f, mon = world(); ref = w.copy()
    if mutation == "sign": w.loc[0, "scaled_weight"] *= -1
    elif mutation == "dollar_scale": w.dollar_position *= 2
    elif mutation == "omit": w = w.iloc[1:]
    elif mutation == "duplicate": w = pd.concat([w, w.iloc[[0]]])
    elif mutation == "infinity": w.loc[0, "scaled_weight"] = np.inf
    elif mutation == "extra": w = pd.concat([w, w.iloc[[0]].assign(cusip="alien")])
    elif mutation == "wrong_factor": f.loc[0, "factor"] = 8
    elif mutation == "risk": f.weight *= 2
    result = pw.grade_weights(w, f, ref, mon, inp)
    assert result["outcome"] != "equivalent"


def test_different_allocations_can_have_identical_gross_return():
    # Two bonds with equal returns, a fully invested long book, two months.
    dates = pd.to_datetime(["2020-01-31", "2020-02-29"])
    rows = [(d, c) for d in dates for c in ["a", "b"]]
    o = pd.DataFrame(rows, columns=["date", "cusip"]).assign(actual=.02, r_exc=.04, scale_den=2.)
    ref = o.rename(columns={"date": "month"})[["month", "cusip"]].assign(portfolio="spread", scaled_weight=[1., 0., 1., 0.], dollar_position=[.5, 0., .5, 0.])
    alt = ref.assign(scaled_weight=[0., 1., 0., 1.], dollar_position=[0., .5, 0., .5])
    a, b = pw.accounting(ref, o), pw.accounting(alt, o)
    np.testing.assert_allclose(a.gross, b.gross)
    np.testing.assert_allclose(a.net, b.net, equal_nan=True)
    assert not pw.compare_weights(alt, ref)["passed"]


def test_costs_handle_exit_and_current_base_independently():
    # Manually known trade: a goes 1 -> 0, b goes 0 -> 2, so scaled turnover 3.
    months = pd.to_datetime(["2020-01-31", "2020-02-29"])
    o = pd.DataFrame({"date": months, "cusip": ["a", "b"], "actual": [.1, .2], "r_exc": [.2, .8], "scale_den": [2., 4.]})
    w = pd.DataFrame({"month": months, "cusip": ["a", "b"], "portfolio": "spread", "scaled_weight": [1., 2.], "dollar_position": [.5, .5]})
    acc = pw.accounting(w, o)
    assert acc.iloc[0].turnover == 3.
    assert acc.iloc[0].turnover_dollar == 1.
    assert acc.iloc[0].net == pytest.approx(.1 - .00189 * 3)
    assert acc.iloc[0].net_dollar == pytest.approx(.1 - .00189)
    assert np.isnan(acc.iloc[-1].net)


def test_runner_reports_returns_separately_from_allocations(installed):
    folder, out = installed
    w = pd.read_parquet(out / pw.WEIGHT_FILE); w.scaled_weight *= 2
    w.to_parquet(out / pw.WEIGHT_FILE, index=False)
    g = runner.compare_level("L4", out, folder / "targets")
    assert g["returns_outcome"] == "equivalent" and g["outcome"] == "ran_but_wrong"
    assert not g["weights"]["reference_agreement"]["passed"]


def test_stale_reference_is_benchmark_fault_even_when_candidate_missing(installed):
    folder, out = installed
    (folder / "targets/weights_provenance.json").unlink()
    (out / pw.WEIGHT_FILE).unlink()
    assert runner.compare_level("L4", out, folder / "targets")["outcome"] == "benchmark_fault"


def test_changed_input_invalidates_weight_reference(installed):
    folder, _ = installed
    p = folder / "inputs/oos_predictions.parquet"
    d = pd.read_parquet(p).assign(expected=999.)
    d.to_parquet(p, index=False)
    with pytest.raises(ValueError, match="source changed"):
        pw.validate_reference(folder)


def test_missing_candidate_weights_is_output_failure(installed):
    folder, out = installed
    (out / pw.WEIGHT_FILE).unlink()
    assert runner.compare_level("L4", out, folder / "targets")["outcome"] == "crashed"


def test_chain_uses_own_return_inputs(installed, tmp_path):
    folder, out = installed
    paths = list((folder / "inputs").glob("*.parquet"))
    grade = runner.chain_weight_grade(out, folder / "targets", paths)
    assert grade["accounting_passed"]
    p = tmp_path / "oos_predictions.parquet"
    d = pd.read_parquet(folder / "inputs/oos_predictions.parquet")
    d.actual *= 2; d.r_exc *= 2; d.to_parquet(p, index=False)
    paths = [p if x.name == p.name else x for x in paths]
    grade = runner.chain_weight_grade(out, folder / "targets", paths)
    assert not grade["accounting_passed"]


def test_repaired_passing_attempt_wins_equal_return_share(tmp_path):
    from llm_pipeline.stage2_codegen.run_l1 import run_score
    for i, outcome in enumerate(["ran_but_wrong", "equivalent"]):
        p = tmp_path / f"attempt{i}"; p.mkdir()
        (p / "grade.json").write_text(json.dumps({"outcome": outcome, "share_within_tolerance": 1.}))
    assert run_score(tmp_path)["best_attempt"] == 1


def test_common_contract_reports_outputs_without_calculation_rules():
    text = levels.CONTRACT["L4"]["output"].split("Also write /output/portfolio_weights.parquet", 1)[1]
    for forbidden in ["percentile", "covariance", "0.00189", "0.01", "0.25", "rank", "ridge", "pinv"]:
        assert forbidden not in text
    assert pw.WEIGHT_FILE in levels.OUTPUT_FILES["L4"] and pw.FACTOR_FILE in levels.OUTPUT_FILES["L4"]


def test_reference_preflight_runs_before_api_import(tmp_path, monkeypatch):
    import asyncio
    from types import SimpleNamespace
    monkeypatch.setattr(runner, "level_dir", lambda *args: tmp_path / "missing")
    # No API import/client construction or request is possible before this failure.
    with pytest.raises(runner.ReferenceFault):
        asyncio.run(runner.generate_async(SimpleNamespace(level="L4", oracle="oracle_1")))


def test_chain_rejects_legacy_module_before_execution(tmp_path):
    module = tmp_path / "module.py"; module.write_text("raise AssertionError('must not execute')")
    (tmp_path / "grade.json").write_text(json.dumps({"outcome": "equivalent"}))
    with pytest.raises(SystemExit, match="predates"):
        runner.require_weight_module(module)
    (tmp_path / "grade.json").write_text(json.dumps({"outcome": "equivalent", "contract_version": pw.VERSION}))
    runner.require_weight_module(module)


def test_legacy_outputs_require_explicit_mode(installed):
    folder, out = installed
    (out / pw.WEIGHT_FILE).unlink()
    (out / pw.FACTOR_FILE).unlink()
    assert runner.compare_level("L4", out, folder / "targets")["outcome"] == "crashed"
    old = runner.compare_level("L4", out, folder / "targets", legacy_l4=True)
    assert old["outcome"] == "equivalent" and old["contract_version"].startswith("legacy")


def test_hand_calculated_spread_and_tangency():
    inp, _, _, _ = world()
    mu = np.array([.02, .01])
    # Four observations have mean mu and SAMPLE covariance diag(.0006, .0024).
    hist = mu + np.array([[.03, 0.], [-.03, 0.], [0., .06], [0., -.06]])
    tr = inp["train_factors.parquet"].copy().reset_index(drop=True)
    tr[["f1", "f2"]] = np.tile(hist, (4, 1))
    inp["train_factors.parquet"] = tr
    o = inp["oos_predictions.parquet"].copy().reset_index(drop=True)
    o.expected = np.tile(np.arange(-2., 4.) * .02 + .01, 4)
    inp["oos_predictions.parquet"] = o
    w, f = pw.reconstruct(inp)
    # Closed-form coefficients for diagonal covariance, independent of helper solver.
    a = .01 * np.array([.02 / .0006, .01 / .0024]) / np.sqrt(.02**2 / .0006 + .01**2 / .0024)
    np.testing.assert_allclose(f.weight.to_numpy().reshape(-1, 2), np.tile(a, (4, 1)), atol=1e-14)
    assert np.sqrt(a @ np.diag([.0006, .0024]) @ a) == pytest.approx(.01)
    for _, group in w[w.portfolio == "spread"].groupby("month"):
        np.testing.assert_array_equal(group.scaled_weight, [-1, 0, 0, 0, 0, 1])
    # For B=[signal,1], B'B=[[19,3],[3,6]], determinant=105.
    s = np.arange(-2., 4.)
    expected_bond = ((6*s - 3)*a[0] + (19 - 3*s)*a[1]) / 105
    for _, group in w[w.portfolio == "tangency"].groupby("month"):
        np.testing.assert_allclose(group.scaled_weight, expected_bond, atol=1e-14)


def test_invalid_chain_evidence_preserves_financial_verdict(installed):
    folder, out = installed
    (out / pw.WEIGHT_FILE).write_bytes(b"invalid parquet")
    financial = {"outcome": "equivalent", "statistics": {"example": 1.}, "failed": []}
    g = runner.attach_chain_weights(financial, out, folder / "targets", list((folder / "inputs").glob("*.parquet")))
    assert g["outcome"] == g["financial_outcome"] == "equivalent"
    assert g["statistics"] == financial["statistics"] and g["weights"]["outcome"] == "invalid_output"
    (folder / "targets/weights_provenance.json").unlink()
    g = runner.attach_chain_weights(financial, out, folder / "targets", [])
    assert g["outcome"] == "benchmark_fault" and g["financial_outcome"] == "equivalent"


def test_regrade_distinguishes_generation_contracts():
    from tools.regrade_2026_11_02 import contract_mismatch, saved_contract
    assert contract_mismatch({"outcome": "equivalent"}, "L4", False)
    assert contract_mismatch({"outcome": "equivalent"}, "L5", False)
    assert not contract_mismatch({"contract_version": pw.VERSION}, "L4", False)
    assert not contract_mismatch({"weight_contract_version": pw.VERSION}, "L5", False)
    assert not contract_mismatch({}, "L4", True)
    assert saved_contract({}, "L4").startswith("legacy")


def test_mid_generation_reference_fault_stops_without_repair(tmp_path, monkeypatch):
    import asyncio
    from types import SimpleNamespace
    from llm_pipeline.stage2_codegen import run_l1 as r1
    monkeypatch.setattr(runner, "RESULTS", tmp_path)
    monkeypatch.setattr(r1, "settings", lambda args: {})
    monkeypatch.setattr(r1, "spend_read", lambda: 0.)
    monkeypatch.setattr(r1, "spend_add", lambda value: None)
    monkeypatch.setattr(r1, "cost", lambda *args: 0.)
    monkeypatch.setattr(r1, "WORST_CALL_USD", {"test": .1})
    monkeypatch.setattr(r1, "with_history_cache", lambda messages: messages)
    calls = []
    async def fake_response(*args, **kwargs):
        calls.append(1)
        text = "```python\nprint('example')\n```"
        block = SimpleNamespace(type="text", text=text, model_dump=lambda **kwargs: {"type": "text", "text": text})
        return SimpleNamespace(id="offline", model="test", usage=SimpleNamespace(model_dump=lambda: {}),
                               stop_reason="end_turn", content=[block])
    monkeypatch.setattr(r1, "create_with_retry", fake_response)
    def reference_changed(*args, **kwargs):
        raise runner.ReferenceFault("reference changed during response")
    monkeypatch.setattr(runner, "grade_level", reference_changed)
    args = SimpleNamespace(level="L4", model="test", oracle="oracle_1", source="ledger", temperature=None, max_repairs=3)
    with pytest.raises(SystemExit, match="BENCHMARK FAULT"):
        asyncio.run(runner.one_task(None, None, args, 1, [], 1.))
    assert len(calls) == 1
    grade = json.loads((tmp_path / "l4/test/oracle_1/ledger/run1/attempt0/grade.json").read_text())
    assert grade["outcome"] == "benchmark_fault"
