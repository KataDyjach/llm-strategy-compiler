"""Every output file of L3 and L4 is held to a strict comparison: starting from a stored program output that the grader
accepts, a change of one percent to every tenth value of any one graded column must make the grade fail. A loose comparison
(summary statistics; within 0.005) of the in-sample outputs of L3 and the smoothing table of L4 would let a wrong program
pass on them. The test covers all graded columns of both levels at once, so that no output is left loose.
Needs the stored pilot outputs and the reference files (not in the repository); skipped where they are absent."""
import shutil
from pathlib import Path
import pandas as pd, pytest
from llm_pipeline.stage2_codegen import run_levels as rl

ROOT = Path(__file__).resolve().parents[1]
TG = ROOT / "data/stage2_levels/oracle_1"
STORED = {lv: ROOT / f"results/stage2/{lv.lower()}/claude-sonnet-5-5/oracle_1/frozen_b/run1/attempt0/output" for lv in ("L3", "L4")}
CASES = [("L3", "oos_predictions.parquet", "fitted"), ("L3", "oos_predictions.parquet", "expected"), ("L3", "oos_predictions.parquet", "actual"),
         ("L3", "oos_predictions.parquet", "r_exc"), ("L3", "oos_predictions.parquet", "scale_den"),
         ("L3", "factors_oos.parquet", "f1"), ("L3", "factors_oos.parquet", "f5"), ("L3", "train_factors.parquet", "f1"), ("L3", "train_factors.parquet", "f5"), ("L3", "gammas.parquet", "gamma"),
         ("L3", "in_sample_fit.parquet", "fitted"), ("L3", "in_sample_fit.parquet", "actual"), ("L3", "in_sample_gammas.parquet", "gamma"),
         ("L4", "monthly.csv", "ls_gross"), ("L4", "monthly.csv", "ls_net_19bp_scaled_weights"), ("L4", "monthly.csv", "ls_turnover_raw_scaled_weights"),
         ("L4", "monthly.csv", "tangency_gross"), ("L4", "monthly.csv", "tangency_net_19bp_scaled_weights"),
         ("L4", "smoothing.csv", "gross_sharpe"), ("L4", "smoothing.csv", "net_sharpe"), ("L4", "smoothing.csv", "turnover")]
needs = pytest.mark.skipif(not all(p.exists() for p in STORED.values()) or not (TG / "L3/targets").exists(), reason="stored pilot outputs or reference files absent")


def grade(level, folder):
    return rl._compare_level(level, folder, TG / level / "targets")


@needs
@pytest.mark.parametrize("level", ["L3", "L4"])
def test_the_stored_output_is_accepted(level):
    g = grade(level, STORED[level])
    assert g["outcome"] == "equivalent", g["failed"]
    if level == "L3":
        assert g["in_sample_fitted_share_matching"] >= 0.999 and g["in_sample_gamma_distance"] <= 1e-4


@needs
@pytest.mark.parametrize("level,file,column", CASES)
def test_a_small_change_to_any_graded_column_fails(level, file, column, tmp_path):
    for f in rl.OUTPUT_FILES[level]:
        shutil.copy(STORED[level] / f, tmp_path / f)
    d = pd.read_csv(tmp_path / file) if file.endswith(".csv") else pd.read_parquet(tmp_path / file)
    assert column in d.columns
    v = pd.to_numeric(d[column]).astype(float).copy()
    v.iloc[::10] = v.iloc[::10] * 1.01
    d[column] = v
    d.to_csv(tmp_path / file, index=False) if file.endswith(".csv") else d.to_parquet(tmp_path / file, index=False)
    g = grade(level, tmp_path)
    assert g["outcome"] == "ran_but_wrong", (file, column, g.get("failed"))


@needs
def test_a_factor_number_written_as_text_is_graded_not_a_grader_fault(tmp_path):
    for f in rl.OUTPUT_FILES["L3"]:
        shutil.copy(STORED["L3"] / f, tmp_path / f)
    d = pd.read_parquet(tmp_path / "in_sample_gammas.parquet")
    d["factor"] = d["factor"].astype(int).astype(str)
    d.to_parquet(tmp_path / "in_sample_gammas.parquet", index=False)
    g = rl.grade_outputs("L3", tmp_path, TG / "L3" / "targets") if hasattr(rl, "grade_outputs") else grade("L3", tmp_path)
    assert g["outcome"] == "equivalent", g.get("failed") or g.get("message")


def test_the_smoothing_table_uses_the_element_rule():
    """Pure check, no data: a gross Sharpe ratio off by 0.004 (inside an allowance of 0.005) does not match."""
    from llm_pipeline.stage2_codegen import grader_levels as gl
    import numpy as np
    assert not gl._match(np.array([1.4558 + 0.004]), np.array([1.4558]))[0]
    assert gl._match(np.array([1.4558 + 1e-9]), np.array([1.4558]))[0]
    src = Path(gl.__file__).read_text()
    assert "differ beyond the element rule" in src and "in-sample fitted values" in src and "in-sample Gamma: Procrustes distance" in src


# ---- a badly written output is the program's failure; an unreadable reference is not ----------------------------------------
@needs
def test_a_malformed_date_is_an_unsuccessful_submission_that_may_be_repaired(tmp_path):
    from llm_pipeline.stage2_codegen import ab_spec
    for f in rl.OUTPUT_FILES["L4"]:
        shutil.copy(STORED["L4"] / f, tmp_path / f)
    d = pd.read_csv(tmp_path / "monthly.csv"); d["month"] = d["month"].astype(str); d.loc[0, "month"] = "invalid-month"
    d.to_csv(tmp_path / "monthly.csv", index=False)
    g = grade("L4", tmp_path)
    assert (g["outcome"], g["check"]) == ("crashed", "output") and "monthly.csv" in g["message"] and "not a date" in g["message"]
    msg = ab_spec.repair_message("frozen2_b", g)
    assert msg and "reference" not in msg.lower() and str(tmp_path) not in msg


@needs
def test_text_in_a_value_column_is_an_unsuccessful_submission(tmp_path):
    for f in rl.OUTPUT_FILES["L4"]:
        shutil.copy(STORED["L4"] / f, tmp_path / f)
    d = pd.read_csv(tmp_path / "smoothing.csv"); d["gross_sharpe"] = d["gross_sharpe"].astype(object); d.loc[0, "gross_sharpe"] = "n/a (not computed)"
    d.to_csv(tmp_path / "smoothing.csv", index=False)
    g = grade("L4", tmp_path)
    assert (g["outcome"], g["check"]) == ("crashed", "output") and "not a number" in g["message"]


@needs
def test_an_unreadable_reference_is_not_blamed_on_the_program(tmp_path):
    empty = tmp_path / "no_reference"; empty.mkdir()
    try:
        g = rl._compare_level("L4", STORED["L4"], empty)
    except Exception:  # noqa: BLE001
        return                                     # raised: the caller records a fault of the grader or the reference and the batch stops
    assert not (g.get("outcome") == "crashed" and g.get("check") in ("output", "output columns", "execution", "no code")), g


# ---- any error while comparing is attributed by testing the grader on the reference's own files ----------------------------------
@needs
def test_the_grader_accepts_the_reference_presented_as_an_output():
    assert rl._grader_passes_reference("L4", TG / "L4" / "targets")


@needs
@pytest.mark.parametrize("case", ["wrong_column_name", "time_zone_text", "time_zone_dtype"])
def test_a_badly_formed_l4_output_is_an_unsuccessful_submission(case, tmp_path):
    from llm_pipeline.stage2_codegen import ab_spec
    for f in rl.OUTPUT_FILES["L4"]:
        shutil.copy(STORED["L4"] / f, tmp_path / f)
    d = pd.read_csv(tmp_path / "monthly.csv")
    if case == "wrong_column_name": d = d.rename(columns={"month": "date"})
    elif case == "time_zone_text": d["month"] = pd.to_datetime(d["month"]).dt.tz_localize("UTC").astype(str)
    else: d["month"] = pd.to_datetime(d["month"]).dt.tz_localize("UTC")
    d.to_csv(tmp_path / "monthly.csv", index=False)
    g = rl.compare_level("L4", tmp_path, TG / "L4" / "targets")
    assert g["outcome"] == "crashed" and g["check"] in ("output", "output columns"), g
    assert ab_spec.repair_message("frozen2_a", g)


@needs
def test_missing_factor_numbers_in_l3_are_an_unsuccessful_submission(tmp_path):
    for f in rl.OUTPUT_FILES["L3"]:
        shutil.copy(STORED["L3"] / f, tmp_path / f)
    d = pd.read_parquet(tmp_path / "gammas.parquet"); d["factor"] = d["factor"].astype(float); d.loc[d.index[::7], "factor"] = float("nan")
    d.to_parquet(tmp_path / "gammas.parquet", index=False)
    g = rl.compare_level("L3", tmp_path, TG / "L3" / "targets")
    assert g["outcome"] in ("crashed", "ran_but_wrong") and g.get("check") != "grading", g


@needs
def test_a_fault_of_the_grader_itself_still_stops_the_batch(monkeypatch):
    def broken(*a, **k): raise RuntimeError("grader bug")
    monkeypatch.setattr(rl, "_compare_level", broken); monkeypatch.setattr(rl, "_REFERENCE_OK", {})
    g = rl.compare_level("L4", STORED["L4"], TG / "L4" / "targets")
    assert (g["outcome"], g["check"]) == ("crashed", "grading")
