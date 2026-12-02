"""Stage B: the space has 1,152 configurations, no burn-in and no package C; a trial
missing search months is not scored; the configuration key is stable; the Deflated Sharpe Ratio falls as
the number of trials grows; PBO is near 0 when one configuration is truly better and near one half when none is; the paired
bootstrap's difference is zero for identical series. No pipeline run, no optuna needed."""
import numpy as np

from llm_pipeline.stage3_bayes_opt import stage_b as sb


def test_space_size_and_key():
    assert sb.n_configs() == 1152
    assert sb.SPACE["n_factors"] == list(range(1, 9)) and sb.SPACE["minobs_package"] == ["A", "B"]
    assert "burn_in" not in sb.SPACE and "burn_in" not in sb.KPP_CONFIG and "--burn-in" not in sb.pipeline_args(sb.KPP_CONFIG)
    assert sb.SEARCH_MONTHS == 77
    assert sb.config_key(sb.KPP_CONFIG) == sb.config_key(dict(reversed(list(sb.KPP_CONFIG.items()))))
    assert all(sb.KPP_CONFIG[k] in v for k, v in sb.SPACE.items())


def test_dsr_falls_with_more_trials():
    rng = np.random.default_rng(1)
    net = rng.normal(0.01, 0.03, 77)
    few = sb.deflated_sharpe(0.3, rng.normal(0.1, 0.1, 10), net)["dsr"]
    many = sb.deflated_sharpe(0.3, rng.normal(0.1, 0.1, 200), net)["dsr"]
    assert 0 <= many < few <= 1


def test_pbo_extremes():
    rng = np.random.default_rng(2)
    noise = rng.normal(0, 0.03, (84, 40))
    assert sb.pbo_cscv(noise)["pbo"] > 0.3
    skill = noise.copy()
    skill[:, 0] += 0.03
    assert sb.pbo_cscv(skill)["pbo"] < 0.05


def test_paired_bootstrap_identical_series():
    rng = np.random.default_rng(3)
    g = rng.normal(0.01, 0.03, 81)
    n = g - 0.001
    r = sb.paired_bootstrap(n, g, n, g, draws=200)
    assert r["difference"] == 0 and r["ci95"] == [0.0, 0.0]


def test_search_runs_and_resumes_with_a_stand_in_pipeline(tmp_path, monkeypatch):
    """The search loop end to end with a stand-in for pipeline.py (a synthetic monthly file per configuration): trials are written to
    the trial record and the SQLite study, a repeated configuration is reused, and a second call resumes the same study."""
    import pytest
    optuna = pytest.importorskip("optuna")
    import pandas as pd
    months = pd.date_range("2005-08-31", "2020-09-30", freq="ME").strftime("%Y-%m-%d")
    monkeypatch.setattr(sb, "OUT", tmp_path)
    monkeypatch.setattr(sb, "LEDGER", tmp_path / "trial_ledger.csv")
    monkeypatch.setattr(sb, "STORAGE", f"sqlite:///{tmp_path / 'optuna_stage_b.db'}")
    monkeypatch.setattr(sb, "preflight", lambda: None)
    monkeypatch.setattr(sb, "ROOT", tmp_path)

    def fake_run(cfg):
        rng = np.random.default_rng(int(sb.config_key(cfg), 16) % 2**32)
        g = rng.normal(0.004 * cfg["n_factors"], 0.02, len(months))
        f = tmp_path / f"run_{sb.config_key(cfg)}.json"
        f.write_text("{}")
        pd.DataFrame({"month": months, "ls_gross": g, "ls_net_19bp_scaled_weights": g - 0.002}).to_csv(
            f.with_name(f.stem + "_monthly.csv"), index=False)
        return f.name

    monkeypatch.setattr(sb, "run_pipeline", fake_run)
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reference_pipeline"))
    sb.search("tpe", 12)
    sb.search("tpe", 15)                       # resumes: 3 more trials
    st = optuna.load_study(study_name="tpe", storage=sb.STORAGE)
    assert len([t for t in st.trials if t.state.name == "COMPLETE"]) == 15
    assert len(sb.ledger_rows()) == 15
    (tmp_path / "results").mkdir()
    kf = fake_run(sb.KPP_CONFIG)
    (tmp_path / "results" / "reference_run_full.json").write_text("{}")
    (tmp_path / kf.replace(".json", "_monthly.csv")).rename(tmp_path / "results" / "reference_run_full_monthly.csv")
    sb.report("tpe")
    rep = __import__("json").loads((tmp_path / "report_tpe.json").read_text())
    assert rep["trials"] == 15 and 0 <= rep["pbo"]["pbo"] <= 1 and 0 <= rep["deflated_sharpe"]["dsr"] <= 1
    assert rep["test_winner_against_kpp"]["months"] == 81


def test_trial_missing_search_months_is_not_scored(tmp_path, monkeypatch):
    """Window guard: a configuration whose first out-of-sample month falls inside the search window (as
    package C's would) returns NaN, is marked failed by Optuna, and is not reused as a score."""
    import pytest
    optuna = pytest.importorskip("optuna")
    import pandas as pd
    monkeypatch.setattr(sb, "OUT", tmp_path)
    monkeypatch.setattr(sb, "LEDGER", tmp_path / "trial_ledger.csv")
    monkeypatch.setattr(sb, "STORAGE", f"sqlite:///{tmp_path / 'optuna_stage_b.db'}")
    monkeypatch.setattr(sb, "preflight", lambda: None)
    monkeypatch.setattr(sb, "ROOT", tmp_path)

    def fake_run(cfg):
        start = "2008-10-31" if cfg["minobs_package"] == "A" else "2006-08-31"
        months = pd.date_range(start, "2020-09-30", freq="ME").strftime("%Y-%m-%d")
        g = np.random.default_rng(int(sb.config_key(cfg), 16) % 2**32).normal(0.01, 0.02, len(months))
        f = tmp_path / f"run_{sb.config_key(cfg)}.json"
        f.write_text("{}")
        pd.DataFrame({"month": months, "ls_gross": g, "ls_net_19bp_scaled_weights": g - 0.002}).to_csv(
            f.with_name(f.stem + "_monthly.csv"), index=False)
        return f.name

    monkeypatch.setattr(sb, "run_pipeline", fake_run)
    sb.search("random", 12)
    rows = sb.ledger_rows()
    a = [r for r in rows if r["minobs_package"] == "A"]
    b = [r for r in rows if r["minobs_package"] == "B"]
    assert a and b
    assert all(r["search_net_sharpe"] == "" and int(r["search_months"]) == 63 for r in a)
    assert all(r["search_net_sharpe"] != "" and int(r["search_months"]) == 77 for r in b)
    st = optuna.load_study(study_name="random", storage=sb.STORAGE)
    assert {t.state.name for t in st.trials if t.params["minobs_package"] == "A"} == {"FAIL"}
