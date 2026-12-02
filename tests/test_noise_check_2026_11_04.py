"""The noise validator rejects batches whose months, seeds or keys do not match exactly; it accepts a
complete synthetic batch."""
import importlib.util, json
from pathlib import Path
import numpy as np, pandas as pd, pytest

SPEC = importlib.util.spec_from_file_location("nc", Path(__file__).resolve().parents[1] / "tools" / "noise_seeds_check_2026_11_04b.py")

def load(tmp):
    nc = importlib.util.module_from_spec(SPEC); SPEC.loader.exec_module(nc); nc.R = tmp; return nc

def make(tmp, months=None, noise=57, bad_seed=None):
    months = months or list(pd.period_range("2006-08", "2020-09", freq="M").to_timestamp("M"))
    assert len(months) == 170
    rng = np.random.default_rng(0)
    cfg = {k: 1 for k in ["mode", "oos_months", "observations", "window", "universe", "ice_universe", "hedge", "hedge_used",
           "lag_signals", "n_factors", "burn_in_months", "tc_one_way", "net_sharpe_denominator", "quintile_legs",
           "tangency_weight_scaling", "tangency_target_vol_monthly", "cost_base", "headline_cost_base", "smoothing_exit_rule",
           "n_characteristics", "kp2022_constructions", "window_excess", "vix_excess", "firm_constructions", "spread_to_d2d_version"]}
    base = pd.DataFrame({"month": months, "ls_gross": rng.normal(size=170), "tangency_gross": rng.normal(size=170)})
    keys = pd.DataFrame({"cusip": ["A", "B"], "date": pd.to_datetime(["2010-01-31", "2010-02-28"]), "actual": 0.0, "fitted": 0.0})
    (tmp / "reference_run_full.json").write_text(json.dumps(cfg)); base.to_csv(tmp / "reference_run_full_monthly.csv", index=False)
    keys.to_parquet(tmp / "reference_run_full_oos_fit.parquet")
    for s in [20261015, 1, 2, 3, 4, 5]:
        suf = "" if s == 20261015 else f"_s{s}"
        m = base.copy(); after = m["month"] > "2015-12-31"
        m.loc[after, ["ls_gross", "tangency_gross"]] = rng.normal(size=(int(after.sum()), 2))
        if noise != 57:
            m = m.iloc[: 113 + noise]
        (tmp / f"reference_run_full_noise201512{suf}.json").write_text(json.dumps({**cfg, "noise_seed": bad_seed or s, "noise_after": "2015-12"}))
        m.to_csv(tmp / f"reference_run_full_noise201512{suf}_monthly.csv", index=False)
        keys.to_parquet(tmp / f"reference_run_full_noise201512{suf}_oos_fit.parquet")

def test_complete_batch_passes(tmp_path, capsys):
    make(tmp_path); load(tmp_path).main("original"); assert "VALID (original)" in capsys.readouterr().out

def test_two_noise_months_fail(tmp_path):
    make(tmp_path, noise=2)
    with pytest.raises(SystemExit):
        load(tmp_path).main("original")

def test_wrong_seed_fails(tmp_path):
    make(tmp_path, bad_seed=99)
    with pytest.raises(SystemExit):
        load(tmp_path).main("original")
