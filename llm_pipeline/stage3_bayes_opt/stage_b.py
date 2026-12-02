"""Stage B: the search for better oracle settings over a discrete space (Optuna, with an SQLite storage and dashboard).

What it does
  search   one Optuna study, TPE or random, run trial by trial. A trial is one monthly-refit run of Oracle 1 (pipeline.py) with one
           configuration of the 7 settings below. Its score is the spread portfolio's net Sharpe ratio on scaled weights over the
           search months, August 2007 to December 2013 (KPP's definition: mean of the net return over the standard deviation of the
           gross return, times sqrt(12); reference_pipeline/utils.py annualised_net_sharpe). TPE runs one trial at a time
           (n_jobs 1). A configuration already run is not run again: its score is read from the trial record, and the trial still
           counts.
  report   for a finished study: the winner (best search score), its Deflated Sharpe Ratio with every trial counted (Bailey and
           Lopez de Prado 2014), the Probability of Backtest Overfitting on the search months (Bailey, Borwein, Lopez de Prado and
           Zhu; combinatorially symmetric cross-validation, 14 blocks), and the one look at the test months, January 2014 to
           September 2020: the winner against KPP's configuration month by month (a circular block bootstrap of the difference of
           the two net Sharpe ratios, after Ledoit and Wolf 2008; their studentised version is not implemented).
  Every trial is written to results/stage_b/trial_ledger.csv. When the TPE and the random study run side by side and reach
  the same configuration, one waits for the other (a lock file per configuration) and reuses its result. The studies live in results/stage_b/optuna_stage_b.db (SQLite): a
  stopped study resumes where it stopped. Inspect or draw the figures with:
      pip install optuna-dashboard
      optuna-dashboard sqlite:///results/stage_b/optuna_stage_b.db

The space (1,152 configurations): K 1 to 8; DtS floor
0.25 or 0.085; return scaling dts, volatility or unscaled; VaR estimator second_lowest, quantile or var_95; minimum-observation
package A or B (C dropped: its first out-of-sample month falls inside the search window); universe kpp_index (KPP's index rules)
or all; momentum minimum 5 or 3. The burn-in is not searched: pipeline.py trains on every month before t, so the
burn-in only moves the first out-of-sample month. Not searched: the tangency covariance, the lag of
signals, the month-begin return, the timing of accounting data, the cost base.
Search window: package A's first out-of-sample month is August 2007 (results/
reference_run_full_pkgA_monthly.csv), package B's August 2006, so every configuration has all 77 search months. A trial whose
monthly file lacks any of the 77 months is not scored: it returns NaN (Optuna records it as failed) and is not reused.

Before the first trial (the pipeline needs them): pipeline.py with --n-factors 1 to 8; the package A characteristic files
(see PREFLIGHT below).

Run from the project root, in the project's conda environment (optuna 4.9.0 in environment.yml). Each study takes about 100 x 10
minutes; give it a log file:
    nohup caffeinate -i python3 -m llm_pipeline.stage3_bayes_opt.stage_b search --sampler tpe --n-trials 100 > results/stage_b/tpe.log 2>&1 &
    nohup caffeinate -i python3 -m llm_pipeline.stage3_bayes_opt.stage_b search --sampler random --n-trials 100 > results/stage_b/random.log 2>&1 &
    python3 -m llm_pipeline.stage3_bayes_opt.stage_b report --sampler tpe
    stop: pkill -f stage3_bayes_opt.stage_b; pkill -f reference_pipeline/pipeline.py
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "stage_b"
LEDGER = OUT / "trial_ledger.csv"
STORAGE = f"sqlite:///{OUT / 'optuna_stage_b.db'}"
SEARCH = ("2007-08-31", "2013-12-31")             # 77 months
SEARCH_MONTHS = len(pd.date_range(SEARCH[0], SEARCH[1], freq="ME"))     # 77; a trial must have every one of them
TEST = ("2014-01-31", "2020-09-30")               # 81 months
SEED = 2026
SPACE = {
    "n_factors": [1, 2, 3, 4, 5, 6, 7, 8],
    "dts_floor": [0.25, 0.085],
    "return_scaling": ["dts", "volatility", "unscaled"],
    "var_estimator": ["second_lowest", "quantile", "var_95"],
    "minobs_package": ["A", "B"],                          # C left out: its first out-of-sample month falls in the search window
    "universe": ["kpp_index", "all"],
    "momentum_min": [5, 3],
}                                                          # the burn-in is not searched; pipeline.py keeps --burn-in 36
KPP_CONFIG = {"n_factors": 5, "dts_floor": 0.25, "return_scaling": "dts", "var_estimator": "second_lowest", "minobs_package": "B",
              "universe": "kpp_index", "momentum_min": 5}
PREFLIGHT = {"A": ["data/monthly_window_chars_pkgA.parquet", "data/vix_beta_pkgA.parquet"]}
LEDGER_COLS = ["study", "trial", "config_key", *SPACE, "search_net_sharpe", "search_months", "results_file", "reused", "seconds",
               "time"]


def n_configs() -> int:
    return math.prod(len(v) for v in SPACE.values())


def config_key(cfg: dict) -> str:
    return hashlib.sha1(json.dumps({k: cfg[k] for k in SPACE}, sort_keys=True).encode()).hexdigest()[:12]


def pipeline_args(cfg: dict) -> list[str]:
    return ["--n-factors", str(cfg["n_factors"]), "--dts-floor", str(cfg["dts_floor"]), "--return-scaling", cfg["return_scaling"],
            "--var-estimator", cfg["var_estimator"], "--minobs-package", cfg["minobs_package"], "--universe", cfg["universe"],
            "--momentum-min", str(cfg["momentum_min"])]


def window_net_sharpe(monthly: pd.DataFrame, window: tuple[str, str]) -> float:
    """KPP's net Sharpe ratio (mean of the net return / sd of the gross return x sqrt(12)) on the scaled-weight cost base, over
    the months of the window."""
    sys.path.insert(0, str(ROOT / "reference_pipeline"))
    from utils import annualised_net_sharpe
    m = monthly[(monthly["month"] >= window[0]) & (monthly["month"] <= window[1])]
    return float(annualised_net_sharpe(m["ls_net_19bp_scaled_weights"].to_numpy(float), m["ls_gross"].to_numpy(float)))


def window_months(monthly: pd.DataFrame, window: tuple[str, str]) -> int:
    """How many months of the window have both series (the WINDOWS guard: a trial needs all SEARCH_MONTHS)."""
    m = monthly[(monthly["month"] >= window[0]) & (monthly["month"] <= window[1])]
    return int((m["ls_net_19bp_scaled_weights"].notna() & m["ls_gross"].notna()).sum())


def read_monthly(results_file: str) -> pd.DataFrame:
    p = ROOT / results_file
    m = pd.read_csv(p.with_name(p.stem + "_monthly.csv"))
    m["month"] = pd.to_datetime(m["month"]).dt.strftime("%Y-%m-%d")
    return m


def ledger_rows() -> list[dict]:
    if not LEDGER.exists():
        return []
    with LEDGER.open() as f:
        return list(csv.DictReader(f))


def ledger_add(row: dict) -> None:
    new = not LEDGER.exists()
    with LEDGER.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=LEDGER_COLS)
        if new:
            w.writeheader()
        w.writerow(row)


def run_pipeline(cfg: dict) -> str:
    cmd = [sys.executable, str(ROOT / "reference_pipeline" / "pipeline.py"), *pipeline_args(cfg)]
    log = OUT / "runs" / f"{config_key(cfg)}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w") as fh:
        p = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=ROOT, stdin=subprocess.DEVNULL)
    text = log.read_text(errors="replace")
    m = re.search(r"Results written: (\S+\.json)", text)
    if p.returncode != 0 or not m:
        raise RuntimeError(f"pipeline failed for {cfg} (log {log.relative_to(ROOT)})")
    return str(Path(m.group(1)).resolve().relative_to(ROOT))


def preflight() -> None:
    missing = [f for fs in PREFLIGHT.values() for f in fs if not (ROOT / f).exists()]
    if missing:
        raise SystemExit("missing characteristic files of a minimum-observation package: " + ", ".join(missing) + ". Build them "
                         "with MINOBS_PACKAGE=<A or C> and the window builders (reference_pipeline/build_monthly_chars.py, "
                         "build_vix_beta.py) first.")
    help_text = subprocess.run([sys.executable, str(ROOT / "reference_pipeline" / "pipeline.py"), "--help"], capture_output=True,
                               text=True, cwd=ROOT).stdout
    if not re.search(r"--n-factors \{1,2,3,4,5,6,7,8\}", help_text):
        raise SystemExit("pipeline.py does not accept --n-factors 1 to 8")


def search(sampler_name: str, n_trials: int) -> None:
    import optuna
    OUT.mkdir(parents=True, exist_ok=True)
    preflight()
    if sampler_name == "tpe":
        sampler = optuna.samplers.TPESampler(seed=SEED, n_startup_trials=10, multivariate=True, constant_liar=False)
    else:
        sampler = optuna.samplers.RandomSampler(seed=SEED)
    study = optuna.create_study(study_name=sampler_name, storage=STORAGE, sampler=sampler, direction="maximize",
                                load_if_exists=True)
    study.set_user_attr("optuna_version", optuna.__version__)
    study.set_user_attr("sampler", {"name": sampler_name, "seed": SEED, "n_startup_trials": 10 if sampler_name == "tpe" else None,
                                    "multivariate": True if sampler_name == "tpe" else None,
                                    "constant_liar": False if sampler_name == "tpe" else None, "n_jobs": 1})
    study.set_user_attr("search_window", list(SEARCH))
    study.set_user_attr("space_size", n_configs())
    done = {r["config_key"]: r for r in ledger_rows() if r["search_net_sharpe"] not in ("", None)}
    incomplete = {r["config_key"] for r in ledger_rows() if r.get("search_months") not in ("", None)
                  and int(float(r["search_months"])) != SEARCH_MONTHS}

    def objective(trial):
        cfg = {k: trial.suggest_categorical(k, v) for k, v in SPACE.items()}
        key, t0 = config_key(cfg), time.time()
        if key in incomplete:                             # WINDOWS guard: a configuration known to miss search months
            print(f"trial {trial.number}: {cfg} -> NOT SCORED (known to miss search months)", flush=True)
            return float("nan")
        lock = OUT / "locks" / f"{key}.lock"
        lock.parent.mkdir(parents=True, exist_ok=True)
        while key not in done and lock.exists():          # the other study is running this configuration: wait for it
            time.sleep(30)
            done.update({r["config_key"]: r for r in ledger_rows() if r["search_net_sharpe"] not in ("", None)})
        if key in done:
            score, rf, reused = float(done[key]["search_net_sharpe"]), done[key]["results_file"], True
            n_m = int(float(done[key].get("search_months") or SEARCH_MONTHS))
        else:
            lock.write_text(sampler_name)
            try:
                rf = run_pipeline(cfg)
                mon = read_monthly(rf)
                n_m, reused = window_months(mon, SEARCH), False
                score = window_net_sharpe(mon, SEARCH) if n_m == SEARCH_MONTHS else float("nan")
            finally:
                lock.unlink(missing_ok=True)
        row = {"study": sampler_name, "trial": trial.number, "config_key": key, **cfg,
               "search_net_sharpe": score if n_m == SEARCH_MONTHS else "", "search_months": n_m,
               "results_file": rf, "reused": reused, "seconds": round(time.time() - t0, 1), "time": time.strftime("%Y-%m-%d %H:%M:%S")}
        ledger_add(row)
        trial.set_user_attr("config_key", key)
        trial.set_user_attr("results_file", rf)
        trial.set_user_attr("search_months", n_m)
        if n_m != SEARCH_MONTHS:                          # WINDOWS guard: not scored, not reused
            incomplete.add(key)
            print(f"trial {trial.number}: {cfg} -> NOT SCORED, {n_m} of {SEARCH_MONTHS} search months", flush=True)
            return float("nan")
        done[key] = row
        print(f"trial {trial.number}: {cfg} -> {score:.4f}{' (reused)' if reused else ''}", flush=True)
        return score

    remaining = n_trials - len([t for t in study.trials if t.state.name == "COMPLETE"])
    if remaining > 0:
        # a pipeline run that fails (RuntimeError, its log in results/stage_b/runs/) is recorded by Optuna as a failed
        # trial and the study goes on, so one failing setting does not stop the study
        study.optimize(objective, n_trials=remaining, n_jobs=1, catch=(RuntimeError,))
    print(f"study {sampler_name}: {len(study.trials)} trials; best {study.best_value:.4f} {study.best_params}")


def deflated_sharpe(sr_monthly: float, sr_trials_monthly: np.ndarray, net: np.ndarray) -> dict:
    """Bailey and Lopez de Prado (2014): the probability that the true Sharpe ratio exceeds the best that luck alone would give among
    N trials. Monthly (not annualised) Sharpe ratios; N = the number of trials; the variance across the trials' Sharpe ratios; the
    skewness and kurtosis of the winner's monthly net return."""
    n, t = len(sr_trials_monthly), len(net)
    g = 0.5772156649
    v = float(np.var(sr_trials_monthly, ddof=1)) if n > 1 else 0.0
    sr0 = math.sqrt(v) * ((1 - g) * norm.ppf(1 - 1 / n) + g * norm.ppf(1 - 1 / (n * math.e))) if n > 1 else 0.0
    x = (net - net.mean()) / net.std(ddof=0)
    skew, kurt = float(np.mean(x ** 3)), float(np.mean(x ** 4))
    z = (sr_monthly - sr0) * math.sqrt(t - 1) / math.sqrt(1 - skew * sr_monthly + (kurt - 1) / 4 * sr_monthly ** 2)
    return {"trials": n, "sr_monthly": sr_monthly, "sr0_monthly": sr0, "skew": skew, "kurtosis": kurt, "dsr": float(norm.cdf(z))}


def pbo_cscv(returns: np.ndarray, blocks: int = 14) -> dict:
    """Probability of Backtest Overfitting by combinatorially symmetric cross-validation: returns is months x configurations. For
    each way of choosing half of the blocks as the in-sample half, the configuration with the best in-sample Sharpe ratio is ranked
    on the other half; PBO is the share of splits where it ranks in the bottom half (logit <= 0)."""
    t, n = returns.shape
    edges = np.linspace(0, t, blocks + 1).astype(int)
    parts = [np.arange(edges[i], edges[i + 1]) for i in range(blocks)]
    logits = []
    for ins in itertools.combinations(range(blocks), blocks // 2):
        i_idx = np.concatenate([parts[i] for i in ins])
        o_idx = np.concatenate([parts[i] for i in range(blocks) if i not in ins])
        sr_i = returns[i_idx].mean(0) / returns[i_idx].std(0, ddof=1)
        sr_o = returns[o_idx].mean(0) / returns[o_idx].std(0, ddof=1)
        best = int(np.nanargmax(sr_i))
        w = (np.sum(sr_o < sr_o[best]) + 1) / (n + 1)
        logits.append(math.log(w / (1 - w)))
    lg = np.array(logits)
    return {"blocks": blocks, "splits": len(lg), "configurations": n, "pbo": float(np.mean(lg <= 0)), "logit_median": float(np.median(lg))}


def paired_bootstrap(net_a, gross_a, net_b, gross_b, block: int = 6, draws: int = 10_000, seed: int = SEED) -> dict:
    """The difference of two annualised net Sharpe ratios (KPP's definition) on the same months, and a circular block bootstrap of
    it (block length 6 months), resampling the months jointly so the two series keep their month-by-month pairing."""
    sys.path.insert(0, str(ROOT / "reference_pipeline"))
    from utils import annualised_net_sharpe
    net_a, gross_a, net_b, gross_b = (np.asarray(x, float) for x in (net_a, gross_a, net_b, gross_b))
    t = len(net_a)
    d0 = annualised_net_sharpe(net_a, gross_a) - annualised_net_sharpe(net_b, gross_b)
    rng = np.random.default_rng(seed)
    ds = np.empty(draws)
    for i in range(draws):
        starts = rng.integers(0, t, size=math.ceil(t / block))
        idx = (starts[:, None] + np.arange(block)[None, :]).ravel()[:t] % t
        ds[i] = annualised_net_sharpe(net_a[idx], gross_a[idx]) - annualised_net_sharpe(net_b[idx], gross_b[idx])
    return {"difference": float(d0), "ci95": [float(np.quantile(ds, 0.025)), float(np.quantile(ds, 0.975))],
            "share_of_draws_at_or_below_zero": float(np.mean(ds <= 0)), "block_months": block, "draws": draws, "months": t}


def report(sampler_name: str) -> None:
    rows = [r for r in ledger_rows() if r["study"] == sampler_name and r["search_net_sharpe"] not in ("", None)]
    if not rows:
        raise SystemExit(f"no trials of study {sampler_name!r} in {LEDGER}")
    by_key = {}
    for r in rows:
        by_key.setdefault(r["config_key"], r)
    best = max(by_key.values(), key=lambda r: float(r["search_net_sharpe"]))
    series = {k: read_monthly(r["results_file"]) for k, r in by_key.items()}
    search = {k: m[(m["month"] >= SEARCH[0]) & (m["month"] <= SEARCH[1])].set_index("month") for k, m in series.items()}
    common = sorted(set.intersection(*(set(s.index) for s in search.values())))
    assert len(common) == SEARCH_MONTHS, f"the trials share {len(common)} of the {SEARCH_MONTHS} search months"
    mat = np.column_stack([search[k].loc[common, "ls_net_19bp_scaled_weights"].to_numpy(float) for k in by_key])
    sr_m = np.array([search[k].loc[common, "ls_net_19bp_scaled_weights"].mean() / search[k].loc[common, "ls_gross"].std()
                     for k in by_key])
    kb = best["config_key"]
    net_best = search[kb].loc[common, "ls_net_19bp_scaled_weights"].to_numpy(float)
    sr_best = float(net_best.mean() / search[kb].loc[common, "ls_gross"].std())
    dsr = deflated_sharpe(sr_best, np.repeat(sr_m, [sum(1 for r in rows if r["config_key"] == k) for k in by_key]), net_best)
    pbo = pbo_cscv(mat)
    kpp = read_monthly("results/reference_run_full.json")
    win = series[kb]
    tw = lambda m: m[(m["month"] >= TEST[0]) & (m["month"] <= TEST[1])].set_index("month")  # noqa: E731
    a, b = tw(win), tw(kpp)
    months = sorted(set(a.index) & set(b.index))
    test = paired_bootstrap(a.loc[months, "ls_net_19bp_scaled_weights"], a.loc[months, "ls_gross"],
                            b.loc[months, "ls_net_19bp_scaled_weights"], b.loc[months, "ls_gross"])
    out = {"study": sampler_name, "trials": len(rows), "distinct_configurations": len(by_key), "space_size": n_configs(),
           "search_window": list(SEARCH), "search_months_common": len(common), "test_window": list(TEST),
           "winner": {k: best[k] for k in SPACE}, "winner_search_net_sharpe": float(best["search_net_sharpe"]),
           "winner_results_file": best["results_file"], "deflated_sharpe": dsr, "pbo": pbo,
           "test_winner_against_kpp": test, "kpp_configuration": KPP_CONFIG}
    p = OUT / f"report_{sampler_name}.json"
    p.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage B: the search for better oracle settings.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("search")
    s.add_argument("--sampler", choices=["tpe", "random"], required=True)
    s.add_argument("--n-trials", type=int, default=100)
    r = sub.add_parser("report")
    r.add_argument("--sampler", choices=["tpe", "random"], required=True)
    a = ap.parse_args()
    search(a.sampler, a.n_trials) if a.cmd == "search" else report(a.sampler)


if __name__ == "__main__":
    main()
