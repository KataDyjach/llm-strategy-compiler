"""Optimisation stage: later-period net Sharpe (January 2014 to August 2020) of the trial-64 selections, all eleven repetitions.

Reads the released later-period results: Claude openings, repetitions 1 to 6
(results/stage3/claude_opening_runs_1_6_heldout/all_six_results.json), Claude openings, repetitions 7 to 11, and random
openings, repetitions 1 to 11 (results/stage3/later_period_by_repetition). No model call and no backtest.
Reports, per portfolio: mean search-period and later-period net Sharpe by opening and method; paired comparisons with the
repetition as unit (the two openings averaged): mean difference, percentile bootstrap interval over repetitions (10,000
resamples), exact Wilcoxon signed-rank test, Holm correction over the two portfolios; the later-period result of the
reference configurations; how many selections are the same configuration.
Writes data/_build/stage3_eleven_20261202/later_report.json and tab_stage3_later_eleven.tex.
Run from the project root:  python3 tools/stage3_later_eleven_2026_12_02.py
"""
import itertools
import json
import pathlib
import statistics as st
from collections import Counter

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
R = ROOT / "results/stage3"
OUT = ROOT / "data/_build/stage3_eleven_20261202"
METHOD = {"random": "random search", "random_llm_start": "random search", "tpe_random_start": "TPE", "tpe_llm_start": "TPE",
          "scalar": "Sharpe-only Claude", "financial": "expanded-feedback Claude"}
METHODS = ("random search", "TPE", "Sharpe-only Claude")
PORTFOLIOS, OPENINGS, REPS = ("spread", "tangency"), ("claude", "random"), tuple(range(1, 12))

rows = {}
def take(path, opening, reps):
    for r in json.loads(path.read_text())["trial_64_results"]:
        if r["replicate"] in reps:
            if r["later_error"] is not None or r["later_net_sharpe"] is None:
                raise SystemExit(f"Selection without a later result: {path} {r['replicate']} {r['strategy']} {r['arm']}")
            key = (r["strategy"], opening, METHOD[r["arm"]], r["replicate"])
            if key in rows:
                raise SystemExit(f"Selection read twice: {key}")
            rows[key] = {"search": r["score_millionths"] / 1e6, "later": r["later_net_sharpe"], "config": json.dumps(r["config"], sort_keys=True)}
take(R / "claude_opening_runs_1_6_heldout/all_six_results.json", "claude", range(1, 7))
take(R / "later_period_by_repetition/llm/trial_64_results_reps_7-8-9-10-11.json", "claude", range(7, 12))
take(R / "later_period_by_repetition/random/trial_64_results_reps_1-2-3-4-5-6-7-8-9-10-11.json", "random", range(1, 12))
for key in itertools.product(PORTFOLIOS, OPENINGS, METHODS, REPS):
    if key not in rows:
        raise SystemExit(f"Missing later result: {key}")

def wilcoxon_exact(d):
    d = [x for x in d if abs(x) > 5e-7]
    order = sorted(range(len(d)), key=lambda i: abs(d[i])); ranks = [0.0] * len(d); i = 0
    while i < len(d):
        j = i
        while j + 1 < len(d) and abs(abs(d[order[j + 1]]) - abs(d[order[i]])) < 5e-7:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    observed = sum(r for r, x in zip(ranks, d) if x > 0); centre = sum(ranks) / 2
    return sum(abs(sum(r for r, s in zip(ranks, signs) if s) - centre) >= abs(observed - centre) - 1e-12
               for signs in itertools.product((0, 1), repeat=len(d))) / 2 ** len(d)

RNG = np.random.default_rng(20261202)
def paired(d):
    a = np.array(d); means = a[RNG.integers(0, len(a), size=(10000, len(a)))].mean(axis=1)
    return {"mean": float(a.mean()), "bootstrap_95": [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))],
            "positive": int((a > 5e-7).sum()), "negative": int((a < -5e-7).sum()), "ties": int((abs(a) <= 5e-7).sum()),
            "wilcoxon_exact_p": wilcoxon_exact(d), "per_repetition": [round(float(x), 6) for x in a]}

report = {"selections_read": len(rows), "cells": {}, "comparisons": {}, "references": {}, "same_configuration": {}}
for pf in PORTFOLIOS:
    for o in OPENINGS:
        for m in METHODS:
            sel = [rows[(pf, o, m, r)] for r in REPS]
            report["cells"][f"{pf}|{o}|{m}"] = {"mean_search": st.mean(x["search"] for x in sel), "mean_later": st.mean(x["later"] for x in sel),
                                                 "median_later": st.median(x["later"] for x in sel), "lowest_later": min(x["later"] for x in sel),
                                                 "highest_later": max(x["later"] for x in sel), "later_above_zero": sum(x["later"] > 0 for x in sel)}
    both = lambda m, r, k: st.mean(rows[(pf, o, m, r)][k] for o in OPENINGS)
    report["cells"][f"{pf}|both openings|all three methods"] = {
        m: {"mean_search": st.mean(both(m, r, "search") for r in REPS), "mean_later": st.mean(both(m, r, "later") for r in REPS)} for m in METHODS}
    report["comparisons"][f"{pf}|Sharpe-only Claude minus TPE, later period"] = paired([both("Sharpe-only Claude", r, "later") - both("TPE", r, "later") for r in REPS])
    report["comparisons"][f"{pf}|Sharpe-only Claude minus random search, later period"] = paired([both("Sharpe-only Claude", r, "later") - both("random search", r, "later") for r in REPS])
    report["comparisons"][f"{pf}|TPE minus random search, later period"] = paired([both("TPE", r, "later") - both("random search", r, "later") for r in REPS])
    for m in METHODS:
        c = Counter(rows[(pf, o, m, r)]["config"] for o in OPENINGS for r in REPS); top, n = c.most_common(1)[0]
        later = next(v["later"] for v in rows.values() if v["config"] == top)
        report["same_configuration"][f"{pf}|{m}"] = {"distinct_configurations": len(c), "most_frequent_selected_by": n, "its_later_net_sharpe": later,
                                                     "its_search_score": next(v["search"] for v in rows.values() if v["config"] == top)}
    all_sel = [rows[(pf, o, m, r)] for o in OPENINGS for m in METHODS for r in REPS]
    report["cells"][f"{pf}|rank correlation of search and later score over the 66 selections"] = float(
        np.corrcoef(np.argsort(np.argsort([x["search"] for x in all_sel])), np.argsort(np.argsort([x["later"] for x in all_sel])))[0, 1])
for name in ("Sharpe-only Claude minus TPE, later period", "Sharpe-only Claude minus random search, later period", "TPE minus random search, later period"):
    ps = sorted((report["comparisons"][f"{pf}|{name}"]["wilcoxon_exact_p"], pf) for pf in PORTFOLIOS)
    report["comparisons"][f"{ps[0][1]}|{name}"]["holm_p"] = min(1.0, 2 * ps[0][0])
    report["comparisons"][f"{ps[1][1]}|{name}"]["holm_p"] = min(1.0, max(2 * ps[0][0], ps[1][0]))
first = json.loads((R / "later_period_by_repetition/random/rep_001_later_report.json").read_text())
for ref in first["references"]:
    net = first["configurations"][ref["key"]]["later_summary"]["net"]
    sharpe = next(v for k, v in net.items() if "sharpe" in k.lower())
    report["references"][f"{ref['strategy']}|{ref['arm']}"] = {"search": ref["score_millionths"] / 1e6, "later": sharpe, "net_keys": sorted(net)}
# Before and after costs, search period against later period, for the references and the two configurations Claude selected most often.
def periods(config):
    out = {}
    for name in ("search_summary", "later_summary"):
        s = config[name]
        out[name.split("_")[0]] = {"gross_mean_annual": s["gross"]["annual_mean"], "gross_sharpe": s["gross"]["sharpe"],
                                   "cost_annual": s["annual_cost_per_dollar"], "net_mean_annual": s["net"]["annual_mean"],
                                   "net_volatility_annual": s["net"]["annual_volatility"], "net_sharpe": s["net"]["sharpe"],
                                   "monthly_turnover": s["mean_monthly_turnover"], "eligible_bonds": s["mean_eligible_bonds"]}
    return out
report["before_and_after_costs"] = {f"{r['strategy']}|{r['arm']}": periods(first["configurations"][r["key"]]) for r in first["references"]}
wanted = {1156500: "spread|configuration selected by 21 of 22 Claude searches", 1421323: "tangency|configuration selected by 8 of 22 Claude searches"}
for path in sorted((R / "later_period_by_repetition").glob("*/rep_*_later_report.json")):
    doc = json.loads(path.read_text())
    for s in doc["selections"]:
        label = wanted.get(s["score_millionths"])
        if s["arm"] == "scalar" and label and label.startswith(s["strategy"]) and label not in report["before_and_after_costs"]:
            report["before_and_after_costs"][label] = periods(doc["configurations"][s["key"]])
    if all(v in report["before_and_after_costs"] for v in wanted.values()):
        break
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "later_report.json").write_text(json.dumps(report, indent=1))

f3 = lambda x: f"{x:.3f}".replace("-", "$-$")
cell = lambda pf, o, m: f3(report["cells"][f"{pf}|{o}|{m}"]["mean_later"])
ref = lambda pf, arm: f3(report["references"][f"{pf}|{arm}"]["later"])
lines = [r"\begin{table}[htb]", r"\centering", r"\small",
         r"\caption{Later-period net Sharpe, January 2014 to August 2020, of the configurations selected at trial~64. Method rows give the mean over the eleven repetitions, by portfolio and by the source of the opening batch (Claude or random). Selections of the same configuration share one return series. Reference rows are single configurations.}",
         r"\label{tab:stage3-later-eleven}", r"\begin{tabular}{lrrrr}", r"\toprule",
         r" & \multicolumn{2}{c}{Spread} & \multicolumn{2}{c}{Tangency} \\", r"Selected by & Claude & Random & Claude & Random \\", r"\midrule"]
for m in METHODS:
    lines.append(f"{m[0].upper() + m[1:]} & {cell('spread', 'claude', m)} & {cell('spread', 'random', m)} & {cell('tangency', 'claude', m)} & {cell('tangency', 'random', m)} \\\\")
lines += [r"\midrule",
          f"Reference, unsmoothed & \\multicolumn{{2}}{{c}}{{{ref('spread', 'reference_unsmoothed')}}} & \\multicolumn{{2}}{{c}}{{{ref('tangency', 'reference_unsmoothed')}}} \\\\",
          f"Reference, smoothing selected & \\multicolumn{{2}}{{c}}{{{ref('spread', 'reference_smoothing_only')}}} & \\multicolumn{{2}}{{c}}{{{ref('tangency', 'reference_smoothing_only')}}} \\\\",
          r"\bottomrule", r"\end{tabular}", r"\end{table}"]
(OUT / "tab_stage3_later_eleven.tex").write_text("\n".join(lines) + "\n")
rd = lambda v: round(v, 4) if isinstance(v, float) else ([round(z, 4) for z in v] if isinstance(v, list) and v and isinstance(v[0], float) else v)
for k, v in report["before_and_after_costs"].items():
    for period, x in v.items():
        print(k, period, {a: round(b, 4) for a, b in x.items()})
for section in ("cells", "comparisons", "references", "same_configuration"):
    for k, v in report[section].items():
        print(k, {a: rd(b) for a, b in v.items() if a not in ("per_repetition", "net_keys")} if isinstance(v, dict) and not any(isinstance(b, dict) for b in v.values()) else (v if not isinstance(v, float) else round(v, 3)))
