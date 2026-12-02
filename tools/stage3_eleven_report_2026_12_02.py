"""Optimisation stage: search-period statistics, tables and the optimisation-curve figure over all eleven repetitions.

Every search is read trial by trial. Repetitions 1 to 6 use the search record named in the 'source' field of
output/pdf/dissertation_stage3_2026-12-01/analysis_evidence/stage3_evidence.json (and must reproduce its checkpoints at
trials 8, 16, 32 and 64); repetitions 7 to 11 use results/stage3/feedback_live_journaled_20261128. No model call.

Writes
  data/_build/stage3_eleven_20261202/report.json                 every number
  data/_build/stage3_eleven_20261202/tab_stage3_search_eleven.tex     result at trial 64 by portfolio, opening and method
  data/_build/stage3_eleven_20261202/tab_stage3_contrasts_eleven.tex  paired comparisons with the repetition as unit
  data/_build/stage3_eleven_20261202/fig_stage3_curves_eleven.pdf     best net Sharpe so far against the trial number
Statistics: the unit is the repetition (the two openings averaged where a comparison covers both); mean difference,
percentile bootstrap interval over repetitions (10,000 resamples), exact Wilcoxon signed-rank test, Holm correction over
the two portfolios within each comparison.
Run from the project root:  python3 tools/stage3_eleven_report_2026_12_02.py
"""
import itertools
import json
import pathlib
import statistics as st

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "output/pdf/dissertation_stage3_2026-12-01/analysis_evidence/stage3_evidence.json"
ARCHIVE = ROOT / "results/stage3/feedback_live_journaled_20261128"
OUT = ROOT / "data/_build/stage3_eleven_20261202"
MAC = ""
FILES = {"claude": {"random search": "random_llm_start.json", "TPE": "tpe_llm_start.json", "Sharpe-only Claude": "scalar.json"},
         "random": {"random search": "random.json", "TPE": "tpe_random_start.json", "Sharpe-only Claude": "scalar.json"}}
EVIDENCE_ARM = {"random": "random search", "tpe": "TPE", "scalar": "Sharpe-only Claude", "financial": "expanded-feedback Claude"}
METHODS = ("random search", "TPE", "Sharpe-only Claude")
PORTFOLIOS, OPENINGS, REPS = ("spread", "tangency"), ("claude", "random"), tuple(range(1, 12))
MAXIMUM = {"spread": 1156500, "tangency": 1424045}
COLOUR = {"random search": "#257de0", "TPE": "#f47230", "Sharpe-only Claude": "#00b894"}   # validated: dataviz palette, slots 1 to 3
STYLE = {"random search": ":", "TPE": "--", "Sharpe-only Claude": "-"}


def curve(rows):
    """Best score so far (millionths) after each of the 64 trials; None until the first scored trial."""
    if len(rows) != 64:
        raise SystemExit(f"A ledger has {len(rows)} trials")
    best, out = None, []
    for row in rows:
        s = row["score_millionths"]
        if s is not None and (best is None or s > best):
            best = s
        out.append(best)
    return out


curves = {}
for r in json.loads(EVIDENCE.read_text())["search_rows"]:
    c = curve(json.loads((ROOT / r["source"][len(MAC):]).read_text())["rows"])
    for k, v in r["checkpoints"].items():
        if abs(c[int(k) - 1] / 1e6 - v) > 5e-7:
            raise SystemExit(f"Ledger and evidence disagree: {r['source']} at trial {k}")
    curves[(r["portfolio"], r["opening"], EVIDENCE_ARM[r["arm"]], r["rep"])] = c
for rep in range(7, 12):
    for opening, folder in (("claude", "llm"), ("random", "random")):
        for pf in PORTFOLIOS:
            for method, name in FILES[opening].items():
                curves[(pf, opening, method, rep)] = curve(json.loads((ARCHIVE / f"rep_{rep:03d}" / folder / pf / name).read_text())["rows"])
for key in itertools.product(PORTFOLIOS, OPENINGS, METHODS, REPS):
    if key not in curves:
        raise SystemExit(f"Missing search: {key}")


def at(pf, opening, method, rep, trial):
    return curves[(pf, opening, method, rep)][trial - 1] / 1e6


def wilcoxon_exact(d):
    d = [x for x in d if abs(x) > 5e-7]
    if not d:
        return None
    order = sorted(range(len(d)), key=lambda i: abs(d[i])); ranks = [0.0] * len(d); i = 0
    while i < len(d):
        j = i
        while j + 1 < len(d) and abs(abs(d[order[j + 1]]) - abs(d[order[i]])) < 5e-7:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    observed = sum(r for r, x in zip(ranks, d) if x > 0); centre = sum(ranks) / 2
    hits = sum(abs(sum(r for r, s in zip(ranks, signs) if s) - centre) >= abs(observed - centre) - 1e-12
               for signs in itertools.product((0, 1), repeat=len(d)))
    return hits / 2 ** len(d)


RNG = np.random.default_rng(20261202)


def paired(d):
    a = np.array(d); means = a[RNG.integers(0, len(a), size=(10000, len(a)))].mean(axis=1)
    return {"repetitions": len(d), "mean": float(a.mean()), "median": float(np.median(a)),
            "bootstrap_95": [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))],
            "positive": int((a > 5e-7).sum()), "negative": int((a < -5e-7).sum()), "ties": int((abs(a) <= 5e-7).sum()),
            "wilcoxon_exact_p": wilcoxon_exact(d), "per_repetition": [round(float(x), 6) for x in a]}


report = {"searches_read": len(curves), "cells": {}, "comparisons": {}}
for pf in PORTFOLIOS:
    for opening in OPENINGS:
        for method in METHODS:
            final = [at(pf, opening, method, r, 64) for r in REPS]
            first = [next(i + 1 for i, v in enumerate(curves[(pf, opening, method, r)]) if v == MAXIMUM[pf])
                     for r in REPS if curves[(pf, opening, method, r)][-1] == MAXIMUM[pf]]
            report["cells"][f"{pf}|{opening}|{method}"] = {
                "mean": st.mean(final), "median": st.median(final), "lowest": min(final), "highest": max(final),
                "reached_best_configuration": len(first), "first_trial_reaching_it": sorted(first),
                "median_first_trial": st.median(first) if first else None,
                "mean_distance_from_best_configuration": MAXIMUM[pf] / 1e6 - st.mean(final),
                "mean_best_so_far_trials_9_to_64": st.mean(st.mean(v / 1e6 for v in curves[(pf, opening, method, r)][8:]) for r in REPS),
                "mean_at_trial": {t: st.mean(at(pf, opening, method, r, t) for r in REPS) for t in (8, 16, 32, 64)}}
    both = lambda m, r, t=64: st.mean(at(pf, o, m, r, t) for o in OPENINGS)
    c = report["comparisons"]
    c[f"{pf}|Sharpe-only Claude minus TPE, trial 64"] = paired([both("Sharpe-only Claude", r) - both("TPE", r) for r in REPS])
    c[f"{pf}|Sharpe-only Claude minus random search, trial 64"] = paired([both("Sharpe-only Claude", r) - both("random search", r) for r in REPS])
    c[f"{pf}|TPE minus random search, trial 64"] = paired([both("TPE", r) - both("random search", r) for r in REPS])
    c[f"{pf}|Claude opening minus random opening, best of the first eight trials"] = paired(
        [at(pf, "claude", "TPE", r, 8) - at(pf, "random", "TPE", r, 8) for r in REPS])
    c[f"{pf}|Claude opening minus random opening, Sharpe-only Claude at trial 64"] = paired(
        [at(pf, "claude", "Sharpe-only Claude", r, 64) - at(pf, "random", "Sharpe-only Claude", r, 64) for r in REPS])
    c[f"{pf}|Claude opening minus random opening, TPE at trial 64"] = paired(
        [at(pf, "claude", "TPE", r, 64) - at(pf, "random", "TPE", r, 64) for r in REPS])
    pairs = [(at(pf, o, "expanded-feedback Claude", r, 64) - at(pf, o, "Sharpe-only Claude", r, 64)) for o in OPENINGS for r in range(1, 7)]
    report[f"{pf}|expanded feedback minus Sharpe-only, repetitions 1 to 6"] = {
        "pairs": len(pairs), "ties": sum(abs(x) <= 5e-7 for x in pairs), "higher": sum(x > 5e-7 for x in pairs), "lower": sum(x < -5e-7 for x in pairs)}
report["per_search"] = {f"{pf}|{o}|{m}": [round(at(pf, o, m, r, 64), 6) for r in (REPS if m != "expanded-feedback Claude" else range(1, 7))]
                        for pf in PORTFOLIOS for o in OPENINGS for m in METHODS + ("expanded-feedback Claude",)}
names = sorted({k.split("|", 1)[1] for k in report["comparisons"]})
for name in names:
    ps = sorted((report["comparisons"][f"{pf}|{name}"]["wilcoxon_exact_p"], pf) for pf in PORTFOLIOS)
    report["comparisons"][f"{ps[0][1]}|{name}"]["holm_p"] = min(1.0, 2 * ps[0][0])
    report["comparisons"][f"{ps[1][1]}|{name}"]["holm_p"] = min(1.0, max(2 * ps[0][0], ps[1][0]))
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "report.json").write_text(json.dumps(report, indent=1))

f3 = lambda x: f"{x:.3f}".replace("-", "$-$")
pv = lambda p: "0.002" if abs(p - 0.002) < 5e-4 else f"{p:.3f}"
lines = [r"\begin{table}[htb]", r"\centering", r"\small",
         r"\caption{Best search-period net Sharpe by trial~64 over the eleven repetitions ($n=11$ searches per row). The last two columns give the searches that reached the best configuration of the search space and, for those, the median trial at which it was first proposed.}",
         r"\label{tab:stage3-search-eleven}", r"\begin{tabular}{lllrrrr}", r"\toprule",
         r"Portfolio & Opening & Method & Median & Range & Reached best & Median trial \\", r"\midrule"]
for pf in PORTFOLIOS:
    for opening in OPENINGS:
        for method in METHODS:
            x = report["cells"][f"{pf}|{opening}|{method}"]
            trial = "" if x["median_first_trial"] is None else f"{x['median_first_trial']:g}"
            lines.append(f"{pf.capitalize()} & {opening.capitalize()} & {method[0].upper() + method[1:]} & {f3(x['median'])} & "
                         f"{f3(x['lowest'])} to {f3(x['highest'])} & {x['reached_best_configuration']} of 11 & {trial} \\\\")
    if pf == "spread":
        lines.append(r"\midrule")
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
(OUT / "tab_stage3_search_eleven.tex").write_text("\n".join(lines) + "\n")

lines = [r"\begin{table}[htb]", r"\centering", r"\small",
         r"\caption{Paired comparisons over the eleven repetitions. The unit is the repetition; comparisons of methods average the two openings. Intervals are 95\% percentile bootstrap intervals for the mean difference. $p$ is the exact Wilcoxon signed-rank test, corrected by the Holm method over the two portfolios.}",
         r"\label{tab:stage3-contrasts-eleven}", r"\begin{tabular}{p{0.27\linewidth}lrrrr}", r"\toprule",
         r"Comparison & Portfolio & Mean & 95\% interval & Higher / lower & $p$ \\", r"\midrule"]
for label, name in (("Claude minus TPE, trial 64", "Sharpe-only Claude minus TPE, trial 64"),
                    ("Claude minus random search, trial 64", "Sharpe-only Claude minus random search, trial 64"),
                    ("Claude opening minus random opening, first eight trials", "Claude opening minus random opening, best of the first eight trials")):
    for pf in PORTFOLIOS:
        x = report["comparisons"][f"{pf}|{name}"]
        lines.append(f"{label if pf == 'spread' else ''} & {pf.capitalize()} & {f3(x['mean'])} & {f3(x['bootstrap_95'][0])} to {f3(x['bootstrap_95'][1])} & "
                     f"{x['positive']} / {x['negative']} & {pv(x['holm_p'])} \\\\")
lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
(OUT / "tab_stage3_contrasts_eleven.tex").write_text("\n".join(lines) + "\n")

plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 9, "axes.linewidth": 0.6})
fig, axes = plt.subplots(2, 2, figsize=(6.3, 5.0), sharex=True, sharey="row")
x = np.arange(1, 65)
for i, pf in enumerate(PORTFOLIOS):
    for j, opening in enumerate(OPENINGS):
        ax = axes[i, j]
        ax.axvline(8.5, color="#9c9c9c", lw=0.6); ax.axhline(MAXIMUM[pf] / 1e6, color="#555555", lw=0.6, ls=(0, (1, 2)))
        for method in METHODS:
            data = np.array([[np.nan if v is None else v / 1e6 for v in curves[(pf, opening, method, r)]] for r in REPS])
            for row in data:
                ax.plot(x, row, color=COLOUR[method], lw=0.5, alpha=0.28, ls="-")
            ax.plot(x, np.nanmedian(data, axis=0), color=COLOUR[method], lw=2.0, ls=STYLE[method], label=method[0].upper() + method[1:])
        ax.set_title(f"{pf.capitalize()} portfolio, {opening.capitalize() if opening == 'claude' else 'random'} opening", fontsize=9)
        ax.set_xlim(1, 64); ax.set_xticks([1, 8, 16, 32, 48, 64]); ax.grid(axis="y", color="#e6e6e6", lw=0.5)
        ax.spines[["top", "right"]].set_visible(False)
        if i == 1:
            ax.set_xlabel("Trial")
        if j == 0:
            ax.set_ylabel("Best net Sharpe so far")
    low = min(v for (p, o, m, r), c in curves.items() if p == pf and m in METHODS for v in c[7:] if v is not None) / 1e6
    axes[i, 0].set_ylim(min(0.0, np.floor(low * 10) / 10), MAXIMUM[pf] / 1e6 + 0.08)
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, handlelength=3.2)
fig.tight_layout(rect=(0, 0.06, 1, 1))
fig.savefig(OUT / "fig_stage3_curves_eleven.pdf"); fig.savefig(OUT / "fig_stage3_curves_eleven.png", dpi=170)
fig, axes = plt.subplots(2, 1, figsize=(6.3, 2.9), sharex=True)
for ax, pf in zip(axes, PORTFOLIOS):
    x = report["comparisons"][f"{pf}|Sharpe-only Claude minus TPE, trial 64"]; d = np.array(x["per_repetition"])
    offsets = np.linspace(-0.22, 0.22, len(d))[np.argsort(np.argsort(d)) % 2 * 5 % len(d)] * 0 + np.where(np.arange(len(d)) % 2, 0.12, -0.12)
    ax.axvline(0, color="#555555", lw=0.7)
    ax.scatter(d, offsets, s=26, color="#257de0", edgecolor="white", linewidth=0.8, zorder=3)
    ax.plot(x["bootstrap_95"], [0.42, 0.42], color="#1a1a1a", lw=1.4); ax.scatter([x["mean"]], [0.42], marker="D", s=30, color="#1a1a1a", zorder=4)
    ax.set_ylim(-0.45, 0.75); ax.set_yticks([]); ax.spines[["top", "right", "left"]].set_visible(False)
    ax.set_ylabel(pf.capitalize(), rotation=0, ha="right", va="center", labelpad=8)
    ax.text(x["bootstrap_95"][1] + 0.015, 0.42, f"mean {x['mean']:+.3f}".replace("-", "\u2212"), va="center", fontsize=8)
axes[1].set_xlabel("Sharpe-only Claude minus TPE, best net Sharpe by trial 64 (average of the two openings)")
axes[0].set_title("TPE higher" + " " * 78 + "Claude higher", fontsize=8, color="#555555")
fig.tight_layout()
fig.savefig(OUT / "fig_stage3_contrasts_eleven.pdf"); fig.savefig(OUT / "fig_stage3_contrasts_eleven.png", dpi=170)
print("searches read:", len(curves))
for k, v in report["cells"].items():
    print(k, {a: (round(b, 4) if isinstance(b, float) else b) for a, b in v.items() if a not in ("mean_at_trial",)})
for k, v in report["comparisons"].items():
    print(k, {a: (round(b, 4) if isinstance(b, float) else ([round(z, 4) for z in b] if a == "bootstrap_95" else b)) for a, b in v.items() if a != "per_repetition"})
for k, v in report.items():
    if "expanded" in k:
        print(k, v)
