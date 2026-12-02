"""Builds Appendix B (supplementary results of the optimisation stage) for eleven repetitions from the saved reports.

Reads data/_build/stage3_eleven_20261202/report.json and later_report.json, data/_build/stage3_all_six_20261201/
settings_changed.json, tangency_surface.json and all_eleven_summary.json. Stops if a report is missing.
Writes output/pdf/dissertation_stage3_2026-12-01/source/app_stage3_details_eleven.tex and makes main.tex read it
(a copy of main.tex as it was is kept in data/_build/ch4_backup_20261202/).
Run from the project root:  python3 tools/make_app_stage3_eleven_2026_12_02.py
"""
import json
import pathlib
import shutil

ROOT = pathlib.Path(__file__).resolve().parents[1]
B = ROOT / "data/_build"
SRC = ROOT / "output/pdf/dissertation_stage3_2026-12-01/source"
rep = json.loads((B / "stage3_eleven_20261202/report.json").read_text())
later = json.loads((B / "stage3_eleven_20261202/later_report.json").read_text())
changed = json.loads((B / "stage3_all_six_20261201/settings_changed.json").read_text())
surface = json.loads((B / "stage3_all_six_20261201/tangency_surface.json").read_text())
eleven = json.loads((B / "stage3_all_six_20261201/all_eleven_summary.json").read_text())
f3 = lambda x: f"{x:.3f}".replace("-", "$-$")
pc = lambda x: f"{100 * x:.1f}"
M = ("random search", "TPE", "Sharpe-only Claude", "expanded-feedback Claude")
out = [r"% Appendix B for eleven repetitions. Built by tools/make_app_stage3_eleven_2026_12_02.py; rebuild, do not edit numbers.",
       r"\chapter{Supplementary results for the optimisation stage}", "", r"\label{app:stage3-details}", "",
       r"\section{Result of every search}", "",
       r"Tables~\ref{tab:b-spread} and~\ref{tab:b-tangency} give the best search-period net Sharpe found by trial~64 in each of the "
       r"156 searches. Expanded feedback was collected in repetitions 1 to 6.", ""]
for pf in ("spread", "tangency"):
    out += [r"\begin{table}[htb]", r"\centering", r"\footnotesize",
            rf"\caption{{{pf.capitalize()} portfolio. Best search-period net Sharpe by trial~64 in every search, by repetition, opening source and method.}}",
            rf"\label{{tab:b-{pf}}}", r"\begin{tabular}{rrrrrrrrr}", r"\toprule",
            r" & \multicolumn{4}{c}{Claude opening} & \multicolumn{4}{c}{Random opening} \\", r"\cmidrule(lr){2-5}\cmidrule(l){6-9}",
            r"Repetition & Random & TPE & Claude & Expanded & Random & TPE & Claude & Expanded \\", r"\midrule"]
    for r in range(11):
        cells = []
        for o in ("claude", "random"):
            for m in M:
                v = rep["per_search"][f"{pf}|{o}|{m}"]
                cells.append(f3(v[r]) if r < len(v) else "")
        out.append(f"{r + 1} & " + " & ".join(cells) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]

def comparison_table(label, caption, source, rows):
    t = [r"\begin{table}[htb]", r"\centering", r"\small", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
         r"\begin{tabular}{p{0.34\linewidth}lrrrr}", r"\toprule", r"Comparison & Portfolio & Mean & 95\% interval & Higher / lower & $p$ \\", r"\midrule"]
    for text, key in rows:
        for pf in ("spread", "tangency"):
            x = source[f"{pf}|{key}"]
            t.append(f"{text if pf == 'spread' else ''} & {pf.capitalize()} & {f3(x['mean'])} & {f3(x['bootstrap_95'][0])} to {f3(x['bootstrap_95'][1])} & "
                     f"{x['positive']} / {x['negative']} & {x['holm_p']:.3f} \\\\")
    return t + [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]

out += [r"\section{Further comparisons on the search period}", "",
        r"Table~\ref{tab:b-further} adds the comparison of TPE with random search and the effect of the opening source on the final "
        r"score of each method. Intervals and tests are computed as in Table~\ref{tab:stage3-contrasts-eleven}.", ""]
out += comparison_table("tab:b-further", "Further paired comparisons of the best net Sharpe by trial~64 over the eleven repetitions.", rep["comparisons"],
                        (("TPE minus random search", "TPE minus random search, trial 64"),
                         ("Claude opening minus random opening, Sharpe-only Claude", "Claude opening minus random opening, Sharpe-only Claude at trial 64"),
                         ("Claude opening minus random opening, TPE", "Claude opening minus random opening, TPE at trial 64")))
out += [r"\begin{table}[htb]", r"\centering", r"\small",
        r"\caption{Expanded feedback against Sharpe-only feedback in repetitions 1 to 6. Each pair consists of the two Claude searches that continue the same opening.}",
        r"\label{tab:b-feedback}", r"\begin{tabular}{lrrrr}", r"\toprule", r"Portfolio & Pairs & Equal final score & Expanded higher & Expanded lower \\", r"\midrule"]
for pf in ("spread", "tangency"):
    x = rep[f"{pf}|expanded feedback minus Sharpe-only, repetitions 1 to 6"]
    out.append(f"{pf.capitalize()} & {x['pairs']} & {x['ties']} & {x['higher']} & {x['lower']} \\\\")
out += [r"\bottomrule", r"\end{tabular}", r"\end{table}", "",
        r"\begin{table}[htb]", r"\centering", r"\small",
        rf"\caption{{Settings in which a proposal differs from the best configuration that its search had found before it, trials 9 to 64. The summary covers {changed['tangency|TPE']['searches']} of the 22 searches of each method and portfolio, those stored in one archive format.}}",
        r"\label{tab:b-changed}", r"\begin{tabular}{llrrr}", r"\toprule",
        r"Portfolio & Method & Mean number changed & One setting (\%) & Three or more (\%) \\", r"\midrule"]
for pf in ("spread", "tangency"):
    for m in M[:3]:
        x = changed[f"{pf}|{m}"]["from_best_so_far"]
        out.append(f"{pf.capitalize()} & {m[0].upper() + m[1:]} & {x['mean']:.2f} & {pc(x['share_1'])} & {pc(x['share_3_or_more'])} \\\\")
out += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]

b, s = surface["best"], surface["second"]
names = {"cross_sectional_rank": "ranks", "clipped_z_score": "clipped z-scores", "recent_36": "recent 36 months", "half_blend": "equal blend", "full": "full history"}
reach = lambda m, k: sum(eleven["tangency"]["by_opening_and_method"][f"{o} opening|{m}"][k] for o in ("claude", "random"))
out += [r"\section{The two best tangency configurations}", "",
        rf"The two highest-scoring tangency configurations differ in four settings and by {b['net_sharpe'] - s['net_sharpe']:.3f} in net Sharpe "
        rf"(Table~\ref{{tab:b-two}}). The best was reached by {reach('Sharpe-only Claude', 'reached_best_configuration')} Claude searches and "
        rf"{reach('TPE', 'reached_best_configuration')} TPE search, and the second by {reach('Sharpe-only Claude', 'reached_second_best_tangency_1.421323')} "
        rf"Claude searches and {reach('TPE', 'reached_second_best_tangency_1.421323')} TPE searches. They are distinct portfolios, since the correlation "
        rf"between their monthly net returns over the 76 search months is {surface['correlation_of_monthly_net_returns_best_and_second']:.2f}. "
        rf"A paired circular block bootstrap with six-month blocks and 10,000 draws gives a 95\% interval of "
        rf"{f3(surface['bootstrap_difference_best_minus_second']['interval_95'][0])} to {f3(surface['bootstrap_difference_best_minus_second']['interval_95'][1])} "
        r"for the difference between their net Sharpe ratios, which indicates that the search period cannot rank them.", "",
        r"\begin{table}[htb]", r"\centering", r"\small",
        r"\caption{The two highest-scoring tangency configurations on the search period. Returns, cost and volatility are annualised. Both use returns scaled by duration times spread, an expanding estimation window, a restricted alpha and the sample covariance over the full history.}",
        r"\label{tab:b-two}", r"\begin{tabular}{lrr}", r"\toprule", r" & Best & Second \\", r"\midrule",
        f"Characteristics & {names[b['config']['characteristics']]} & {names[s['config']['characteristics']]} \\\\",
        f"Number of factors & {b['config']['factors']} & {s['config']['factors']} \\\\",
        f"Factor means & {names[b['config']['factor_mean']]} & {names[s['config']['factor_mean']]} \\\\",
        f"Smoothing & {b['config']['smoothing']} & {s['config']['smoothing']} \\\\", r"\midrule",
        f"Gross return (\\%) & {pc(b['gross_mean_annual'])} & {pc(s['gross_mean_annual'])} \\\\",
        f"Trading cost (\\%) & {pc(b['cost_annual'])} & {pc(s['cost_annual'])} \\\\",
        f"Net return (\\%) & {pc(b['net_mean_annual'])} & {pc(s['net_mean_annual'])} \\\\",
        f"Net volatility (\\%) & {pc(b['net_volatility_annual'])} & {pc(s['net_volatility_annual'])} \\\\",
        f"Net Sharpe & {b['net_sharpe']:.3f} & {s['net_sharpe']:.3f} \\\\", r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
for k in ("return_scaling", "fit_history", "pricing_alpha", "covariance_estimator", "covariance_history"):
    if b["config"][k] != s["config"][k]:
        raise SystemExit(f"The two configurations differ in {k}; the caption of the table would be wrong.")

later_table = comparison_table("tab:stage3-later-contrasts", "Paired comparisons of the later-period net Sharpe of the configurations selected at trial~64, over the eleven repetitions. Claude denotes Sharpe-only Claude. Intervals and tests are computed as in Table~\\ref{tab:stage3-contrasts-eleven}.", later["comparisons"],
                        (("Claude minus TPE", "Sharpe-only Claude minus TPE, later period"),
                         ("Claude minus random search", "Sharpe-only Claude minus random search, later period"),
                         ("TPE minus random search", "TPE minus random search, later period")))
cost_table = [r"\begin{table}[htb]", r"\centering", r"\small",
        r"\caption{Search period and later period before and after costs. Gross return and trading cost are annualised and in per cent of capital. The spread configuration of the first row was selected by 21 of the 22 Sharpe-only Claude searches.}",
        r"\label{tab:stage3-costs}", r"\begin{tabular}{p{0.33\linewidth}lrrrr}", r"\toprule",
        r"Configuration & Period & Gross Sharpe & Gross return & Trading cost & Net Sharpe \\", r"\midrule"]
for text, key in (("Spread, selected by Claude", "spread|configuration selected by 21 of 22 Claude searches"), ("Spread, reference", "spread|reference_unsmoothed"),
                  ("Tangency, reference unsmoothed", "tangency|reference_unsmoothed"), ("Tangency, reference with smoothing", "tangency|reference_smoothing_only")):
    for period in ("search", "later"):
        x = later["before_and_after_costs"][key][period]
        cost_table.append(f"{text if period == 'search' else ''} & {period.capitalize()} & {x['gross_sharpe']:.2f} & {pc(x['gross_mean_annual'])} & {pc(x['cost_annual'])} & {f3(x['net_sharpe'])} \\\\")
cost_table += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
(SRC / "tab_stage3_later_contrasts_eleven.tex").write_text("\n".join(later_table))
(SRC / "tab_stage3_costs_eleven.tex").write_text("\n".join(cost_table))
(SRC / "app_stage3_details_eleven.tex").write_text("\n".join(out))
main = (SRC / "main.tex").read_text()
if main.count(r"\input{app_stage3_details}") == 1:
    (B / "ch4_backup_20261202").mkdir(parents=True, exist_ok=True)
    shutil.copy2(SRC / "main.tex", B / "ch4_backup_20261202/main_before_stage3_eleven.tex")
    (SRC / "main.tex").write_text(main.replace(r"\input{app_stage3_details}", r"\input{app_stage3_details_eleven}"))
    print("main.tex now reads app_stage3_details_eleven")
else:
    print("main.tex does not read Appendix B (supplementary material)")
print("Appendix B written:", len(out), "lines")
