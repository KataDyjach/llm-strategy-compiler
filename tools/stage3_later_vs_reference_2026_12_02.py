"""Check of the stage-three evaluator against the reference pipeline, month by month.

Compares the monthly returns of the unsmoothed five-factor reference configuration, as computed by the stage-three
evaluator (results/stage3/later_period_by_repetition/random/rep_001_later_report.json; search period and later period),
with the monthly returns of the reference pipeline itself (results/reference_run_full_monthly.csv): gross returns of both
portfolios and net returns with the cost charged on bond positions. Reports the largest absolute difference, the
correlation and the Sharpe ratios from each source, per period. No model call.
Writes data/_build/stage3_eleven_20261202/later_vs_reference.json.
Run from the project root:  python3 tools/stage3_later_vs_reference_2026_12_02.py
"""
import csv
import json
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
ref = {r["month"][:7]: r for r in csv.DictReader((ROOT / "results/reference_run_full_monthly.csv").open())}
rep = json.loads((ROOT / "results/stage3/later_period_by_repetition/random/rep_001_later_report.json").read_text())
PAIRS = {"spread": {"gross": "ls_gross", "net": "ls_net_19bp"}, "tangency": {"gross": "tangency_gross", "net": "tangency_net_19bp"}}
sharpe = lambda x: float(np.sqrt(12) * x.mean() / x.std(ddof=1))
out = {}
for r in rep["references"]:
    if r["arm"] != "reference_unsmoothed":
        continue
    c = rep["configurations"][r["key"]]
    for period, rows in (("search period", c["search_rows"]), ("later period", c["rows"])):
        for kind, column in PAIRS[r["strategy"]].items():
            months = [x["month"] for x in rows if x["month"] in ref and ref[x["month"]][column] != ""]
            a = np.array([x[kind] for x in rows if x["month"] in months]); b = np.array([float(ref[m][column]) for m in months])
            out[f"{r['strategy']}|{period}|{kind}"] = {
                "months_compared": len(months), "months_of_the_evaluator": len(rows), "largest_absolute_difference": float(abs(a - b).max()),
                "correlation": float(np.corrcoef(a, b)[0, 1]), "sharpe_evaluator": sharpe(a), "sharpe_reference_pipeline": sharpe(b),
                "annual_mean_evaluator": float(12 * a.mean()), "annual_mean_reference_pipeline": float(12 * b.mean())}
(ROOT / "data/_build/stage3_eleven_20261202/later_vs_reference.json").write_text(json.dumps(out, indent=1))
for k, v in out.items():
    print(k, {a: (round(b, 6) if isinstance(b, float) else b) for a, b in v.items()})
