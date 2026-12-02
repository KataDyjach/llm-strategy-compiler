"""How many settings a search changes from one trial to the next (optimisation stage, trials 9 to 64).

For every complete search in results/stage3/feedback_live_journaled_20261128 (Sharpe-only Claude, TPE, random search) and
every continuation trial with a valid configuration, counts the settings that differ from
  (a) the best configuration found so far in that search (highest score, earliest trial on ties), and
  (b) the configuration of the previous trial.
Reports, by portfolio and method, the mean count and the shares of trials with 0, 1, 2 and 3 or more changed settings.
A portfolio has nine (tangency) or ten (spread) settings. No model call.
Writes data/_build/stage3_all_six_20261201/settings_changed.json.
Run from the project root:  python3 tools/stage3_settings_changed_2026_12_01.py
"""
import json
import pathlib
import statistics
from collections import Counter, defaultdict

ROOT = pathlib.Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "results/stage3/feedback_live_journaled_20261128"
OUT = ROOT / "data/_build/stage3_all_six_20261201/settings_changed.json"
FILES = {"scalar.json": "Sharpe-only Claude", "tpe_llm_start.json": "TPE", "tpe_random_start.json": "TPE",
         "random_llm_start.json": "random search", "random.json": "random search"}


def score_of(row):
    for key in ("score_millionths", "objective_millionths", "millionths"):
        if row.get(key) is not None:
            return row[key]
    return None


def differing(a, b):
    return sum(a[k] != b[k] for k in a)


counts = defaultdict(lambda: {"best": [], "previous": []})
used = defaultdict(set)
keys_seen = None
for folder in sorted(ARCHIVE.glob("rep_*/*/*")):
    if not (folder / "result.json").is_file():
        continue
    portfolio, opening, rep = folder.name, folder.parent.name, folder.parent.parent.name
    for name, method in FILES.items():
        path = folder / name
        if not path.is_file():
            continue
        rows = json.loads(path.read_text())["rows"]
        keys_seen = keys_seen or sorted(rows[0])
        if len(rows) != 64:
            raise SystemExit(f"{path}: {len(rows)} trials, expected 64")
        best = previous = None
        for number, row in enumerate(rows, start=1):
            config, score = row.get("config"), score_of(row)
            if config is not None and number > 8:
                if best is not None:
                    counts[(portfolio, method)]["best"].append(differing(config, best[1]))
                if previous is not None:
                    counts[(portfolio, method)]["previous"].append(differing(config, previous))
            if config is not None:
                previous = config
                if score is not None and (best is None or score > best[0]):
                    best = (score, config)
        if best is None:
            raise SystemExit(f"{path}: no scored trial; row keys {keys_seen}")
        used[(portfolio, method)].add(f"{rep}/{opening}")


def summary(values):
    c = Counter(min(v, 3) for v in values); n = len(values)
    return {"trials": n, "mean": round(statistics.mean(values), 2), "share_0": round(c[0] / n, 3), "share_1": round(c[1] / n, 3),
            "share_2": round(c[2] / n, 3), "share_3_or_more": round(c[3] / n, 3)}


result = {f"{p}|{m}": {"searches": len(used[(p, m)]), "from_best_so_far": summary(v["best"]), "from_previous_trial": summary(v["previous"])}
          for (p, m), v in sorted(counts.items())}
result["searches_used"] = {f"{p}|{m}": sorted(s) for (p, m), s in sorted(used.items())}
result["row_keys"] = keys_seen
OUT.write_text(json.dumps(result, indent=1))
for k, v in result.items():
    if "|" in k and k != "searches_used" and isinstance(v, dict) and "searches" in v:
        print(k, "| searches", v["searches"]); print("   from best so far :", v["from_best_so_far"]); print("   from previous    :", v["from_previous_trial"])
print("row keys:", keys_seen)
print("searches used (tangency, Sharpe-only Claude):", result["searches_used"]["tangency|Sharpe-only Claude"])
