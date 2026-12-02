"""Regrade every saved stage-two output with the current graders and report the verdicts that change. Reads the saved output files only; no program is executed, no file under results/ is changed.
  L1: every attempt's output/result.parquet (grader_l1.compare against the current L1 target) vs the saved grade.json outcome.
  L2 to L4: every attempt's output folder (run_levels.compare_level against the current level targets) vs the saved grade.json.
  L5: every chain's l4/output/monthly.csv and l3/output/oos_predictions.parquet (grader_levels.grade_l5 with the current band)
      vs the saved chain.json outcome.
The targets are those on disk when the script runs.
Writes data/_build/regrade_2026-11-02_<levels>.md and .json (one report per level set). About 10 to 15 minutes on the project machine (the L1 comparisons dominate).
Run from the project root:  python3 tools/regrade_2026_11_02.py [--levels L1,L2,L3,L4,L5]"""
import argparse
import datetime as dt
import json
import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from llm_pipeline.stage2_codegen import grader_l1, grader_levels  # noqa: E402
from llm_pipeline.stage2_codegen.contract import target_path_name  # noqa: E402
from llm_pipeline.stage2_codegen.levels import level_dir  # noqa: E402
from llm_pipeline.stage2_codegen.run_levels import ReferenceFault, _read_ref, compare_level, attach_chain_weights  # noqa: E402
from llm_pipeline.stage2_codegen.portfolio_weights import INPUT_FILES as WEIGHT_INPUT_FILES, VERSION as WEIGHT_VERSION

RES = ROOT / "results/stage2"


def saved_contract(record: dict, level: str) -> str:
    if level == "L4":
        return record.get("contract_version", "legacy-monthly-and-smoothing")
    if level == "L5":
        return record.get("weight_contract_version", "legacy-monthly-and-smoothing")
    return "unchanged"


def contract_mismatch(record: dict, level: str, legacy: bool) -> bool:
    return level in ("L4", "L5") and not legacy and saved_contract(record, level) != WEIGHT_VERSION


def main() -> None:
    sys.path.insert(0, str(ROOT / "tools"))
    import importlib
    refjob = importlib.import_module("refjob_2026_11_02")        # the OS file lock of the reference jobs
    fh = refjob.hold_lock()
    if fh is None:
        raise SystemExit(f"a reference job holds the lock: {json.dumps(refjob._record())}; the regrade waits")
    try:
        _main_locked()
    finally:
        fh.close()


def _main_locked() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", default="L1,L2,L3,L4,L5")
    ap.add_argument("--legacy-l4-contract", action="store_true",
                    help="Explicitly evaluate historical monthly/smoothing-only outputs; not comparable with weights-v1 grades.")
    a = ap.parse_args()
    levels = a.levels.split(",")
    rows, t0 = [], dt.datetime.now()
    if "L1" in levels:
        for g in sorted((RES / "l1").glob("*/oracle_1/*/row*/run*/attempt*/grade.json")):
            ad = g.parent
            res = ad / "output" / "result.parquet"
            old = json.loads(g.read_text()).get("outcome")
            if not res.exists():
                rows.append({"level": "L1", "attempt": str(ad.relative_to(RES)), "old": old, "new": old, "note": "no result file"}); continue
            row = int(ad.parents[1].name[3:])
            new = grader_l1.compare(res, grader_l1.TG_BY_ORACLE["oracle_1"] / target_path_name(row, "oracle_1"))
            rows.append({"level": "L1", "attempt": str(ad.relative_to(RES)), "old": old, "new": new.get("outcome"),
                         "note": new.get("message") or "; ".join(new.get("failed", []))[:160]})
            print(f"L1 {ad.relative_to(RES)}: {old} -> {new.get('outcome')}", flush=True)
    for lv in ("L2", "L3", "L4"):
        if lv not in levels:
            continue
        for g in sorted((RES / lv.lower()).glob("*/oracle_1/*/run*/attempt*/grade.json")):
            ad = g.parent
            saved = json.loads(g.read_text())
            old = saved.get("outcome")
            new = ({"outcome": "not_evaluated_contract_mismatch", "failed": ["historical output predates the weights requirement"]}
                   if contract_mismatch(saved, lv, a.legacy_l4_contract) else
                   compare_level(lv, ad / "output", level_dir("oracle_1", lv) / "targets", legacy_l4=a.legacy_l4_contract))
            rows.append({"level": lv, "attempt": str(ad.relative_to(RES)), "old": old, "new": new.get("outcome"),
                         "contract_version": new.get("contract_version"),
                         "generation_contract": saved_contract(saved, lv),
                         "note": (new.get("message") or "; ".join(new.get("failed", [])))[:200]})
            print(f"{lv} {ad.relative_to(RES)}: {old} -> {new.get('outcome')}: {rows[-1]['note'][:120]}", flush=True)
    if "L5" in levels:
        band_f = ROOT / "data/stage2_levels/oracle_1/L5_band.json"
        band, why = grader_levels.load_current_band(band_f, level_dir("oracle_1", "L4") / "targets" / "monthly.csv")  # only a band built for the current reference
        for c in sorted((RES / "l5").glob("*/oracle_1/*/run*/chain.json")):
            base = c.parent
            saved = json.loads(c.read_text())
            old = saved.get("outcome")
            if contract_mismatch(saved, "L5", a.legacy_l4_contract):
                rows.append({"level": "L5", "attempt": str(base.relative_to(RES)), "old": old,
                             "new": "not_evaluated_contract_mismatch", "generation_contract": saved_contract(saved, "L5"),
                             "note": "historical chain predates the weights requirement"})
                continue
            mon, oos = base / "l4" / "output" / "monthly.csv", base / "l3" / "output" / "oos_predictions.parquet"
            if not mon.exists():
                rows.append({"level": "L5", "attempt": str(base.relative_to(RES)), "old": old, "new": old, "note": "no monthly.csv"}); continue
            if band is None:
                rows.append({"level": "L5", "attempt": str(base.relative_to(RES)), "old": old, "new": "benchmark_not_ready", "note": why[:200]})
                continue
            try:
                new = grader_levels.grade_l5(pd.read_csv(mon), _read_ref(level_dir("oracle_1", "L4") / "targets" / "monthly.csv"),
                                             pd.read_parquet(oos) if oos.exists() else None, band)
                new["financial_outcome"] = new["outcome"]
                if not a.legacy_l4_contract:
                    own_inputs = [base / ("l2" if f == "prepared_panel.parquet" else "l3") / "output" / f for f in WEIGHT_INPUT_FILES]
                    new = attach_chain_weights(new, base / "l4/output", level_dir("oracle_1", "L4") / "targets", own_inputs)
            except ReferenceFault as e:                      # the reference side, apart from the program's failures
                new = {"outcome": "benchmark_fault", "failed": [str(e)]}
            except Exception as e:  # noqa: BLE001
                new = {"outcome": "crashed", "failed": [f"grading raised {type(e).__name__}: {e}"]}
            rows.append({"level": "L5", "attempt": str(base.relative_to(RES)), "old": old, "new": new.get("outcome"),
                         "weights": new.get("weights"), "legacy_l4_contract": a.legacy_l4_contract,
                         "financial_outcome": new.get("financial_outcome"), "generation_contract": saved_contract(saved, "L5"),
                         "note": "; ".join(new.get("failed", []))[:200]})
            print(f"L5 {base.relative_to(RES)}: {old} -> {new.get('outcome')}", flush=True)
    df = pd.DataFrame(rows)
    if len(df):
        if "generation_contract" not in df:
            df["generation_contract"] = "unchanged"
        df["generation_contract"] = df["generation_contract"].fillna("unchanged")
        df["evaluation_contract"] = "legacy-monthly-and-smoothing" if a.legacy_l4_contract else WEIGHT_VERSION
        rows = df.to_dict(orient="records")
    changed = df[df["old"] != df["new"]] if len(df) else df
    faults = df[df["new"] == "benchmark_fault"] if len(df) else df
    lines = [f"# Regrade with the repaired graders, {dt.date.today()} (GRADERFIX i); grader version: tools/code_edit_2026_11_02e_graderfix.py",
             f"attempts regraded: {len(df)}; verdicts changed: {len(changed)}; benchmark faults (the reference, not the program): {len(faults)}; "
             f"time {(dt.datetime.now() - t0).seconds} s", ""]
    if len(df):
        lines.append(df.groupby(["level", "generation_contract", "evaluation_contract", "old", "new"]).size().rename("n").reset_index().to_string(index=False))
        lines += ["", "## Changed verdicts"] + [f"- {r.level} {r.attempt}: {r.old} -> {r.new}: {r.note}" for r in changed.itertuples()]
    tag = "_".join(levels) + ("_legacy_l4" if a.legacy_l4_contract else "_weights_v1")
    (ROOT / "data/_build" / f"regrade_2026-11-02_{tag}.md").write_text("\n".join(lines) + "\n")
    (ROOT / "data/_build" / f"regrade_2026-11-02_{tag}.json").write_text(json.dumps(rows, indent=1))
    print("\n".join(lines[:4]))


if __name__ == "__main__":
    main()
