"""The truncation check for look-ahead: a diagnostic, never a gate.

A generated L1 module is run again on its inputs cut at a date (every row dated after the cut removed, each file by the date that
row becomes known or later); a module that uses only past information gives the same values for every bond-month up to the cut.
Any difference up to the cut is look-ahead (or a construction that depends on the length of the sample). Selection:
the best attempt of every run that passes with some bond-months differing, and of every run that fails without crashing;
--validate runs it instead on attempts that match the oracle exactly, where it must find nothing, to show the cut itself does not
change correct code. Under Oracle 2, rows 12, 24, 27, 28 and 29 use clip bounds computed over the whole sample (Kelly and Pruitt's
file), so a correct module differs after a cut by construction: they are reported apart ('full-sample by design').
Cut inputs are built once per cut under data/stage2_l1/truncated/<cut>/ and mounted read-only like the normal inputs. Results:
truncation_<cut>.json in the attempt directory and results/stage2/truncation_<model>_<oracle>_<source>_<cut>.csv.
L4 (--level L4): the strategy module rerun on its inputs cut at the date; the four graded monthly series up to the cut must be unchanged;
run on the best attempt of failed L4 runs (--validate: on passing ones).
Run from the project root (Docker running, image stage2-sandbox:2):
    python3 llm_pipeline/stage2_codegen/truncation_check.py --model claude-sonnet-5-5 --oracle oracle_1 --source ledger --validate
    python3 llm_pipeline/stage2_codegen/truncation_check.py --model claude-sonnet-5-5 --oracle oracle_1 --source ledger
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from llm_pipeline.stage2_codegen import grader_l1  # noqa: E402
from llm_pipeline.stage2_codegen.contract import contract_for  # noqa: E402
from llm_pipeline.stage2_codegen.levels import L4_SERIES  # noqa: E402  (the one list, tangency net included)
import hashlib  # noqa: E402
L4_TIMECOL = {"gammas.parquet": "refit_month"}            # every other L4 input is cut by 'date'
NET_SERIES = {"ls_net_19bp_scaled_weights", "ls_turnover_raw_scaled_weights", "tangency_net_19bp_scaled_weights"}


def _sha(p: Path) -> str:
    """The sha256 of a file's content (no cache: the L1 inputs total about 450 MB, the L4 inputs 72 MB; a cache keyed by
    size and mtime missed a same-size rewrite within one mtime tick in the test)."""
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def _cache_fresh(d: Path, files: list, src_dir: Path) -> bool:
    """A cut-input folder is reused only when its manifest holds the sha256 of every current source file."""
    mf = d / "sources.json"
    want = {f: _sha(src_dir / f) for f in files}
    if mf.exists() and json.loads(mf.read_text()) == want and all((d / f).exists() for f in files):
        return True
    for f in files:
        (d / f).unlink(missing_ok=True)
    mf.write_text(json.dumps(want, indent=1))
    return False

TRUNC = ROOT / "data" / "stage2_l1" / "truncated"
RESULTS = ROOT / "results" / "stage2"
FULL_SAMPLE_BY_DESIGN = {"oracle_1": set(), "oracle_2": {12, 24, 27, 28, 29}}
# the column by which each input file's rows are cut: the date a row refers to, which is never later than the date it is known
DATECOL = {"panel.parquet": "date", "link.parquet": "date", "link_o2.parquet": "date", "fisd_issue.parquet": "offering_date",
           "fisd_ratings.parquet": "rating_date", "crsp_monthly.parquet": "MthCalDt", "crsp_monthly_o2.parquet": "MthCalDt",
           "crsp_daily.parquet": "DlyCalDt", "crsp_daily_o2.parquet": "DlyCalDt", "crsp_index_daily.parquet": "dlycaldt",
           "ccm_annual.parquet": "datadate", "ccm_annual_d1.parquet": "datadate", "ccm_quarterly.parquet": "datadate",
           "ccm_quarterly_d1.parquet": "datadate", "ccm_bank.parquet": "datadate", "ccm_bank_d1.parquet": "datadate",
           "fx_monthly.parquet": "datadate", "jkp_items_annual_o2.parquet": "datadate", "jkp_items_quarterly_o2.parquet": "datadate",
           "jkp_stock_o2.parquet": "eom", "oracle_equity.parquet": "date", "oracle_mom6.parquet": "date",
           "oracle_rating.parquet": "date", "oracle_oas.parquet": "date", "oracle_d2d.parquet": "date",
           "oracle_def_term.parquet": "date", "oracle_spread_o2.parquet": "date", "oracle_d2d_o2.parquet": "date"}
UNDATED = {"kp_fixed_debt_o2.parquet"}          # one fixed number per firm (Kelly and Pruitt's): copied whole


def _cut_csv(src: Path, dst: Path, cut: pd.Timestamp) -> None:
    lines = src.read_text(errors="replace").splitlines(keepends=True)
    out = []
    for ln in lines:
        first = ln.split(",")[0].strip()
        if re.fullmatch(r"\d{6}", first):                                   # Fama-French monthly row, YYYYMM
            keep = pd.Timestamp(year=int(first[:4]), month=int(first[4:]), day=1) + pd.offsets.MonthEnd(0) <= cut
        elif re.fullmatch(r"\d{4}", first):                                  # Fama-French annual row: known after December
            keep = pd.Timestamp(year=int(first), month=12, day=31) <= cut
        elif re.fullmatch(r"\d{2}/\d{2}/\d{4}", first):                      # VIX daily row, MM/DD/YYYY
            keep = pd.to_datetime(first, format="%m/%d/%Y") <= cut
        else:
            keep = True                                                      # headers and notes
        if keep:
            out.append(ln)
    dst.write_text("".join(out))


def truncated_inputs(files: list[str], cut: str) -> Path:
    """The input files cut at the month end `cut`, built once under data/stage2_l1/truncated/<cut>/."""
    c = pd.Timestamp(cut) + pd.offsets.MonthEnd(0)
    d = TRUNC / c.strftime("%Y-%m-%d")
    d.mkdir(parents=True, exist_ok=True)
    _cache_fresh(d, files, grader_l1.IN)
    for f in files:
        dst, src = d / f, grader_l1.IN / f
        if dst.exists():
            continue
        if f.endswith(".csv"):
            _cut_csv(src, dst, c)
        elif f in UNDATED:
            dst.write_bytes(src.read_bytes())
        else:
            df = pd.read_parquet(src)
            when = pd.to_datetime(df[DATECOL[f]].astype(str), errors="coerce")
            df[(when <= c) | when.isna() & (f == "fisd_issue.parquet")].to_parquet(dst, index=False)
    return d


def compare_upto(full: Path, cut_run: Path, cut: str) -> dict:
    c = pd.Timestamp(cut) + pd.offsets.MonthEnd(0)
    a, b = (pd.read_parquet(p, columns=["cusip", "date", "value"]) for p in (full, cut_run))
    for x in (a, b):
        x["cusip"] = x["cusip"].astype(str)
        x["date"] = pd.to_datetime(x["date"]) + pd.offsets.MonthEnd(0)
    a, b = a[a["date"] <= c], b[b["date"] <= c]
    m = a.merge(b, on=["cusip", "date"], how="outer", suffixes=("_f", "_c"), indicator=True)
    f, g = m["value_f"].to_numpy(float), m["value_c"].to_numpy(float)
    same = np.isnan(f) & np.isnan(g) & (m["_merge"] == "both").to_numpy()      # a row on one side only differs
    both = ~np.isnan(f) & ~np.isnan(g)
    same[both] = np.abs(g[both] - f[both]) <= 1e-8 + 1e-5 * np.abs(f[both])
    months = m.loc[~same, "date"].dt.strftime("%Y-%m").value_counts().sort_index()
    return {"cut": c.strftime("%Y-%m-%d"), "bond_months_up_to_cut": int(len(m)), "differ_up_to_cut": int((~same).sum()),
            "months_differing": int(len(months)), "first_months_differing": list(months.index[:5])}


def check_attempt(adir: Path, row: int, oracle: str, cut: str) -> dict:
    files = contract_for(oracle)[row][3]
    d = truncated_inputs(files, cut)
    wd = adir / f"truncation_{cut}"
    run = grader_l1.run_in_sandbox(adir / "module.py", [d / f for f in files], wd)
    out = {"row": row, "attempt": adir.name, "run": run}
    if run["exit_code"] != 0 or not (wd / "output" / "result.parquet").exists():
        out["outcome"] = "crashed on the cut inputs"
    else:
        out.update(compare_upto(adir / "output" / "result.parquet", wd / "output" / "result.parquet", cut))
        out["outcome"] = "look-ahead or sample-length dependence" if out["differ_up_to_cut"] else "clean"
        if row in FULL_SAMPLE_BY_DESIGN[oracle] and out["differ_up_to_cut"]:
            out["outcome"] = "full-sample by design (Kelly and Pruitt's clip bounds)"
    (adir / f"truncation_{cut}.json").write_text(json.dumps(out, indent=1, default=str))
    return out




def check_l4_attempt(adir: Path, oracle: str, cut: str) -> dict:
    """L4: the strategy module rerun on its three inputs cut at `cut` (every row of a later month removed:
    the predictions by date, the factor realisations by date, the training factor histories by the month they serve); every
    graded series of monthly.csv (L4_SERIES_CHECKED) up to the cut must be unchanged."""
    from llm_pipeline.stage2_codegen.levels import CONTRACT, level_dir
    c = pd.Timestamp(cut) + pd.offsets.MonthEnd(0)
    src = level_dir(oracle, "L4") / "inputs"
    d = TRUNC / f"L4_{oracle}" / c.strftime("%Y-%m-%d")
    d.mkdir(parents=True, exist_ok=True)
    files = CONTRACT["L4"]["inputs"][oracle]
    _cache_fresh(d, files, src)
    for f in files:
        if not (d / f).exists():
            df = pd.read_parquet(src / f)
            col = L4_TIMECOL.get(f, "date")                    # gammas.parquet is cut by refit_month
            when = pd.to_datetime(df[col].astype(str)) + pd.offsets.MonthEnd(0)
            df[when <= c].to_parquet(d / f, index=False)
    wd = adir / f"truncation_{cut}"
    run = grader_l1.run_in_sandbox(adir / "module.py", [d / f for f in files], wd)
    out = {"level": "L4", "attempt": adir.name, "run": run}
    full, cutf = adir / "output" / "monthly.csv", wd / "output" / "monthly.csv"
    if run["exit_code"] != 0 or not cutf.exists() or not full.exists():
        out["outcome"] = "crashed on the cut inputs"
    else:
        a, b = pd.read_csv(full), pd.read_csv(cutf)
        for x in (a, b):
            x["month"] = pd.to_datetime(x["month"]) + pd.offsets.MonthEnd(0)
        m = a[a["month"] <= c].merge(b[b["month"] <= c], on="month", how="outer", suffixes=("_f", "_c"), indicator=True)
        bad, absent = {}, []
        for s in L4_SERIES:
            if f"{s}_f" not in m or f"{s}_c" not in m:       # an absent series is a failure, never clean
                absent.append(s); continue
            # net return and turnover of the last month before the cut have no trade after them (KPP timing), so
            # those series are compared up to the month before the cut; the gross series up to the cut
            upto = m["month"] < c if s in NET_SERIES else m["month"] <= c
            f, g = m.loc[upto, f"{s}_f"].to_numpy(float), m.loc[upto, f"{s}_c"].to_numpy(float)
            same = ((np.isnan(f) & np.isnan(g)) | (np.abs(g - f) <= 1e-8 + 1e-5 * np.abs(f))) & (m.loc[upto, "_merge"] == "both").to_numpy()
            bad[s] = int((~same).sum())
        out.update({"cut": c.strftime("%Y-%m-%d"), "months_up_to_cut": int(len(m)), "months_differing_by_series": bad, "series_absent": absent})
        out["outcome"] = ("inconclusive: series absent " + ", ".join(absent)) if absent else ("look-ahead or sample-length dependence" if any(bad.values()) else "clean")
    (adir / f"truncation_{cut}.json").write_text(json.dumps(out, indent=1, default=str))
    return out


def select_l4(model: str, oracle: str, source: str, validate: bool) -> list[Path]:
    """LOOKAHEAD (b) at L4: the best attempt of runs that failed without crashing (a passing L4 run matches every month, so it
    has no difference to explain); with validate, the attempts that passed."""
    from llm_pipeline.stage2_codegen.run_l1 import run_score
    picks = []
    for rd in sorted((RESULTS / "l4" / model / oracle / source).glob("run*")):
        s = run_score(rd)
        if not s:
            continue
        best = rd / f"attempt{s['best_attempt']}"
        g = json.loads((best / "grade.json").read_text())
        if g["outcome"] == "crashed" or not (best / "output" / "monthly.csv").exists():
            continue
        if (g["outcome"] == "equivalent") == validate:
            picks.append(best)
    return picks


def select(model: str, oracle: str, source: str, validate: bool) -> list[tuple[int, Path]]:
    """LOOKAHEAD (b): the best attempt of runs passing with differences and of failed runs that did not crash; with validate, the
    attempts that match the oracle exactly."""
    from llm_pipeline.stage2_codegen.run_l1 import run_score
    picks = []
    for rd in sorted((RESULTS / "l1" / model / oracle / source).glob("row*/run*")):
        s = run_score(rd)
        if not s:
            continue
        best = rd / f"attempt{s['best_attempt']}"
        g = json.loads((best / "grade.json").read_text())
        if g["outcome"] == "crashed" or not (best / "output" / "result.parquet").exists():
            continue
        exact = g["outcome"] == "equivalent" and g.get("differ", 1) == 0
        if (validate and exact) or (not validate and not exact):
            picks.append((int(rd.parent.name[3:]), best))
    return picks


def main() -> None:
    ap = argparse.ArgumentParser(description="LOOKAHEAD (b): the truncation check on saved L1 modules (diagnostic).")
    ap.add_argument("--model", required=True)
    ap.add_argument("--oracle", default="oracle_1", choices=["oracle_1", "oracle_2"])
    ap.add_argument("--source", default="ledger", choices=["ledger", "name_only"])
    ap.add_argument("--cut", default="2012-12-31")
    ap.add_argument("--validate", action="store_true", help="run on attempts that match the oracle exactly (must all be clean)")
    ap.add_argument("--limit", type=int, default=0, help="at most this many attempts (0: all)")
    ap.add_argument("--level", default="L1", choices=["L1", "L4"])
    a = ap.parse_args()
    if a.level == "L4":
        for adir in select_l4(a.model, a.oracle, a.source, a.validate)[: a.limit or None]:
            r = check_l4_attempt(adir, a.oracle, a.cut)
            print(f"L4 {adir.parent.name}/{adir.name}: {r['outcome']}  {r.get('months_differing_by_series')}", flush=True)
        return
    picks = select(a.model, a.oracle, a.source, a.validate)
    if a.limit:
        picks = picks[: a.limit]
    rows = []
    for row, adir in picks:
        r = check_attempt(adir, row, a.oracle, a.cut)
        rows.append({"row": row, "attempt": str(adir.relative_to(ROOT)), "outcome": r["outcome"],
                     "differ_up_to_cut": r.get("differ_up_to_cut"), "bond_months_up_to_cut": r.get("bond_months_up_to_cut")})
        print(f"row {row:2d} {adir.parent.name}/{adir.name}: {r['outcome']}  differ {r.get('differ_up_to_cut')}", flush=True)
    out = RESULTS / f"truncation_{a.model}_{a.oracle}_{a.source}_{a.cut}{'_validate' if a.validate else ''}.csv"
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["row", "attempt", "outcome", "differ_up_to_cut", "bond_months_up_to_cut"])
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} attempts checked; {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
