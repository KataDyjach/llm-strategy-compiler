"""C3 at level L1: run one generated module in a Docker container and grade its column against the oracle's.

Sandbox: a fresh container per attempt, no network, the contract's input files mounted read-only one by
one (never the targets, never the oracle's code), memory and time limits. Grade: the result is aligned with the oracle's
column on (cusip, month end); a bond-month DIFFERS when one side is missing and the other is not, or when
|ours - oracle| > 1e-8 + 1e-5 x |oracle| (numpy's default). Pass: at least 99.9 percent of bond-months match; the result at 99 percent and at 127 differing bond-months is reported beside it. Also reported, not gating: coverage, Spearman rank correlation within month (median
over months), the share within tolerance. Outcome classes: crashed, ran_but_wrong, equivalent.
Feedback to the model: the failing check, counts, the first months that differ, the column names and the
size of the deviation; never a bond identifier and never a data value of the oracle.
"""
from __future__ import annotations

import json
import subprocess
import time
import uuid
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
IN = ROOT / "data" / "stage2_l1" / "inputs"
TG = ROOT / "data" / "stage2_l1" / "targets"
TG_BY_ORACLE = {"oracle_1": TG, "oracle_2": ROOT / "data" / "stage2_l1" / "targets_o2"}
IMAGE = "stage2-sandbox:2"       # :1 plus the ipca package, for L3 and L5
RTOL, ATOL = 1e-5, 1e-8          # numpy default
PASS_SHARE = 0.999               # at least 99.9 percent of bond-months match
TIME_LIMIT_S, MEMORY = 1800, "12g"


class SandboxUnavailable(RuntimeError):
    """Docker itself failed (not the generated code): stop the run rather than pay for attempts that cannot be graded."""


MOUNT_NAMES: dict = {}      # file name on disk -> name inside the sandbox; set by the runner for the condition (ab_spec.served_names)


def run_in_sandbox(module: Path, files: list, workdir: Path, in_dir: Path = IN, time_limit: int = TIME_LIMIT_S) -> dict:
    """Run module.py in a fresh container; returns exit status, the last lines of stderr and the run time. files: names under
    in_dir, or absolute paths (each mounted at /inputs/<its name>; the L5 chain's substituted files)."""
    out = workdir / "output"
    out.mkdir(parents=True, exist_ok=True)
    name = f"s2_{uuid.uuid4().hex[:12]}"
    cmd = ["docker", "run", "--rm", "--name", name, "--network", "none", "--memory", MEMORY, "--cpus", "4",
           "-v", f"{module.resolve()}:/work/module.py:ro", "-v", f"{out.resolve()}:/output"]
    for f in files:
        src = Path(f) if Path(f).is_absolute() else in_dir / f
        cmd += ["-v", f"{src.resolve()}:/inputs/{MOUNT_NAMES.get(Path(f).name, Path(f).name)}:ro"]
    cmd += [IMAGE, "python", "/work/module.py"]
    t0 = time.time()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=time_limit)
        rc, err = p.returncode, p.stderr
        if rc in (125, 126, 127) or "Cannot connect to the Docker daemon" in err or "Unable to find image" in err:
            raise SandboxUnavailable(f"the sandbox could not run (docker exit code {rc}): {err.strip()[-300:]}")
    except subprocess.TimeoutExpired:
        subprocess.run(["docker", "kill", name], capture_output=True)
        rc, err = -9, f"time limit of {time_limit} s exceeded"
    # 60 lines, so the module's own frame usually survives for _clean_error (which cuts to 800)
    return {"exit_code": rc, "stderr_tail": "\n".join(err.strip().splitlines()[-60:])[-8000:], "seconds": round(time.time() - t0, 1)}


def _clean_error(stderr_tail: str) -> str:
    """The error for the model: the exception lines only, cut to 800 characters (no data values are printed by our code;
    a traceback can only show what the module itself printed). The module's own last frame (its line in
    module.py) is kept in front of the last lines, which are often inside pandas."""
    import re
    lines = [ln for ln in stderr_tail.splitlines() if ln.strip()]
    own = [i for i, ln in enumerate(lines) if "module.py" in ln]
    keep = lines[-6:]
    if own and own[-1] < len(lines) - 6:
        keep = lines[own[-1]:own[-1] + 2] + ["..."] + keep
    txt = "\n".join(keep)[-800:]
    txt = re.sub(r"\b[0-9A-Z]{8}[0-9]\b", "<id>", txt)              # anything shaped like a CUSIP
    return re.sub(r"-?\d+\.\d{3,}(e[-+]?\d+)?", "<number>", txt)   # long decimals: possible data values


_PANEL_KEYS = []
_PANEL_CUSIPS = []      # every bond of the panel, any month


# WINDOW: the first and last month whose values are graded (the values of the return months August 2003 to September 2020)
WINDOW_FIRST, WINDOW_LAST = pd.Timestamp("2003-07-31"), pd.Timestamp("2020-08-31")


def panel_keys() -> pd.DataFrame:
    """Every panel bond-month dated WINDOW_FIRST to WINDOW_LAST is graded (a bond-month absent from the
    answer file counts as no value); computed once per process."""
    if not _PANEL_KEYS:
        p = pd.read_parquet(IN / "panel.parquet", columns=["cusip", "date"])
        k = pd.DataFrame({"cusip": p["cusip"].astype(str).to_numpy(),
                          "date": (pd.to_datetime(p["date"]) + pd.offsets.MonthEnd(0)).to_numpy()}).drop_duplicates()
        _PANEL_KEYS.append(k[(k["date"] >= WINDOW_FIRST) & (k["date"] <= WINDOW_LAST)].reset_index(drop=True))
        _PANEL_CUSIPS.append(set(k["cusip"]))
    return _PANEL_KEYS[0]


def _to_month_end(s: pd.Series) -> pd.Series:
    """A month period or a timezone-aware date is graded like any other date (not a stop of the grader, not duplicated
    rows)."""
    if isinstance(s.dtype, pd.PeriodDtype):
        s = s.dt.to_timestamp()
    s = pd.to_datetime(s, errors="coerce", utc=False) if not isinstance(s.dtype, pd.DatetimeTZDtype) else s
    if isinstance(s.dtype, pd.DatetimeTZDtype):
        s = s.dt.tz_localize(None)
    return pd.to_datetime(s, errors="coerce") + pd.offsets.MonthEnd(0)


def compare(result_path: Path, target_path: Path, pass_share: float = PASS_SHARE) -> dict:
    tgt = pd.read_parquet(target_path)
    tgt = tgt.assign(cusip=tgt["cusip"].astype(str), date=pd.to_datetime(tgt["date"]) + pd.offsets.MonthEnd(0))
    tgt = panel_keys().merge(tgt[["cusip", "date", "value"]], on=["cusip", "date"], how="left")   # absent = no value
    try:
        res = pd.read_parquet(result_path)
    except Exception as e:  # noqa: BLE001
        return {"outcome": "crashed", "check": "output", "message": f"/output/result.parquet could not be read: {type(e).__name__}"}
    missing = {"cusip", "date", "value"} - set(res.columns)
    if missing:
        return {"outcome": "crashed", "check": "output columns", "message": f"result.parquet lacks columns {sorted(missing)}; "
                f"it has {sorted(map(str, res.columns))[:10]}"}
    res = res[["cusip", "date", "value"]].copy()
    res["cusip"] = res["cusip"].astype(str)
    res["date"] = _to_month_end(res["date"])
    res["value"] = pd.to_numeric(res["value"], errors="coerce").astype("float64")
    dup = int(res.duplicated(["cusip", "date"]).sum())
    if dup:
        return {"outcome": "ran_but_wrong", "check": "unique keys", "message": f"{dup:,} duplicated (cusip, date) rows in the result"}
    # a bond the panel never holds, or a bond-month inside the graded window the panel does not hold, is an invented key;
    # rows outside the window are historical rows and stay ignored
    unknown_bonds = int((~res["cusip"].isin(_PANEL_CUSIPS[0] if _PANEL_CUSIPS else set(tgt["cusip"]))).sum())
    if unknown_bonds:
        return {"outcome": "ran_but_wrong", "check": "unknown keys", "message": f"{unknown_bonds:,} rows of bonds the panel never holds"}
    inw = res[(res["date"] >= WINDOW_FIRST) & (res["date"] <= WINDOW_LAST)]
    unknown_months = int(inw.merge(tgt[["cusip", "date"]], on=["cusip", "date"], how="left", indicator=True)["_merge"].eq("left_only").sum())
    if unknown_months:
        return {"outcome": "ran_but_wrong", "check": "unknown keys", "message": f"{unknown_months:,} bond-months inside the window that the panel does not hold"}
    m = tgt.merge(res, on=["cusip", "date"], how="left", suffixes=("_o", "_g"))
    o, g = m["value_o"].to_numpy(), m["value_g"].to_numpy()
    both = ~np.isnan(o) & ~np.isnan(g)
    only_o = ~np.isnan(o) & np.isnan(g)
    only_g = np.isnan(o) & ~np.isnan(g)
    far = np.zeros(len(m), bool)
    far[both] = np.abs(g[both] - o[both]) > ATOL + RTOL * np.abs(o[both])
    differ = far | only_o | only_g
    n_t = int((~np.isnan(o)).sum())
    n_differ = int(differ.sum())
    m["_differ"] = differ
    months = m.loc[differ, "date"].dt.strftime("%Y-%m").value_counts().sort_index()
    rel = np.abs(g[both & far] - o[both & far]) / np.maximum(np.abs(o[both & far]), ATOL)
    sp = []
    for _, grp in m[both].groupby("date"):
        if len(grp) >= 10:
            sp.append(grp["value_o"].rank().corr(grp["value_g"].rank()))
    report = {
        "bond_months_in_oracle_column": len(m), "oracle_non_missing": n_t, "result_rows": len(res),
        "differ": n_differ, "differ_value": int(far.sum()), "missing_in_result_where_oracle_has_value": int(only_o.sum()),
        "value_in_result_where_oracle_missing": int(only_g.sum()),
        "share_within_tolerance": round(float(1 - n_differ / max(len(m), 1)), 6),
        "coverage_ratio": round(float((~np.isnan(g)).sum() / max(n_t, 1)), 4),
        "median_relative_deviation_where_differ": float(np.median(rel)) if len(rel) else 0.0,
        "spearman_within_month_median": round(float(np.nanmedian(sp)), 4) if sp else None,
        "first_months_differing": list(months.index[:5]), "months_differing": int(len(months)),   # grade.json only; the model is sent the first
    }
    max_differ = int(np.floor((1 - pass_share) * len(m)))
    report["max_differ"] = max_differ
    report["passes_at_99"] = n_differ <= int(np.floor(0.01 * len(m)))
    report["passes_at_127"] = n_differ <= 127
    report["outcome"] = "equivalent" if n_differ <= max_differ else "ran_but_wrong"
    report["check"] = "values" if report["outcome"] != "equivalent" else None
    return report


FEEDBACK_SENTENCE = ("Change the rule in your program so that it follows the specification for every bond and every month. Do not add "
                     "lines that treat particular months, dates or bonds differently just to match the reference.")
FEEDBACK_FLAG = ("If the specification does not tell you how to remove the reported difference, write TEXT GAP and name what is "
                 "missing, then give your corrected program.")
TEXT_GAP = "TEXT GAP"


def feedback(grade: dict) -> str:
    """The grader's report to the model: no bond identifier, no oracle value; the first differing month only,
    then the specification sentence and the TEXT GAP flag (after a crash the flag only)."""
    if grade["outcome"] == "crashed":
        return (f"Your code did not produce a valid result. Check: {grade.get('check')}. {grade.get('message', '')}".strip()
                + " Return the complete corrected code. " + FEEDBACK_FLAG)
    if grade.get("check") == "unique keys":
        return f"Your result is not valid: {grade['message']}. {FEEDBACK_SENTENCE} {FEEDBACK_FLAG}"
    return (f"Your result does not match the reference. Of {grade['bond_months_in_oracle_column']:,} bond-months, "
            f"{grade['differ']:,} differ (at most {grade['max_differ']} may): {grade['differ_value']:,} have a different value "
            f"(median relative deviation {grade['median_relative_deviation_where_differ']:.3g}), "
            f"{grade['missing_in_result_where_oracle_has_value']:,} are missing in yours where the reference has a value, "
            f"{grade['value_in_result_where_oracle_missing']:,} have a value in yours where the reference has none. "
            f"Months with differences: {grade['months_differing']} (the first: "
            f"{grade['first_months_differing'][0] if grade['first_months_differing'] else 'none'}). "
            f"Median rank correlation within a month: {grade['spearman_within_month_median'] if grade['spearman_within_month_median'] is not None else 'not available'}. Re-read the specification "
            f"(definition, window, units, sample; the value is dated at the bond-month itself) and return the complete corrected code. "
            f"{FEEDBACK_SENTENCE} {FEEDBACK_FLAG}")


def grade_module(module: Path, row: int, files: list[str], workdir: Path, oracle: str = "oracle_1") -> dict:
    run = run_in_sandbox(module, files, workdir)
    from llm_pipeline.stage2_codegen.contract import target_path_name
    if run["exit_code"] != 0:
        g = {"outcome": "crashed", "check": "execution", "message": _clean_error(run["stderr_tail"])}
    else:
        g = compare(workdir / "output" / "result.parquet", TG_BY_ORACLE[oracle] / target_path_name(row, oracle))
    g["oracle"] = oracle
    g["run"] = run
    (workdir / "grade.json").write_text(json.dumps(g, indent=1, default=str))
    return g


def cross_grade(workdir: Path, row: int, other: str) -> dict | None:
    """Cross-grading (diagnostic): the module's existing output against the OTHER oracle's target; no rerun, never fed back to
    the model and never counted in a pass rate. Returns None when there is no output or no target."""
    from llm_pipeline.stage2_codegen.contract import target_path_name
    res, tgt = workdir / "output" / "result.parquet", TG_BY_ORACLE[other] / target_path_name(row, other)
    if not (res.exists() and tgt.exists()):
        return None
    g = {**compare(res, tgt), "oracle": other, "diagnostic_only": True}
    (workdir / "grade_other.json").write_text(json.dumps(g, indent=1, default=str))
    return g
