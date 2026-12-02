"""C2 plus C3 at levels L2 to L4, and the L5 chain: five runs per task at every level, up to 3 repairs, each run scored on its
best attempt.

generate   one level (L2, L3 or L4): the model reads the level's specification sections and data contract from C1 (the same
           server and tools as L1; the contract through get_data_contract(name='L2'|'L3'|'L4')), writes one program, C3 runs it in
           the sandbox on the ORACLE's output of the level before (data/stage2_levels/<oracle>/<level>/inputs/, made by
           make_level_inputs.py) and grades it against the oracle's output of the same level (grader_levels.py). Feedback as at
           L1 (no bond named, no oracle value quoted); up to 3 repairs; each run scored on its best attempt (score.json).
chain      L5, end to end with generated code only: for run k, the best attempt of run k of every L1 row, then of L2, L3 and L4,
           each fed the GENERATED output of the steps before it. L1 rows built from another characteristic read the generated
           upstream column (levels.CHAIN_SUBST: Mom. 6m for rows 13 and 14, Rating for 14, Distance-to-default for 26, Equity
           market cap. for the accounting rows and row 23), so they run in dependency order (levels.chain_order). The spread and
           duration (rows 6 and 18), the DEF and TERM factors and the equity drift and volatility inside the
           distance to default are not generated characteristics and stay the oracle's. Graded as L4 (grader_levels.grade_l5).
           No API call. Under Oracle 2, rows 2, 3 and 22 come from the Oracle 1 runs.
Every model call is recorded and counted in results/stage2/spend.json with the L1 runs; the budget stop is the same.

Examples (project root; the conda environment with anthropic and mcp; ANTHROPIC_API_KEY set; Docker running; image
stage2-sandbox:2; make_level_inputs.py run for the oracle):
  python3 llm_pipeline/stage2_codegen/run_levels.py generate --level L2 --model claude-sonnet-5-5 --source ledger --runs 5 --budget-usd 20
  python3 llm_pipeline/stage2_codegen/run_levels.py chain --model claude-sonnet-5-5 --source ledger --runs 1 2 3 4 5
"""
from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from llm_pipeline.stage2_codegen import grader_l1, grader_levels  # noqa: E402
from llm_pipeline.stage2_codegen.contract import L1, SERVED_ROWS, contract_for, generated_rows, target_path_name  # noqa: E402
from llm_pipeline.stage2_codegen.levels import (CHAIN_SUBST, CHAR_COLS, CONTRACT, L2_GRADED, L4_SERIES, LEVELS, OUTPUT_FILES, ROWS_SAME,  # noqa: E402
                                                 TIME_LIMIT_S, chain_order, level_dir)

RESULTS = ROOT / "results" / "stage2"
from llm_pipeline.stage2_codegen import ab_spec, pilot_spec

SYSTEM = ("You implement one level of a corporate-bond asset-pricing study as a Python program. Use the tools to read the "
          "specification and the data contract you are given; base every choice on what the tools return. Then reply with the "
          "complete program in one ```python code block and nothing after it. The program runs with no arguments in a sandbox. "
          "Do not print data values. Keep memory use moderate (read only the columns you need). Each attempt allows at most "
          "15 replies, the final reply with the program included, and each reply at most 32,000 tokens. You cannot run code: the "
          "only tools are the ones listed, "
          "which return the specification and the data contract.")   # as run_l1.SYSTEM


# ----------------------------------------------------------------------------------------------------------------- grading
def _read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.suffix == ".csv" else pd.read_parquet(path)


class ReferenceFault(Exception):
    """A reference file (a target, a reference input, the band) is missing or unreadable. Never the
    candidate's fault: compare_level reports outcome benchmark_fault and the batch stops."""


REF_COLS = {"prepared_panel.parquet": ["cusip", "date"], "oos_fit.parquet": ["cusip", "date", "actual", "fitted"],
            "gammas.parquet": ["refit_month", "instrument", "factor", "gamma"], "in_sample_fit.parquet": ["cusip", "date", "actual", "fitted"],
            "in_sample_gammas.parquet": ["instrument", "factor", "gamma"], "factors_oos.parquet": ["date", "f1"],
            "train_factors.parquet": ["date", "position", "f1"], "monthly.csv": ["month", *L4_SERIES],
            "smoothing.csv": ["portfolio", "gamma", "gross_sharpe", "net_sharpe", "turnover"]}   # net_sharpe here is on _scaled_weights (levels.py SMOOTHING_COLS)


def _read_ref(path: Path) -> pd.DataFrame:
    """A reference file: unreadable, empty or without its required columns is a ReferenceFault."""
    rel = path.relative_to(ROOT) if path.is_absolute() and ROOT in path.parents else path
    try:
        df = _read(path)
    except Exception as e:  # noqa: BLE001
        raise ReferenceFault(f"reference file {rel}: {type(e).__name__}: {str(e)[:160]}") from e
    need = [c for c in REF_COLS.get(path.name, []) if c not in df.columns]
    if need or not len(df):
        raise ReferenceFault(f"reference file {rel}: {'empty' if not len(df) else 'lacks columns ' + str(need)}")
    return df


GEN_KEYS = ("model", "source", "served_visible_sha256", "data_contract_sha256", "system_sha256", "gen_code_sha256", "feedback_sha256",
            "max_tool_rounds", "max_tokens", "max_repairs", "temperature", "image")   # what a saved attempt was GENERATED under; the rest is reference or grader


def resume_attempt(adir: Path, now: dict, regrade, feedback_fn) -> tuple[dict, dict] | None:
    """The resume rule for a stored attempt, apart from the model loop so it can be tested without a model.
    Returns (grade, record) for a stored attempt, or None when the attempt does not exist. Raises SystemExit when the
    attempt was generated under other generation settings, or when a regraded attempt's reference or grader changed again.
    A benchmark_fault attempt is regraded from its saved module (regrade(module_path, adir) -> grade); a repeated fault raises."""
    from llm_pipeline.stage2_codegen import run_l1 as r1
    if not (adir / "grade.json").exists():
        return None
    if not (adir / "record.json").exists():          # graded but never recorded (stopped in between): the attempt is made again
        (adir / "grade.json").rename(adir / f"grade_orphan_{dt.datetime.now():%Y%m%d_%H%M%S}.json")
        return None
    g = json.loads((adir / "grade.json").read_text())
    rec = json.loads((adir / "record.json").read_text())
    if g["outcome"] == "benchmark_fault":
        old = rec.get("settings") or {}
        diff = sorted(k for k in GEN_KEYS if old.get(k) != now.get(k))
        if diff:
            raise SystemExit(f"PILOTREUSE: {adir} was generated under other settings ({', '.join(diff)}); move the run aside")
        if not (adir / "module.py").exists():
            raise SystemExit(f"{adir}: a benchmark_fault record without a module; move the attempt aside")
        g = regrade(adir / "module.py", adir)
        if g["outcome"] == "benchmark_fault":
            raise SystemExit(f"BENCHMARK FAULT persists at {adir}: {g.get('message') or g.get('failed')}; repair the reference first")
        rec["outcome"] = g["outcome"]
        rec["regrade_settings"] = now
        rec["regraded"] = dt.datetime.now().isoformat(timespec="seconds")
        messages = rec["messages_after"]
        if (g["outcome"] != "equivalent" and (not messages or messages[-1].get("role") != "user")
                and rec.get("source") not in ab_spec.SOURCES):          # no grader report in a full-specification record
            r1.add_user(messages, feedback_fn(g))
            rec["messages_after"] = messages
        (adir / "record.json").write_text(json.dumps(rec, indent=1, default=str))
    elif rec.get("regrade_settings"):
        diff = sorted(k for k in GEN_KEYS if (rec.get("settings") or {}).get(k) != now.get(k))
        diff += sorted(k for k in now if k not in GEN_KEYS and rec["regrade_settings"].get(k) != now.get(k))
        if diff:
            raise SystemExit(f"PILOTREUSE: {adir} (regraded) was made under other settings ({', '.join(diff)}); move the run aside")
    else:
        r1.check_resume(rec, now, adir)
    return g, rec


_REFERENCE_OK: dict = {}


def _grader_passes_reference(level: str, tg: Path) -> bool:
    """Does the grader accept the reference's own files when they are presented as a program's output? If it does,
    an error raised while comparing a submitted output is the output's fault; if it does not, the grader or the reference is at
    fault. Tested once per level and folder."""
    key = (level, str(tg))
    if key not in _REFERENCE_OK:
        import os, tempfile
        l4 = tg.parent.parent / "L4" / "inputs"
        src = {"L2": {"prepared_panel.parquet": tg / "prepared_panel.parquet"},
               "L3": {"oos_predictions.parquet": l4 / "oos_predictions.parquet", "factors_oos.parquet": l4 / "factors_oos.parquet",
                      "train_factors.parquet": l4 / "train_factors.parquet", "gammas.parquet": tg / "gammas.parquet",
                      "in_sample_fit.parquet": tg / "in_sample_fit.parquet", "in_sample_gammas.parquet": tg / "in_sample_gammas.parquet"},
               "L4": {"monthly.csv": tg / "monthly.csv", "smoothing.csv": tg / "smoothing.csv"}}.get(level, {})
        ok = False
        try:
            with tempfile.TemporaryDirectory() as d:
                for name, path in src.items():
                    os.symlink(path.resolve(), Path(d) / name)
                ok = bool(src) and _compare_level(level, Path(d), tg).get("outcome") == "equivalent"
        except Exception:  # noqa: BLE001
            ok = False
        _REFERENCE_OK[key] = ok
    return _REFERENCE_OK[key]


def compare_level(level: str, out: Path, tg: Path) -> dict:
    """Grade the files a level's program wrote (out) against the oracle's targets (tg). Returns a grade dict with outcome,
    'failed' (the failing checks, counts and sizes only) and share_within_tolerance (the best-attempt score).
    An exception while grading is a controlled result (outcome crashed, check grading), never an
    interruption of the batch; the message names the exception so a reference-side error is visible in the log."""
    try:
        return _compare_level(level, out, tg)
    except ReferenceFault as e:                      # the reference side, by exception type, not by its text
        return {"outcome": "benchmark_fault", "check": "reference", "message": str(e)[:300], "share_within_tolerance": 0.0}
    except Exception as e:  # noqa: BLE001
        if _grader_passes_reference(level, tg):       # the grader works on the reference's own files: the fault is in the submitted output
            detail = f" (missing: {str(e)[:60]})" if isinstance(e, KeyError) else ""
            return {"outcome": "crashed", "check": "output", "message": f"the output files could not be compared: {type(e).__name__}{detail}. "
                    "Check that every file has the columns, the types and the keys the output rule asks for", "share_within_tolerance": 0.0}
        return {"outcome": "crashed", "check": "grading", "message": f"grading raised {type(e).__name__}: {str(e)[:200]}",
                "share_within_tolerance": 0.0}


DATE_COLUMNS = ("date", "month", "refit_month")
TEXT_COLUMNS = ("cusip", "instrument", "portfolio")


def _malformed(ours: dict) -> str | None:
    """The first output column that cannot be read as the output rule asks: a date column holding a value that is not
    a date, or a value column holding text that is not a number. None when every column can be read. Such a value is the program's
    failure (an unsuccessful submission, eligible for error-only repair), not a fault of the grader."""
    for name, df in ours.items():
        for c in df.columns:
            col = df[c]
            try:
                if c in DATE_COLUMNS and getattr(col.dtype, "tz", None) is not None:
                    return f"{name}: the column {c} carries a time zone; write dates without one"
                if c in DATE_COLUMNS:
                    if pd.to_datetime(col, errors="coerce").isna().sum() > col.isna().sum():
                        return f"{name}: the column {c} holds a value that is not a date"
                elif c not in TEXT_COLUMNS and col.dtype == object:
                    if pd.to_numeric(col, errors="coerce").isna().sum() > col.isna().sum():
                        return f"{name}: the column {c} holds a value that is not a number"
            except Exception:  # noqa: BLE001
                return f"{name}: the column {c} cannot be read as a {'date' if c in DATE_COLUMNS else 'number'}"
    return None


def _compare_level(level: str, out: Path, tg: Path) -> dict:
    try:
        ours = {f: _read(out / f) for f in OUTPUT_FILES[level]}
    except Exception as e:  # noqa: BLE001
        return {"outcome": "crashed", "check": "output", "message": f"an output file is missing or unreadable: {type(e).__name__}: "
                f"{str(e).replace(str(out), '/output')[:200]}", "share_within_tolerance": 0.0}   # the folder first, then the cut
    bad = _malformed(ours)
    if bad:
        return {"outcome": "crashed", "check": "output", "message": bad, "share_within_tolerance": 0.0}
    if level == "L2":
        p = ours["prepared_panel.parquet"]
        need = {"cusip", "date", *L2_GRADED} - set(p.columns)
        if need:
            return {"outcome": "crashed", "check": "output columns", "message": f"prepared_panel.parquet lacks {sorted(need)}",
                    "share_within_tolerance": 0.0}
        g = grader_levels.grade_l2(p[["cusip", "date", *L2_GRADED]], _read_ref(tg / "prepared_panel.parquet"))
        n = max(g.get("rows_reference", 1), 1)
        g["share_within_tolerance"] = (min(g.get("share_by_column", {0: 0.0}).values())
                                       * max(0.0, 1 - (g.get("missing_rows", 0) + g.get("extra_rows", 0)) / n))
    elif level == "L3":
        p = ours["oos_predictions.parquet"]
        need = {"cusip", "date", "actual", "fitted", "expected", "r_exc", "scale_den"} - set(p.columns)
        need |= {f"gammas.parquet: {c}" for c in {"refit_month", "instrument", "factor", "gamma"} - set(ours["gammas.parquet"].columns)}
        if need:                                     # validate before reading a column (else a KeyError 'factor')
            return {"outcome": "crashed", "check": "output columns", "message": f"missing columns {sorted(need)}",
                    "share_within_tolerance": 0.0}
        # the two files L4 reads in the chain
        _k = int(pd.to_numeric(ours["gammas.parquet"]["factor"], errors="coerce").max()) if len(ours["gammas.parquet"]) else 0
        _fc = {"date", *[f"f{i}" for i in range(1, _k + 1)]}
        need |= {f"factors_oos.parquet: {c}" for c in _fc - set(ours["factors_oos.parquet"].columns)}
        need |= {f"train_factors.parquet: {c}" for c in (_fc | {"position"}) - set(ours["train_factors.parquet"].columns)}
        if need:
            return {"outcome": "crashed", "check": "output columns", "message": f"missing columns {sorted(need)}",
                    "share_within_tolerance": 0.0}
        g = grader_levels.grade_l3(p, _read_ref(tg / "oos_fit.parquet"), ours["gammas.parquet"], _read_ref(tg / "gammas.parquet"),
                                   panel=_read_ref(tg.parent / "inputs" / "prepared_panel.parquet"),   # for KPP Table IV's statistics
                                   in_sample=ours["in_sample_fit.parquet"], in_sample_ref=_read_ref(tg / "in_sample_fit.parquet"),
                                   in_sample_gammas=ours["in_sample_gammas.parquet"],
                                   in_sample_gammas_ref=_read_ref(tg / "in_sample_gammas.parquet"),
                                   factors=ours["factors_oos.parquet"], train=ours["train_factors.parquet"],   # factor realisations and training histories
                                   factors_ref=_read_ref(tg.parent.parent / "L4" / "inputs" / "factors_oos.parquet"),
                                   train_ref=_read_ref(tg.parent.parent / "L4" / "inputs" / "train_factors.parquet"))
        g["share_within_tolerance"] = g["fitted_share_matching"]
    else:
        g = grader_levels.grade_l4(ours["monthly.csv"], _read_ref(tg / "monthly.csv"), ours["smoothing.csv"], _read_ref(tg / "smoothing.csv"))
        g["share_within_tolerance"] = min(g["share_by_series"].values()) if g["share_by_series"] else 0.0
    g["check"] = "values" if g["outcome"] not in ("equivalent", "benchmark_fault") else g.get("check")
    return g


def grade_level(level: str, oracle: str, module: Path, workdir: Path) -> dict:
    d = level_dir(oracle, level)
    run = grader_l1.run_in_sandbox(module, CONTRACT[level]["inputs"][oracle], workdir, in_dir=d / "inputs",
                                   time_limit=TIME_LIMIT_S[level])
    if run["exit_code"] != 0:
        g = {"outcome": "crashed", "check": "execution", "message": grader_l1._clean_error(run["stderr_tail"]),
             "share_within_tolerance": 0.0}
    else:
        g = compare_level(level, workdir / "output", d / "targets")
    g.update({"level": level, "oracle": oracle, "run": run})
    (workdir / "grade.json").write_text(json.dumps(g, indent=1, default=str))
    return g


def feedback(g: dict) -> str:
    """The grader's report to the model: checks, counts and sizes; no bond identifier, no oracle value; then the
    specification sentence and the TEXT GAP flag (after a crash the flag only)."""
    from llm_pipeline.stage2_codegen.grader_l1 import FEEDBACK_FLAG, FEEDBACK_SENTENCE
    if g["outcome"] == "crashed":
        return (f"Your code did not produce a valid result. Check: {g.get('check')}. {g.get('message', '')}".strip()
                + " " + FEEDBACK_FLAG)
    return ("Your result does not match the reference: " + "; ".join(g.get("failed", [])) + ". Re-read the specification (timing, "
            "lags, filters, sample, units, definitions) and return the complete corrected code. " + FEEDBACK_SENTENCE + " " + FEEDBACK_FLAG)


# -------------------------------------------------------------------------------------------------------------- generation
async def one_task(session, client, args, run: int, tools_for_api, budget: float) -> dict:
    from llm_pipeline.stage2_codegen import run_l1 as r1
    c = CONTRACT[args.level]
    base = RESULTS / args.level.lower() / args.model / args.oracle / args.source / f"run{run}"
    secs = (f" Read the specification sections {', '.join(c['sections'])} with get_strategy_section, and"
            if args.source in ("ledger", *pilot_spec.SOURCES) else " Read")
    messages = [{"role": "user", "content": f"Implement level {args.level} of the study: {c['title']}.{secs} the data contract "
                                            f"with get_data_contract(name='{args.level}'); pass oracle='{args.oracle}' to every "
                                            f"tool."}]
    if args.source in ab_spec.SOURCES:
        messages = [{"role": "user", "content": ab_spec.OPENING}]
    for attempt in range(args.max_repairs + 1):
        adir = base / f"attempt{attempt}"
        stored = resume_attempt(adir, r1.settings(args), lambda m, d: grade_level(args.level, args.oracle, m, d), feedback)   # resume
        if stored is not None:
            g, rec = stored
            messages = rec["messages_after"]
            if g["outcome"] == "equivalent":
                return {"run": run, "final": "equivalent", "attempts": attempt + 1, "score": r1.run_score(base)}
            if args.source in ab_spec.SOURCES and not rec.get("repair_sent"):       # no repair was due, the run ended here
                return {"run": run, "final": "failed", "attempts": attempt + 1, "score": r1.run_score(base)}
            continue
        adir.mkdir(parents=True, exist_ok=True)
        calls, usd, tool_log, text = [], 0.0, [], ""
        for _round in range(r1.MAX_TOOL_ROUNDS):
            if r1.spend_read() + r1.WORST_CALL_USD[args.model] > budget:
                return {"run": run, "final": "budget_stop", "attempts": attempt}
            extra = {} if args.temperature is None else {"temperature": args.temperature}
            extra.update(ab_spec.thinking_for(args.source))          # reasoning summaries for the frozen conditions
            resp = await r1.create_with_retry(client, model=args.model, max_tokens=r1.MAX_TOKENS, **extra,
                                                system=[{"type": "text", "text": ab_spec.system_for(args.source) if args.source in ab_spec.SOURCES else SYSTEM, "cache_control": {"type": "ephemeral"}}],
                                                tools=tools_for_api, messages=r1.with_history_cache(messages))
            cu = r1.cost(args.model, resp.usage)
            usd += cu
            r1.spend_add(cu)
            calls.append({"id": resp.id, "model": resp.model, "usage": resp.usage.model_dump(), "usd": round(cu, 6),
                          "stop_reason": resp.stop_reason})
            messages.append({"role": "assistant", "content": [b.model_dump(exclude_none=True) for b in resp.content]})
            if resp.stop_reason != "tool_use" and not any(b.type == "tool_use" for b in resp.content):   # a tool_use block makes it a tool round
                text = "".join(b.text for b in resp.content if b.type == "text")
                break
            results = []
            for b in resp.content:
                if b.type == "tool_use":
                    tool_log.append({"tool": b.name, "input": b.input})
                    try:
                        r = await session.call_tool(b.name, b.input)
                        out = "\n".join(getattr(x, "text", "") for x in r.content)
                        err = bool(getattr(r, "is_error", None) or getattr(r, "isError", False))
                    except Exception as e:  # noqa: BLE001
                        out, err = f"tool error: {type(e).__name__}: {e}", True
                    results.append({"type": "tool_result", "tool_use_id": b.id, "content": out[:60000], "is_error": err})
            messages.append({"role": "user", "content": results})
        code = r1.extract_code(text)
        record = {"model": args.model, "oracle": args.oracle, "source": args.source, "level": args.level, "run": run,
                  "attempt": attempt, "temperature": args.temperature, "calls": calls, "usd": round(usd, 6),
                  "tool_calls": tool_log, "time": dt.datetime.now().isoformat(timespec="seconds"), "settings": r1.settings(args)}
        if code is None:
            g = {"outcome": "crashed", "check": "no code", "message": "the reply contained no ```python code block",
                 "share_within_tolerance": 0.0}
            (adir / "grade.json").write_text(json.dumps(g, indent=1))
        else:
            (adir / "module.py").write_text(code)
            try:                                                  # a grading error is a crash
                g = grade_level(args.level, args.oracle, adir / "module.py", adir)
            except Exception as e:  # noqa: BLE001
                g = {"outcome": "crashed", "check": "grading", "message": f"the result could not be graded: {type(e).__name__}: {e}",
                     "share_within_tolerance": 0.0}
                (adir / "grade.json").write_text(json.dumps(g, indent=1, default=str))
        if g["outcome"] == "benchmark_fault":                # the reference is at fault; stop the batch
            (adir / "record.json").write_text(json.dumps({**record, "outcome": "benchmark_fault", "messages_after": messages,
                                                          "text_gap": grader_l1.TEXT_GAP in (text or "")}, indent=1, default=str))
            raise SystemExit(f"BENCHMARK FAULT at {args.level} run {run} attempt {attempt}: {g.get('message') or g.get('failed')}; "
                             "the batch stops; no pass or fail is recorded for the model")
        if g["outcome"] != "equivalent" and args.source not in ab_spec.SOURCES:
            r1.add_user(messages, feedback(g))
        # error-only repair (frozen conditions): a program that stopped gets its own error message; one that ran gets nothing
        repair = (ab_spec.repair_message(args.source, g)
                  if attempt < args.max_repairs and ab_spec.reply_can_be_followed(messages) else None)
        if repair:
            r1.add_user(messages, repair)
        record["repair_sent"] = bool(repair)
        record["outcome"] = g["outcome"]
        record["text_gap"] = grader_l1.TEXT_GAP in (text or "")      # the model flagged a gap in the text
        record["messages_after"] = messages
        (adir / "record.json").write_text(json.dumps(record, indent=1, default=str))
        print(f"  {args.level} {args.source} run {run} attempt {attempt}: {g['outcome']:<14} share "
              f"{g.get('share_within_tolerance', 0):.4f}  ${usd:.3f}  total ${r1.spend_read():.2f}", flush=True)
        if g["outcome"] == "equivalent":
            return {"run": run, "final": "equivalent", "attempts": attempt + 1, "score": r1.run_score(base)}
        if args.source in ab_spec.SOURCES and not repair:                           # no repair is due: the run ends with this attempt
            return {"run": run, "final": "failed", "attempts": attempt + 1, "score": r1.run_score(base)}
    return {"run": run, "final": "failed", "attempts": args.max_repairs + 1, "score": r1.run_score(base)}


async def generate_async(args) -> None:
    if args.source in pilot_spec.SOURCES and (args.oracle != "oracle_1" or args.level != "L2" or args.max_repairs != 0):
        raise SystemExit("Pilot scope is Oracle 1 L2 with --max-repairs 0.")
    import anthropic
    from llm_pipeline.stage2_codegen import run_l1 as r1
    if not (level_dir(args.oracle, args.level) / "inputs").exists():
        raise SystemExit(f"no inputs for {args.oracle} {args.level}: run make_level_inputs.py --oracle {args.oracle} first")
    env = {**os.environ, "STAGE2_SOURCE": args.source, "STAGE2_ORACLE": args.oracle, "STAGE2_TASK": args.level}   # SHARED i: the level itself
    client = anthropic.AsyncAnthropic(timeout=1800.0)   # MAXTOKENS: an explicit timeout lets the SDK send long replies
    if args.source in ab_spec.SOURCES:
        ab_spec.validate_generation(args)
        connection = r1.full_connection(args, args.level)
    else:
        connection = r1.spec_connection(env, r1.SERVER)
    async with connection as (session, tools_for_api):
        summary = []
        for run in range(getattr(args, "first_run", 1), args.runs + 1):       # --first-run
            res = await one_task(session, client, args, run, tools_for_api, args.budget_usd)
            summary.append(res)
            if res["final"] == "budget_stop":
                print(f"BUDGET STOP at ${r1.spend_read():.2f} (limit ${args.budget_usd})")
                break
    out = RESULTS / args.level.lower() / args.model / args.oracle / args.source / f"summary_{dt.datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(json.dumps(summary, indent=1))
    print(f"done: {sum(s['final'] == 'equivalent' for s in summary)} of {len(summary)} runs equivalent; {out.relative_to(ROOT)}")


# -------------------------------------------------------------------------------------------------------------------- L5
def best_module(level_base: Path) -> Path | None:
    """The module of the run's best attempt, or None when the run wrote no module."""
    from llm_pipeline.stage2_codegen.run_l1 import run_score
    s = run_score(level_base) if level_base.exists() else {}
    if not s:
        return None
    m = level_base / f"attempt{s['best_attempt']}" / "module.py"
    return m if m.exists() else None


def l1_run_dir(model: str, oracle: str, source: str, row: int, run: int) -> Path:
    d = RESULTS / "l1" / model / oracle / source / f"row{row:02d}" / f"run{run}"
    if oracle == "oracle_2" and row in ROWS_SAME and not d.exists():
        d = RESULTS / "l1" / model / "oracle_1" / source / f"row{row:02d}" / f"run{run}"
    return d


def _keys(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["cusip"] = df["cusip"].astype(str)
    df["date"] = pd.to_datetime(df["date"]) + pd.offsets.MonthEnd(0)
    return df


def substituted_file(oracle: str, fname: str, generated: dict[int, Path], dest: Path) -> Path:
    """An oracle_* input of L1 with the columns of CHAIN_SUBST replaced by the generated rows' values, on the oracle file's keys
    (a bond-month the generated row leaves out becomes missing)."""
    # The file keeps the L1 file's own dates and column types (oracle_mom6.parquet is dated on the first day of the month, the
    # others at month ends), the convention the module was written against at L1; only the merge keys are normalised to month
    # ends.
    import pyarrow as pa
    import pyarrow.parquet as pq
    table = pq.read_table(grader_l1.IN / fname)
    orig = table.to_pandas()
    keys = _keys(orig[["cusip", "date"]])
    for col, src in CHAIN_SUBST[oracle][fname].items():
        row = int(str(src).split(":")[-1])
        g = _keys(pd.read_parquet(generated[row], columns=["cusip", "date", "value"])).drop_duplicates(["cusip", "date"])
        m = keys.merge(g, on=["cusip", "date"], how="left")["value"].to_numpy(float)
        orig[col] = norm.cdf(-m) if str(src).startswith("ncdf:") else m
    dest.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pandas(orig, schema=table.schema, preserve_index=False), dest)
    return dest


def chain_one(model: str, oracle: str, source: str, run: int) -> dict:
    if source in ab_spec.SOURCES:
        if oracle != "oracle_1":
            raise SystemExit("Full specification chains require Oracle 1.")
        grader_l1.MOUNT_NAMES = ab_spec.served_names(source)          # the chain runs the programs under the names they were given
        l4 = level_dir(oracle, "L4")
        band, reason = grader_levels.load_current_band(l4.parent / "L5_band.json", l4 / "targets/monthly.csv")
        if band is None:
            print(f"L5 {source} run {run}: {reason}", flush=True)
            return {"model": model, "oracle": oracle, "source": source, "run": run,
                    "outcome": "benchmark_not_ready", "failed": [reason]}
        fingerprint = ab_spec.fingerprint(source)
        dirs = [l1_run_dir(model, oracle, source, row, run) for row in generated_rows(oracle)]
        dirs.extend(RESULTS / level.lower() / model / oracle / source / f"run{run}" for level in LEVELS)
        for directory in dirs:
            module = best_module(directory)
            if module is None:
                return {"outcome": "incomplete", "stopped": f"Missing module in {directory}"}
            record = json.loads((module.parent / "record.json").read_text())
            if (record["source"] != source or record["oracle"] != oracle
                    or record["settings"].get("served_visible_sha256") != fingerprint):
                raise SystemExit(f"Module belongs to a different specification: {module}")
    base = RESULTS / "l5" / model / oracle / source / f"run{run}"
    if base.exists():                      # a rerun never reads files an earlier chain wrote
        shutil.rmtree(base)
    sub = base / "inputs_substituted"
    rep = {"model": model, "oracle": oracle, "source": source, "run": run, "steps": [],
           "time": dt.datetime.now().isoformat(timespec="seconds")}

    def stop(reason: str) -> dict:
        rep["outcome"], rep["stopped"] = "incomplete", reason
        (base / "chain.json").write_text(json.dumps(rep, indent=1, default=str))
        print(f"  L5 {source} run {run}: INCOMPLETE ({reason})", flush=True)
        return rep

    base.mkdir(parents=True, exist_ok=True)
    con = contract_for(oracle)
    generated: dict[int, Path] = {}
    for row in SERVED_ROWS[oracle]:       # the panel's own columns, the oracle's values, no module
        generated[row] = grader_l1.TG_BY_ORACLE[oracle] / target_path_name(row, oracle)
        rep["steps"].append({"step": f"L1 row {row}", "served": True, "file": str(generated[row].relative_to(ROOT))})
    for row in chain_order(oracle, generated_rows(oracle)):
        mod = best_module(l1_run_dir(model, oracle, source, row, run))
        if mod is None:
            return stop(f"no L1 module for row {row}")
        files = []
        for f in con[row][3]:
            if f in CHAIN_SUBST[oracle]:
                p = sub / f
                if not p.exists():
                    substituted_file(oracle, f, generated, p)
                files.append(p)
            else:
                files.append(f)
        wd = base / f"l1_row{row:02d}"
        r = grader_l1.run_in_sandbox(mod, files, wd, time_limit=TIME_LIMIT_S["L1"])
        res = wd / "output" / "result.parquet"
        info = (grader_l1.compare(res, grader_l1.TG_BY_ORACLE[oracle] / target_path_name(row, oracle))
                if r["exit_code"] == 0 and res.exists() else {})
        rep["steps"].append({"step": f"L1 row {row}", "module": str(mod.relative_to(ROOT)), "exit_code": r["exit_code"],
                             "seconds": r["seconds"], "share_within_tolerance": info.get("share_within_tolerance")})
        if r["exit_code"] != 0 or not res.exists():
            return stop(f"L1 row {row} crashed in the chain")
        generated[row] = res
    chars = _keys(pd.read_parquet(level_dir(oracle, "L2") / "inputs" / "chars.parquet", columns=["cusip", "date", "oas", "spread_dur"]))
    for row in sorted(L1):
        g = _keys(pd.read_parquet(generated[row], columns=["cusip", "date", "value"])).drop_duplicates(["cusip", "date"])
        chars = chars.merge(g.rename(columns={"value": L1[row][2]}), on=["cusip", "date"], how="left")
    chars = chars[["cusip", "date", *CHAR_COLS]]
    chars.to_parquet(sub / "chars.parquet", index=False)
    prev = {"L2": [level_dir(oracle, "L2") / "inputs" / f if f != "chars.parquet" else sub / "chars.parquet"
                   for f in CONTRACT["L2"]["inputs"][oracle]]}
    made = {}                              # each input comes from the level that writes it
    for level, nxt in (("L2", "L3"), ("L3", "L4"), ("L4", None)):
        mod = best_module(RESULTS / level.lower() / model / oracle / source / f"run{run}")
        if mod is None:
            return stop(f"no {level} module")
        wd = base / level.lower()
        r = grader_l1.run_in_sandbox(mod, prev[level], wd, time_limit=TIME_LIMIT_S[level])
        rep["steps"].append({"step": level, "module": str(mod.relative_to(ROOT)), "exit_code": r["exit_code"], "seconds": r["seconds"]})
        missing = [f for f in OUTPUT_FILES[level] if not (wd / "output" / f).exists()]
        if r["exit_code"] != 0 or missing:
            return stop(f"{level} crashed in the chain" + (f" (missing {missing})" if missing else ""))
        made.update({f: wd / "output" / f for f in OUTPUT_FILES[level]})
        if nxt:
            prev[nxt] = [made[f] for f in CONTRACT[nxt]["inputs"][oracle]]
    try:                                   # a malformed output is a crash, not a stop of the command
        bf = level_dir(oracle, "L4").parent / "L5_band.json"          # the L5 tolerance band
        # only a band built for the current reference grades L5
        band, why = grader_levels.load_current_band(bf, level_dir(oracle, "L4") / "targets" / "monthly.csv")
        if band is None:
            g = {"outcome": "benchmark_not_ready", "failed": [why]}
        else:
            g = grader_levels.grade_l5(pd.read_csv(base / "l4" / "output" / "monthly.csv"),
                                       pd.read_csv(level_dir(oracle, "L4") / "targets" / "monthly.csv"),
                                       pd.read_parquet(base / "l3" / "output" / "oos_predictions.parquet"), band)
    except Exception as e:  # noqa: BLE001
        g = {"outcome": "crashed", "check": "grading", "failed": [f"the chain's monthly.csv could not be graded: {type(e).__name__}: {e}"]}
    rep.update({"outcome": g["outcome"], "grade": g})
    (base / "chain.json").write_text(json.dumps(rep, indent=1, default=str))
    print(f"  L5 {source} run {run}: {g['outcome']}  {'; '.join(g['failed'])}", flush=True)
    return rep


# --------------------------------------------------------------------------------------------------------------------- CLI
def main() -> None:
    from llm_pipeline.stage2_codegen.run_l1 import PRICES
    ap = argparse.ArgumentParser(description="Stage two, levels L2 to L4 (generate) and L5 (chain).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--level", required=True, choices=["L2", "L3", "L4"])
    c = sub.add_parser("chain")
    for p in (g, c):
        p.add_argument("--model", required=True, choices=sorted(PRICES))
        p.add_argument("--source", required=True, choices=["ledger", "name_only", *pilot_spec.SOURCES, *ab_spec.SOURCES] if p is g else ["ledger", "name_only", *ab_spec.SOURCES])
        p.add_argument("--oracle", default="oracle_1", choices=["oracle_1", "oracle_2"])
    g.add_argument("--runs", type=int, default=5)
    g.add_argument("--first-run", type=int, default=1, help="start at this run number (earlier runs are not touched)")
    g.add_argument("--max-repairs", type=int, default=3)
    g.add_argument("--temperature", type=float, default=None)
    g.add_argument("--budget-usd", type=float, required=True)
    c.add_argument("--runs", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    a = ap.parse_args()
    if a.cmd == "generate":
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise SystemExit("ANTHROPIC_API_KEY is not set")
        asyncio.run(generate_async(a))
    else:
        reps = [chain_one(a.model, a.oracle, a.source, k) for k in a.runs]
        print(f"L5: {sum(r.get('outcome') == 'equivalent' for r in reps)} of {len(reps)} chains equivalent")


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
