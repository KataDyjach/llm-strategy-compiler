"""C2 plus the L1 loop of stage two: the model writes one characteristic's code from what the server C1 serves,
C3 grades it in Docker, the grader's report goes back to the model, up to R repairs (3).
Best attempt: a run repairs until an attempt passes the 99.9 percent gate or the repairs are
used up, and is scored on its BEST attempt (the highest share of bond-months matching), so a repair that breaks working code never
counts against the run; run_score() writes score.json per run with the outcome at 99.9 percent, at 99 percent and at 127
differing bond-months, and the cumulative pass after attempt 1 and after each repair.
Cross-grading: every output is also graded against the other oracle's target (grade_other.json), a
diagnostic that is never fed back and never counted in a pass rate; --no-cross-grade turns it off.

The model calls the server's tools itself (MCP over stdio; the harness passes the tool list to the Messages
API and forwards each call). Every model call is recorded (model, temperature, tokens, cost, tool calls, resolution-layer
hash). A budget stop ends the run before a call that could take the total over --budget-usd; the running total is kept in
results/stage2/spend.json across runs. Resumable: an attempt with a grade.json is never repeated.

Examples (from the project root, the conda environment with anthropic and mcp, ANTHROPIC_API_KEY set, Docker running):
  pilot:  python3 llm_pipeline/stage2_codegen/run_l1.py --model claude-sonnet-5-5 --source ledger --rows 9 12 23 --runs 5 --budget-usd 10
  family: python3 llm_pipeline/stage2_codegen/run_l1.py --model claude-sonnet-5-5 --source ledger --rows all --runs 5 --budget-usd 95
"""
from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from llm_pipeline.stage2_codegen.contract import OUTPUT, SERVED_ROWS, contract_for, generated_rows  # noqa: E402
from llm_pipeline.stage2_codegen import grader_l1  # noqa: E402


# USD per million tokens, platform.claude.com/docs/en/about-claude/pricing, read 21 Oct 2026:
# (input, output, cache write 5 min, cache read)
PRICES = {"claude-opus-5-5": (4.0, 20.0, 5.0, 0.20), "claude-sonnet-5-5": (2.0, 10.0, 2.50, 0.10),
          "claude-haiku-5-5": (0.10, 0.50, 0.125, 0.01)}
SERVER = ROOT / "llm_pipeline" / "stage2_codegen" / "spec_server" / "server.py"
RESULTS = ROOT / "results" / "stage2" / "l1"
SPEND = ROOT / "results" / "stage2" / "spend.json"
MAX_TOOL_ROUNDS = 15
MAX_TOKENS = 32000
WORST_CALL_USD = {"claude-opus-5-5": 1.5, "claude-sonnet-5-5": 0.75, "claude-haiku-5-5": 0.05}   # the budget stop's margin

from llm_pipeline.stage2_codegen import ab_spec, pilot_spec

SYSTEM = ("You implement one characteristic of a corporate-bond asset-pricing study as a Python program. Use the tools to read "
          "the specification you are given and the data contract; base every choice on what the tools return. Then reply "
          "with the complete program in one ```python code block and nothing after it. The program runs with no arguments "
          "in a sandbox: " + OUTPUT + " Do not print data values. Keep memory use moderate (read only the columns you need). "
          "Each attempt allows at most 15 replies, the final reply with the program included, and each reply at most 32,000 "
          "tokens. You cannot run code: the "
          "only tools are the ones listed, which return the specification and the data contract.")


def system_text(source: str) -> str:
    """The pilot routes carry the pilot output line, which names no field of the full
    served entries; every other source keeps SYSTEM."""
    if source in ab_spec.SOURCES:
        return ab_spec.system_for(source)
    return SYSTEM.replace(OUTPUT, pilot_spec.OUTPUT) if source in pilot_spec.SOURCES else SYSTEM


# The source 'assumptions' (an additional comparison family, checked against the behaviour labels) serves exactly what the
# source 'ledger' serves and adds this paragraph; the main families never see it.
ASSUMPTIONS_TEXT = (" At the top of the program, before any code, write a comment block that starts with the line '# ASSUMPTIONS' "
                    "and ends with the line '# END ASSUMPTIONS'. In it, list every choice you had to make that the specification "
                    "did not settle, one per line, in the form '# - <what was not settled>: <what you chose>'. If there was none, "
                    "write '# - none'.")


def cost(model: str, u) -> float:
    pi, po, pw, pr = PRICES[model]
    return ((u.input_tokens * pi) + (u.output_tokens * po) + ((u.cache_creation_input_tokens or 0) * pw)
            + ((u.cache_read_input_tokens or 0) * pr)) / 1e6


API_FAILED = [False]


class ApiGaveUp(Exception):
    pass


async def create_with_retry(client, tries: int = 6, **kw):
    """Retry rate limits, overload, server errors, timeouts and connection errors with backoff
    (15, 30, 60, 120, 240 s); a request error (400) is not retried. Raises ApiGaveUp after the last try."""
    import anthropic
    wait = 15
    for k in range(tries):
        try:
            return await client.messages.create(**kw)
        except (anthropic.RateLimitError, anthropic.InternalServerError, anthropic.APIConnectionError, anthropic.APITimeoutError) as e:
            last = e
        except anthropic.APIStatusError as e:
            if getattr(e, "status_code", 0) in (408, 409, 429, 529) or getattr(e, "status_code", 0) >= 500:
                last = e
            else:
                raise
        if k < tries - 1:
            print(f"    API error ({type(last).__name__}); retry in {wait} s", flush=True)
            await asyncio.sleep(wait)
            wait *= 2
    raise ApiGaveUp(f"{type(last).__name__}: {last}")


def spend_read() -> float:
    return json.loads(SPEND.read_text())["usd"] if SPEND.exists() else 0.0


def spend_add(usd: float) -> float:
    """Under a file lock, replaced atomically, so two runners can share the spend record."""
    import fcntl
    SPEND.parent.mkdir(parents=True, exist_ok=True)
    with open(SPEND.with_suffix(".lock"), "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        tot = spend_read() + usd
        tmp = SPEND.with_suffix(".tmp")
        tmp.write_text(json.dumps({"usd": round(tot, 6), "updated": dt.datetime.now().isoformat(timespec="seconds")}))
        os.replace(tmp, SPEND)
    return tot


def add_user(messages: list, text: str) -> None:
    """Append a user turn; if the last turn is already the user's (tool results), add the text to it."""
    if messages and messages[-1]["role"] == "user" and isinstance(messages[-1]["content"], list):
        messages[-1]["content"].append({"type": "text", "text": text})
    else:
        messages.append({"role": "user", "content": text})


VISIBLE = ("characteristics", "strategy")   # the only parts the server reads


def served_visible_sha256() -> str:
    """The fingerprint of what the server's tools can return (not the _meta header)."""
    import hashlib
    s = json.loads((ROOT / "reference_pipeline" / "strategy_served.json").read_text(encoding="utf-8"))
    return hashlib.sha256(json.dumps({k: s[k] for k in VISIBLE if k in s}, sort_keys=True).encode()).hexdigest()


_SETTINGS: dict = {}


def _sha_files(paths) -> str:
    import hashlib
    h = hashlib.sha256()
    for f in paths:
        f = Path(f)
        h.update(str(f.relative_to(ROOT)).encode())
        h.update(f.read_bytes() if f.exists() else b"(absent)")
    return h.hexdigest()


def settings(args) -> dict:
    """The settings that shape an attempt; a stored attempt is resumed only under the same. They include the model, the texts the model reads outside the served file (SYSTEM,
    the task line, the first message, the feedback and the tool descriptions: the code files that hold them), and the answer files
    it is graded against; computed ONCE per process (the server reads its files once at start), so a record never claims a text the
    model was not given."""
    key = (getattr(args, "model", None), getattr(args, "source", "ledger"), getattr(args, "oracle", "oracle_1"))
    if key not in _SETTINGS:
        base = _settings_base(args)
        if key[1] in pilot_spec.SOURCES:
            base["served_visible_sha256"] = pilot_spec.fingerprint(key[1])
            base["pilot_renderer_sha256"] = _sha_files([Path(pilot_spec.__file__)])
        if key[1] in ab_spec.SOURCES:
            base["served_visible_sha256"] = ab_spec.fingerprint(key[1])
        # the code the MODEL meets (prompts, tools, task texts) and the code that GRADES are hashed apart
        gen_code = [ROOT / "llm_pipeline" / "stage2_codegen" / f for f in ("run_l1.py", "run_levels.py", "contract.py", "levels.py", "spec_server/server.py")]
        if key[1] in ab_spec.SOURCES:
            gen_code.append(Path(ab_spec.__file__))
        grader_code = ([ROOT / "llm_pipeline" / "stage2_codegen" / f for f in ("grader_l1.py", "grader_levels.py", "truncation_check.py")]
                       + [ROOT / "reference_pipeline" / f for f in ("kpp_metrics.py", "utils.py")])
        tdir = ROOT / "data" / "stage2_l1" / ("targets" if key[2] == "oracle_1" else "targets_o2")
        ldir = ROOT / "data" / "stage2_levels" / key[2]
        level_targets = sorted(p for lv in ("L2", "L3", "L4") for p in (ldir / lv / "targets").glob("*") if p.is_file())
        # the L3 grade reads its reference factor files from L4/inputs, and L5 reads the band
        level_targets += sorted((ldir / "L4" / "inputs").glob("*.parquet")) + [ldir / "L5_band.json"]
        import hashlib
        import inspect
        from llm_pipeline.stage2_codegen import run_levels as _rl        # the repair text the model reads, wherever it lives
        feedback_payload = (grader_l1.FEEDBACK_SENTENCE + grader_l1.FEEDBACK_FLAG + grader_l1.TEXT_GAP
                            + inspect.getsource(grader_l1.feedback) + inspect.getsource(_rl.feedback))
        base.update({"model": key[0], "source": key[1], "gen_code_sha256": _sha_files(gen_code), "grader_code_sha256": _sha_files(grader_code),
                     "feedback_sha256": hashlib.sha256(feedback_payload.encode()).hexdigest(),
                     "system_sha256": hashlib.sha256((system_text(key[1]) + (ASSUMPTIONS_TEXT if key[1] == "assumptions" else "")).encode()).hexdigest(),
                     "targets_sha256": _sha_files(sorted(tdir.glob("row*.parquet"))),
                     "level_targets_sha256": _sha_files(level_targets)})          # the level targets too
        _SETTINGS[key] = base
    return dict(_SETTINGS[key])


def _settings_base(args) -> dict:
    import hashlib
    contract = [ROOT / "data" / "stage2_l1" / "schema.json", ROOT / "data" / "stage2_levels" / "oracle_1" / "schema.json",
                ROOT / "data" / "stage2_levels" / "oracle_2" / "schema.json"]   # the data contract too
    # the name-only source reads no specification, so its fingerprint leaves the served file out and a later edit of
    # the resolution layer does not stop a name-only family from resuming
    return {"served_visible_sha256": (served_visible_sha256() if getattr(args, "source", "ledger") in ("ledger", "ledger_norules", "assumptions")
                                      else None),
            "data_contract_sha256": hashlib.sha256(b"".join(f.read_bytes() for f in contract if f.exists())).hexdigest(),
            "max_tool_rounds": MAX_TOOL_ROUNDS, "max_tokens": MAX_TOKENS,
            "max_repairs": args.max_repairs, "temperature": args.temperature, "image": grader_l1.IMAGE}


def check_resume(rec: dict, now: dict, where: Path) -> None:
    """Stop when a stored attempt was made under other settings (or before settings were recorded)."""
    old = rec.get("settings")
    if old != now:
        diff = sorted(k for k in now if (old or {}).get(k) != now[k])
        raise SystemExit(f"PILOTREUSE: {where} was made under other settings ({', '.join(diff) or 'none recorded'}); move that "
                         f"run directory aside (for example into data/_build/) and start again")


def run_score(base: Path) -> dict:
    """Best attempt: the run's score from all its attempts' grade.json files. best_attempt is the attempt with the
    most bond-months matching (a crash counts as 0); the run passes at a gate when ANY attempt passes it (the best attempt
    then passes it too). cumulative_pass[k] is whether the run had passed at 99.9 percent by attempt k (0 = the first
    attempt, 1 to 3 = the repairs): the pass rate after each repair step."""
    grades = []
    for a in sorted(base.glob("attempt*/grade.json"), key=lambda p: int(p.parent.name[7:])):
        grades.append((int(a.parent.name[7:]), json.loads(a.read_text())))
    if not grades:
        return {}
    share = {k: (g.get("share_within_tolerance") or 0.0) if g["outcome"] != "crashed" else 0.0 for k, g in grades}
    ran = {k: g["outcome"] != "crashed" for k, g in grades}          # at equal share a program that ran before one that stopped
    best = max(share, key=lambda k: (share[k], ran[k], -k))
    eq = [k for k, g in grades if g["outcome"] == "equivalent"]
    out = {"attempts": len(grades), "best_attempt": best, "best_share_within_tolerance": share[best],
           "best_outcome": dict(grades)[best]["outcome"],
           "passes_at_999": bool(eq), "passes_at_99": any(bool(g.get("passes_at_99")) for _k, g in grades),
           "passes_at_127": any(bool(g.get("passes_at_127")) for _k, g in grades),
           "first_passing_attempt": min(eq) if eq else None,
           "cumulative_pass": {str(k): bool(eq) and min(eq) <= k for k in range(len(grades))},
           "outcomes": {str(k): g["outcome"] for k, g in grades}}
    (base / "score.json").write_text(json.dumps(out, indent=1))
    return out


def with_history_cache(messages: list) -> list:
    """A copy of the conversation whose last block carries a prompt-caching mark, so the next call reads all of it
    from the cache; the stored conversation keeps no marks (at most 4 marks per request: system, tools, this one)."""
    import copy
    msgs = copy.deepcopy(messages)
    last = msgs[-1]
    if isinstance(last["content"], str):
        last["content"] = [{"type": "text", "text": last["content"]}]
    last["content"][-1]["cache_control"] = {"type": "ephemeral"}
    return msgs


def extract_code(text: str) -> str | None:
    blocks = re.findall(r"```python\s*\n(.*?)```", text, flags=re.S)
    return blocks[-1] if blocks else None


async def one_task(session, client, args, row: int, run: int, tools_for_api, budget: float) -> dict:
    name, _f, _col, files = contract_for(args.oracle)[row]
    base = RESULTS / args.model / args.oracle / args.source / f"row{row:02d}" / f"run{run}"
    messages = [{"role": "user", "content": f"Implement the characteristic '{name}' (row {row}). Start by reading its "
                                            f"specification and data contract with the tools; pass oracle='{args.oracle}' "
                                            f"to every tool."}]
    if args.source in ab_spec.SOURCES:
        messages = [{"role": "user", "content": ab_spec.OPENING}]
    for attempt in range(args.max_repairs + 1):
        adir = base / f"attempt{attempt}"
        if (adir / "grade.json").exists() and not (adir / "record.json").exists():
            # graded but never recorded (stopped in between): the attempt is made again
            (adir / "grade.json").rename(adir / f"grade_orphan_{dt.datetime.now():%Y%m%d_%H%M%S}.json")
        if (adir / "grade.json").exists():                       # resume: replay the stored exchange
            g = json.loads((adir / "grade.json").read_text())
            rec = json.loads((adir / "record.json").read_text())
            check_resume(rec, settings(args), adir)
            messages = rec["messages_after"]
            if g["outcome"] == "equivalent":
                return {"row": row, "run": run, "final": "equivalent", "attempts": attempt + 1, "score": run_score(base)}
            if args.source in ab_spec.SOURCES and not rec.get("repair_sent"):       # no repair was due, the run ended here
                return {"row": row, "run": run, "final": "failed", "attempts": attempt + 1, "score": run_score(base)}
            continue
        adir.mkdir(parents=True, exist_ok=True)
        calls, usd, tool_log = [], 0.0, []
        text = ""
        last_stop, rounds_used = None, 0                       # why a reply had no code
        for _round in range(MAX_TOOL_ROUNDS):
            rounds_used = _round + 1
            if spend_read() + WORST_CALL_USD[args.model] > budget:
                return {"row": row, "run": run, "final": "budget_stop", "attempts": attempt}
            extra = {} if args.temperature is None else {"temperature": args.temperature}
            extra.update(ab_spec.thinking_for(args.source))          # reasoning summaries for the frozen conditions
            try:
                resp = await create_with_retry(client, model=args.model, max_tokens=MAX_TOKENS, **extra,
                                               system=[{"type": "text", "text": system_text(args.source) + (ASSUMPTIONS_TEXT if args.source == "assumptions" else ""),
                                                        "cache_control": {"type": "ephemeral"}}],
                                               tools=tools_for_api, messages=with_history_cache(messages))
            except ApiGaveUp as e:                                # recorded, then a clean stop
                (adir / "record_api_error.json").write_text(json.dumps(
                    {"model": args.model, "oracle": args.oracle, "source": args.source, "row": row, "run": run, "attempt": attempt,
                     "calls": calls, "usd": round(usd, 6), "error": str(e), "time": dt.datetime.now().isoformat(timespec="seconds")},
                    indent=1, default=str))
                return {"row": row, "run": run, "final": "api_error", "attempts": attempt, "error": str(e)}
            last_stop = resp.stop_reason
            c = cost(args.model, resp.usage)
            usd += c
            spend_add(c)
            calls.append({"id": resp.id, "model": resp.model, "usage": resp.usage.model_dump(), "usd": round(c, 6),
                          "stop_reason": resp.stop_reason})
            messages.append({"role": "assistant", "content": [b.model_dump(exclude_none=True) for b in resp.content]})
            # a reply can carry a tool_use block with stop_reason 'end_turn'; it is a tool round
            # all the same, because a tool_use left without its tool_result makes every later request fail (API error 400)
            if resp.stop_reason != "tool_use" and not any(b.type == "tool_use" for b in resp.content):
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
        code = extract_code(text)
        record = {"model": args.model, "oracle": args.oracle, "source": args.source, "row": row, "name": name, "run": run, "attempt": attempt,
                  "temperature": args.temperature, "calls": calls, "usd": round(usd, 6), "tool_calls": tool_log,
                  "time": dt.datetime.now().isoformat(timespec="seconds"), "settings": settings(args)}
        if code is None:
            why = ("the reply reached the 32,000-token limit before the code block ended" if last_stop == "max_tokens" else
                   "the attempt used all 15 rounds of tool calls without replying with code" if not text and rounds_used >= MAX_TOOL_ROUNDS
                   else "the reply contained no ```python code block")
            g = {"outcome": "crashed", "check": "no code", "message": why}
            (adir / "grade.json").write_text(json.dumps(g, indent=1))
        else:
            (adir / "module.py").write_text(code)
            try:                                                  # a grading error is a crash
                g = grader_l1.grade_module(adir / "module.py", row, files, adir, oracle=args.oracle)
            except Exception as e:  # noqa: BLE001
                g = {"outcome": "crashed", "check": "grading", "message": f"the result could not be graded: {type(e).__name__}: {e}"}
                (adir / "grade.json").write_text(json.dumps(g, indent=1))
            if args.cross_grade:                                  # cross-grading: a diagnostic, never in the pass rates
                try:
                    grader_l1.cross_grade(adir, row, "oracle_2" if args.oracle == "oracle_1" else "oracle_1")
                except Exception as e:  # noqa: BLE001
                    (adir / "grade_other_error.txt").write_text(f"{type(e).__name__}: {e}")
        if g["outcome"] != "equivalent" and args.source not in ab_spec.SOURCES:
            add_user(messages, grader_l1.feedback(g))
        # error-only repair (frozen conditions): a program that stopped gets its own error message; one that ran gets nothing
        repair = (ab_spec.repair_message(args.source, g)
                  if attempt < args.max_repairs and ab_spec.reply_can_be_followed(messages) else None)
        if repair:
            add_user(messages, repair)
        record["repair_sent"] = bool(repair)
        record["outcome"] = g["outcome"]
        record["text_gap"] = grader_l1.TEXT_GAP in (text or "")      # the model flagged a gap in the text
        record["messages_after"] = messages
        (adir / "record.json").write_text(json.dumps(record, indent=1, default=str))
        print(f"  {args.source} row {row:2d} run {run} attempt {attempt}: {g['outcome']:<14} "
              f"differ {g.get('differ', '-')}  ${usd:.3f}  total ${spend_read():.2f}", flush=True)
        if g["outcome"] == "equivalent":
            return {"row": row, "run": run, "final": "equivalent", "attempts": attempt + 1, "score": run_score(base)}
        if args.source in ab_spec.SOURCES and not repair:                           # no repair is due: the run ends with this attempt
            return {"row": row, "run": run, "final": "failed", "attempts": attempt + 1, "score": run_score(base)}
    return {"row": row, "run": run, "final": "failed", "attempts": args.max_repairs + 1, "score": run_score(base)}


from contextlib import asynccontextmanager


@asynccontextmanager
async def spec_connection(env, server_file):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
    params = StdioServerParameters(command=sys.executable, args=[str(server_file)], env=env)
    async with stdio_client(params) as (r, w), ClientSession(r, w) as session:
        await session.initialize()
        tool_list = (await session.list_tools()).tools
        tools_for_api = [{"name": t.name, "description": t.description or "",
                          "input_schema": getattr(t, "input_schema", None) or t.inputSchema} for t in tool_list]
        tools_for_api[-1]["cache_control"] = {"type": "ephemeral"}
        yield session, tools_for_api


def full_connection(args, task):
    env = {"STAGE2_TASK": task, "STAGE2_SOURCE": args.source, "STAGE2_ORACLE": args.oracle,
           "STAGE2_AB_SHA": settings(args)["served_visible_sha256"]}
    return spec_connection(env, ab_spec.__file__)


async def main_async(args) -> None:
    import anthropic
    rows = generated_rows(args.oracle) if args.rows == ["all"] else [int(r) for r in args.rows]
    if args.source in pilot_spec.SOURCES and (args.oracle != "oracle_1" or not set(rows) <= set(pilot_spec.ROWS) or args.max_repairs != 0):
        raise SystemExit("Pilot scope is Oracle 1 rows 13, 20 and 21 with --max-repairs 0.")
    if args.rows == ["all"] and SERVED_ROWS[args.oracle]:   # the panel's own columns are served, not generated
        print(f"{args.oracle}: rows {SERVED_ROWS[args.oracle]} left out (the panel's own columns, served as inputs; PANELROWS b)", flush=True)
    if args.oracle == "oracle_2" and args.rows == ["all"]:      # CONTROL (c): rows 2, 3, 22 are the same in both oracles
        from llm_pipeline.stage2_codegen.levels import ROWS_SAME
        rows = [r for r in rows if r not in ROWS_SAME]
        print(f"oracle_2: rows {ROWS_SAME} left out (the same in both oracles; their Oracle 1 runs serve Oracle 2)", flush=True)
    env = {**os.environ, "STAGE2_SOURCE": "ledger" if args.source == "assumptions" else args.source,   # 'assumptions' serves what 'ledger' serves
           "STAGE2_ORACLE": args.oracle, "STAGE2_TASK": "L1"}   # no level contracts
    from contextlib import AsyncExitStack
    is_full = args.source in ab_spec.SOURCES
    if is_full:
        ab_spec.validate_generation(args)
        grader_l1.MOUNT_NAMES = ab_spec.served_names(args.source)      # the names the model was given
        if not set(rows) <= set(generated_rows(args.oracle)):
            raise SystemExit("This task is supplied rather than generated.")
    client = anthropic.AsyncAnthropic(timeout=1800.0)
    async with AsyncExitStack() as stack:
        if not is_full:
            session, tools_for_api = await stack.enter_async_context(spec_connection(env, SERVER))
            info = await session.call_tool("server_info", {})
            print("server:", "\n".join(getattr(x, "text", "") for x in info.content), flush=True)
        summary = []
        for run in range(getattr(args, "first_run", 1), args.runs + 1):       # --first-run; run k of every row before run k + 1 (a budget stop spreads)
            for row in rows:
                if is_full:
                    async with full_connection(args, f"row{row:02d}") as (session, tools_for_api):
                        res = await one_task(session, client, args, row, run, tools_for_api, args.budget_usd)
                else:
                    res = await one_task(session, client, args, row, run, tools_for_api, args.budget_usd)
                summary.append(res)
                if res["final"] == "budget_stop":
                    print(f"BUDGET STOP at ${spend_read():.2f} (limit ${args.budget_usd})")
                    break
                if res["final"] == "api_error":                   # the API kept failing; stop, keep the summary
                    print(f"API ERROR, run stopped: {res.get('error')}", flush=True)
                    API_FAILED[0] = True
                    break
            else:
                continue
            break
    out = RESULTS / args.model / args.oracle / args.source / f"summary_{dt.datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(json.dumps(summary, indent=1))
    n_eq = sum(1 for s in summary if s["final"] == "equivalent")
    print(f"done: {n_eq} of {len(summary)} tasks equivalent; total spend ${spend_read():.2f}; summary {out.relative_to(ROOT)}")
    if API_FAILED[0]:
        raise SystemExit(2)


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage two, level L1: generate, grade, repair.")
    ap.add_argument("--model", required=True, choices=sorted(PRICES))
    ap.add_argument("--source", required=True, choices=["ledger", "ledger_norules", "extraction", "name_only", "assumptions", *pilot_spec.SOURCES, *ab_spec.SOURCES])
    ap.add_argument("--oracle", default="oracle_1", choices=["oracle_1", "oracle_2"],
                    help="ORACLES (a): which oracle's specification the server serves and the grader compares with")
    ap.add_argument("--no-cross-grade", dest="cross_grade", action="store_false",
                    help="O2GRADE (yes, 22 Oct 2026) grades each output against the other oracle's target too (grade_other.json; "
                         "diagnostic only); this switch turns that off")
    ap.add_argument("--rows", nargs="+", default=["all"])
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--first-run", type=int, default=1, help="start at this run number (earlier runs are not touched)")
    ap.add_argument("--max-repairs", type=int, default=3)
    ap.add_argument("--temperature", type=float, default=None, help="default: the API's default (recorded as null)")
    ap.add_argument("--budget-usd", type=float, required=True, help="stop before the TOTAL spend in results/stage2/spend.json passes this")
    args = ap.parse_args()
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise SystemExit("ANTHROPIC_API_KEY is not set")
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
