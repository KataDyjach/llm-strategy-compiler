"""A mocked end-to-end stage-two generation. The model (anthropic client) and the MCP specification server are stubbed; everything
else is the production code of run_levels.one_task and run_levels.generate_async: the first message, the tool round trip, the
code extraction, the grading call, the repair message, the records on disk, the resume without a model call, the fault stop, the
budget stop and the summary file. Scripted model replies: a tool call, then a reply with a code block (or without one).
Each failing transition keeps its own test."""
from __future__ import annotations

import asyncio
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from llm_pipeline.stage2_codegen import run_l1 as r1
from llm_pipeline.stage2_codegen import run_levels as rl

CODE = "import pandas as pd\nprint('generated')\n"
SETTINGS = {k: f"v-{k}" for k in rl.GEN_KEYS} | {"grader_code_sha256": "g1", "targets_sha256": "t1", "level_targets_sha256": "lt1"}


class Block:
    def __init__(self, **kw):
        self.__dict__.update(kw)

    def model_dump(self, exclude_none=False):
        return dict(self.__dict__)


class Usage:
    input_tokens = 100
    output_tokens = 50
    cache_creation_input_tokens = 0
    cache_read_input_tokens = 0

    def model_dump(self):
        return {"input_tokens": 100, "output_tokens": 50}


def tool_reply(name="get_strategy_section", **inp):
    return NS(id="msg_tool", model="stub", usage=Usage(), stop_reason="tool_use",
              content=[Block(type="tool_use", id="tu_1", name=name, input=inp)])


def text_reply(text):
    return NS(id="msg_text", model="stub", usage=Usage(), stop_reason="end_turn", content=[Block(type="text", text=text)])


class FakeSession:
    """The MCP server, stubbed: records every tool call, answers with a fixed text."""
    def __init__(self):
        self.calls = []

    async def call_tool(self, name, inp):
        self.calls.append((name, inp))
        return NS(content=[NS(text=f"SERVED {name} {json.dumps(inp, sort_keys=True)}")], isError=False)


def args(tmp_path, level="L2", max_repairs=1):
    return NS(model="claude-haiku-5-5", oracle="oracle_1", source="ledger", level=level, max_repairs=max_repairs, temperature=None,
              runs=1, budget_usd=10.0)


@pytest.fixture
def harness(tmp_path, monkeypatch):
    """Production code with the model, the server, the grader and the spend file replaced; returns the script controls."""
    replies, grades, created = [], [], []
    monkeypatch.setattr(rl, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(r1, "SPEND", tmp_path / "spend.json")
    monkeypatch.setattr(r1, "settings", lambda a: dict(SETTINGS))
    monkeypatch.setattr(r1, "cost", lambda model, u: 0.01)

    async def create(client, **kw):
        created.append(kw)
        return replies.pop(0)

    def grade(level, oracle, module, workdir):
        g = grades.pop(0)
        (workdir / "grade.json").write_text(json.dumps(g))
        return g

    monkeypatch.setattr(r1, "create_with_retry", create)
    monkeypatch.setattr(rl, "grade_level", grade)
    session = FakeSession()
    return NS(replies=replies, grades=grades, created=created, session=session, tmp=tmp_path,
              run=lambda a, run=1: asyncio.run(rl.one_task(session, object(), a, run, [{"name": "t", "description": "", "input_schema": {}}], a.budget_usd)))


EQUIV = {"outcome": "equivalent", "failed": [], "share_within_tolerance": 1.0}
DIFFER = {"outcome": "differs", "failed": ["series a: 3 of 170 months differ"], "share_within_tolerance": 0.9}


def test_one_attempt_equivalent_records_everything(harness, tmp_path):
    h = harness
    h.replies += [tool_reply(name="get_strategy_section", section="data_specification", oracle="oracle_1"), text_reply(f"Here:\n```python\n{CODE}```")]
    h.grades += [EQUIV]
    res = h.run(args(tmp_path))
    assert res["final"] == "equivalent" and res["attempts"] == 1
    adir = tmp_path / "results" / "l2" / "claude-haiku-5-5" / "oracle_1" / "ledger" / "run1" / "attempt0"
    assert (adir / "module.py").read_text() == CODE
    rec = json.loads((adir / "record.json").read_text())
    assert rec["outcome"] == "equivalent" and rec["settings"] == SETTINGS and rec["tool_calls"] == [{"tool": "get_strategy_section", "input": {"section": "data_specification", "oracle": "oracle_1"}}]
    assert h.session.calls == [("get_strategy_section", {"section": "data_specification", "oracle": "oracle_1"})]
    served = [b for m in rec["messages_after"] if isinstance(m["content"], list) for b in m["content"] if isinstance(b, dict) and b.get("type") == "tool_result"]
    assert served and served[0]["content"].startswith("SERVED get_strategy_section")   # the server's text reached the model
    first = rec["messages_after"][0]["content"]
    assert "level L2" in first and "get_data_contract(name='L2')" in first and "oracle='oracle_1'" in first   # SHARED i: the level
    assert len(h.created) == 2 and h.created[0]["system"][0]["text"] == rl.SYSTEM
    assert r1.spend_read() == pytest.approx(0.02)
    assert (adir.parent / "score.json").exists()


def test_repair_then_pass_then_resume_without_a_model_call(harness, tmp_path):
    h = harness
    h.replies += [text_reply(f"```python\n{CODE}```"), text_reply(f"```python\n{CODE}# fixed\n```")]
    h.grades += [DIFFER, EQUIV]
    res = h.run(args(tmp_path))
    assert res["final"] == "equivalent" and res["attempts"] == 2
    run = tmp_path / "results" / "l2" / "claude-haiku-5-5" / "oracle_1" / "ledger" / "run1"
    rec1 = json.loads((run / "attempt1" / "record.json").read_text())
    repair = [m for m in rec1["messages_after"] if m["role"] == "user" and isinstance(m["content"], str) and "does not match" in m["content"]]
    assert repair and "series a: 3 of 170 months differ" in repair[0]["content"]       # the grader's report reached the model
    assert json.loads((run / "score.json").read_text())["first_passing_attempt"] == 1
    n = len(h.created)
    res2 = h.run(args(tmp_path))                                                     # resume: stored attempts, no model call
    assert res2["final"] == "equivalent" and res2["attempts"] == 2 and len(h.created) == n


def test_no_code_block_is_a_crash_and_the_run_fails_after_the_repairs(harness, tmp_path):
    h = harness
    h.replies += [text_reply("I cannot write it."), text_reply("Still no code.")]
    res = h.run(args(tmp_path, max_repairs=1))
    assert res["final"] == "failed" and res["attempts"] == 2 and not h.grades
    run = tmp_path / "results" / "l2" / "claude-haiku-5-5" / "oracle_1" / "ledger" / "run1"
    g = json.loads((run / "attempt0" / "grade.json").read_text())
    assert g["outcome"] == "crashed" and g["check"] == "no code" and not (run / "attempt0" / "module.py").exists()
    rec = json.loads((run / "attempt1" / "record.json").read_text())
    assert any(m["role"] == "user" and isinstance(m["content"], str) and "did not produce a valid result" in m["content"] for m in rec["messages_after"])


def test_benchmark_fault_stops_the_batch_and_records_the_attempt(harness, tmp_path):
    h = harness
    h.replies += [text_reply(f"```python\n{CODE}```")]
    h.grades += [{"outcome": "benchmark_fault", "message": "reference L2 targets: column x missing", "share_within_tolerance": 0.0}]
    with pytest.raises(SystemExit, match="BENCHMARK FAULT"):
        h.run(args(tmp_path))
    adir = tmp_path / "results" / "l2" / "claude-haiku-5-5" / "oracle_1" / "ledger" / "run1" / "attempt0"
    assert json.loads((adir / "record.json").read_text())["outcome"] == "benchmark_fault" and (adir / "module.py").exists()


def test_grading_exception_is_a_crash_not_a_stop(harness, tmp_path, monkeypatch):
    h = harness
    h.replies += [text_reply(f"```python\n{CODE}```")]
    monkeypatch.setattr(rl, "grade_level", lambda *a: (_ for _ in ()).throw(ValueError("boom")))
    res = h.run(args(tmp_path, max_repairs=0))
    assert res["final"] == "failed"
    adir = tmp_path / "results" / "l2" / "claude-haiku-5-5" / "oracle_1" / "ledger" / "run1" / "attempt0"
    g = json.loads((adir / "grade.json").read_text())
    assert g["outcome"] == "crashed" and g["check"] == "grading" and "ValueError: boom" in g["message"]


def test_budget_stop_before_the_first_call(harness, tmp_path):
    h = harness
    r1.spend_add(9.99)                                             # the worst haiku call (0.05) would pass the 10 dollar budget
    res = h.run(args(tmp_path))
    assert res["final"] == "budget_stop" and res["attempts"] == 0 and not h.created


def stub_sdk(monkeypatch, session_cls=FakeSession, stdio_cls=None):
    """anthropic and mcp replaced in sys.modules (whether or not they are installed), so no network and no server process."""
    anthropic = types.ModuleType("anthropic")
    anthropic.AsyncAnthropic = lambda **kw: object()
    mcp = types.ModuleType("mcp")
    mcp.ClientSession = lambda r, w: session_cls()
    mcp.StdioServerParameters = lambda **kw: NS(**kw)
    stdio = types.ModuleType("mcp.client.stdio")
    stdio.stdio_client = stdio_cls
    for name, mod in (("anthropic", anthropic), ("mcp", mcp), ("mcp.client", types.ModuleType("mcp.client")), ("mcp.client.stdio", stdio)):
        monkeypatch.setitem(sys.modules, name, mod)


def test_generate_async_with_stubbed_anthropic_and_mcp_writes_the_summary(harness, tmp_path, monkeypatch):
    """The outer loop: the stubbed MCP session is created, the tools listed and passed to the model with a cache mark on the
    last one, the server gets STAGE2_TASK = the level (SHARED i), and the summary file is written."""
    h = harness
    seen = {}

    class Sess(FakeSession):
        async def initialize(self):
            seen["init"] = True

        async def list_tools(self):
            return NS(tools=[NS(name="get_strategy_section", description="d1", inputSchema={"type": "object"}),
                             NS(name="get_data_contract", description="d2", inputSchema={"type": "object"})])

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

    class Stdio:
        def __init__(self, params):
            seen["env"] = params.env

        async def __aenter__(self):
            return ("r", "w")

        async def __aexit__(self, *a):
            return False

    stub_sdk(monkeypatch, Sess, Stdio)
    monkeypatch.setattr(rl, "level_dir", lambda oracle, level: tmp_path / "levels" / oracle / level)
    monkeypatch.setattr(rl, "ROOT", tmp_path)                       # the summary path is printed relative to the project root
    (tmp_path / "levels" / "oracle_1" / "L3" / "inputs").mkdir(parents=True)
    h.replies += [text_reply(f"```python\n{CODE}```")]
    h.grades += [EQUIV]
    a = args(tmp_path, level="L3")
    asyncio.run(rl.generate_async(a))
    assert seen["init"] and seen["env"]["STAGE2_TASK"] == "L3" and seen["env"]["STAGE2_SOURCE"] == "ledger"
    tools = h.created[0]["tools"]
    assert [t["name"] for t in tools] == ["get_strategy_section", "get_data_contract"] and tools[-1]["cache_control"] == {"type": "ephemeral"}
    summ = list((tmp_path / "results" / "l3" / "claude-haiku-5-5" / "oracle_1" / "ledger").glob("summary_*.json"))
    assert len(summ) == 1 and json.loads(summ[0].read_text())[0]["final"] == "equivalent"


def test_generate_async_refuses_without_level_inputs(harness, tmp_path, monkeypatch):
    stub_sdk(monkeypatch)
    monkeypatch.setattr(rl, "level_dir", lambda oracle, level: tmp_path / "nowhere" / level)
    with pytest.raises(SystemExit, match="no inputs for oracle_1 L2"):
        asyncio.run(rl.generate_async(args(tmp_path)))
