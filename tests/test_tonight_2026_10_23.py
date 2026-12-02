"""The source ledger_norules strips exactly the served construction rules; the spend record
survives two writers; both Oracle 2 builder fixes are in the code."""
import json
import multiprocessing as mp
from pathlib import Path

from llm_pipeline.stage2_codegen.contract import CONSTRUCTION_RULE_PREFIX, strip_construction_rules

ROOT = Path(__file__).resolve().parents[1]


def test_strip_construction_rules_removes_only_the_prefixed_sentences():
    e = {"definition": "d", "decisions": ["a decision", CONSTRUCTION_RULE_PREFIX + " 23 Oct 2026): x", "b"], "formula": "f"}
    out = strip_construction_rules(e)
    assert out == {"definition": "d", "decisions": ["a decision", "b"], "formula": "f"}
    assert len(e["decisions"]) == 3                       # the served entry itself is not modified


def test_every_served_rule_sentence_carries_the_prefix():
    s = json.loads((ROOT / "reference_pipeline" / "strategy_served.json").read_text())
    for blk in ("characteristics",):
        for n, e in s[blk].items():
            for x in e.get("decisions", []):
                assert not ("Construction rule" in x and not x.startswith(CONSTRUCTION_RULE_PREFIX)), (blk, n, x[:60])


def _add(spend_path, n):
    import llm_pipeline.stage2_codegen.run_l1 as r
    r.SPEND = Path(spend_path)
    for _ in range(n):
        r.spend_add(0.01)


def test_spend_record_with_two_writers(tmp_path):
    sp = tmp_path / "spend.json"
    ps = [mp.Process(target=_add, args=(str(sp), 200)) for _ in range(2)]
    for p in ps:
        p.start()
    for p in ps:
        p.join()
    assert abs(json.loads(sp.read_text())["usd"] - 4.0) < 1e-6


def test_both_oracle_2_builder_fixes_are_in_the_code():
    j = (ROOT / "reference_pipeline" / "build_jkp_firm_chars.py").read_text()
    rvol = j[j.find("def stage_rvol"):j.find("def stage_bonds")]
    assert 'd.drop_duplicates(["PERMNO", "day"])' in rvol
    d = (ROOT / "reference_pipeline" / "build_o2_d2d_ind.py").read_text()
    im = d[d.find("def industry_momentum"):d.find("def main")]
    assert 'filter=ds.field("ret_6_1").is_valid())' in im and 'ds.field("sic").is_valid()' not in im


def test_every_tool_loop_treats_a_reply_with_a_tool_call_as_a_tool_round():
    """A tool_use block with stop_reason 'end_turn' must still be answered, in every runner."""
    import re
    for f in ("run_l1.py", "run_levels.py"):
        t = (ROOT / "llm_pipeline" / "stage2_codegen" / f).read_text()
        loops = re.findall(r'if resp\.stop_reason != "tool_use"[^:\n]*:', t)
        assert loops and all('not any(b.type == "tool_use" for b in resp.content)' in x for x in loops), f


def test_l5_substituted_files_keep_the_l1_dates_and_types(tmp_path):
    """The 23 Oct audit's Part 1, item 1: oracle_mom6.parquet is dated on the first day of the month at L1; the L5 chain's
    substituted copy must keep that convention and the column types, with the generated values matched by month."""
    import pandas as pd
    import pyarrow.parquet as pq
    import llm_pipeline.stage2_codegen.run_levels as rl
    inp = tmp_path / "inputs"
    inp.mkdir()
    pd.DataFrame({"cusip": pd.array(["A", "A"], dtype="string"), "date": pd.to_datetime(["2020-01-01", "2020-02-01"]).astype("datetime64[ms]"),
                  "mom6_m": [9.0, 9.0]}).to_parquet(inp / "oracle_mom6.parquet", index=False)
    gen = tmp_path / "gen.parquet"
    pd.DataFrame({"cusip": ["A", "A"], "date": pd.to_datetime(["2020-01-31", "2020-02-29"]), "value": [0.1, 0.2]}).to_parquet(gen, index=False)
    old = rl.grader_l1.IN
    rl.grader_l1.IN = inp
    try:
        out = rl.substituted_file("oracle_1", "oracle_mom6.parquet", {12: gen}, tmp_path / "sub" / "oracle_mom6.parquet")
    finally:
        rl.grader_l1.IN = old
    t = pq.read_table(out)
    assert t.schema == pq.read_table(inp / "oracle_mom6.parquet").schema
    d = t.to_pandas()
    assert list(d["date"].dt.day) == [1, 1] and list(d["mom6_m"]) == [0.1, 0.2]
