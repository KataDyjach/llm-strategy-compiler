"""Rows 1 and 3 are served inputs under Oracle 1, row 3 under Oracle 2; no module
is generated for them. One test for every place that enumerates the L1 tasks: contract.generated_rows, run_l1's --rows all,
the server's list_characteristics and the L5 chain of run_levels, which must take the oracle's column for a served row."""
import re
from pathlib import Path

from llm_pipeline.stage2_codegen.contract import L1, L1_O2, SERVED_ROWS, contract_for, generated_rows, target_path_name

ROOT = Path(__file__).resolve().parents[1]
S = ROOT / "llm_pipeline" / "stage2_codegen"


def test_served_rows_are_the_panel_columns_and_exist_in_both_contracts():
    assert SERVED_ROWS == {"oracle_1": (1, 3), "oracle_2": (3,)}
    for oracle, rows in SERVED_ROWS.items():
        for r in rows:
            assert r in contract_for(oracle)
    assert L1[1][1:3] == ("main_panel_2025.parquet", "age") and L1[3][1:3] == ("main_panel_2025.parquet", "fce_val")
    assert L1_O2[3] == L1[3]                      # row 3 the same in both oracles, so served under both
    assert L1_O2[1] != L1[1]                      # Oracle 2's row 1 is its own construction and stays generated


def test_generated_rows_count_25_and_26_and_keep_all_27_targets():
    g1, g2 = generated_rows("oracle_1"), generated_rows("oracle_2")
    assert len(g1) == 25 and 1 not in g1 and 3 not in g1 and len(set(g1)) == 25
    assert len(g2) == 26 and 1 in g2 and 3 not in g2          # run_l1 also leaves out rows 2 and 22 (ROWS_SAME): 24 runs
    assert len(L1) == len(L1_O2) == 27                          # the targets, the levels and the chain keep every column
    for oracle in SERVED_ROWS:
        for r in SERVED_ROWS[oracle]:
            assert target_path_name(r, oracle).startswith(f"row{r:02d}_")


def test_every_enumeration_of_l1_tasks_reads_generated_rows():
    run_l1 = (S / "run_l1.py").read_text()
    assert 'rows = generated_rows(args.oracle) if args.rows == ["all"]' in run_l1
    assert "sorted(contract_for(args.oracle)) if args.rows" not in run_l1
    server = (S / "spec_server" / "server.py").read_text()
    assert re.search(r"def list_characteristics\(.*?generated_rows\(ORACLE\)", server, flags=re.S)
    chain = (S / "run_levels.py").read_text()
    assert "for row in SERVED_ROWS[oracle]:" in chain and "for row in chain_order(oracle, generated_rows(oracle)):" in chain
    assert "chain_order(oracle, sorted(con))" not in chain


def test_chain_order_over_generated_rows_still_places_every_dependency_first():
    from llm_pipeline.stage2_codegen.levels import chain_order
    for oracle in ("oracle_1", "oracle_2"):
        order = chain_order(oracle, generated_rows(oracle))
        assert sorted(order) == generated_rows(oracle)
        if oracle == "oracle_1":
            assert order.index(12) < order.index(13) and order.index(23) < order.index(26) and order.index(9) < order.index(23)
