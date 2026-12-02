"""The frozen3 data interface: the renamed distance-to-default file keeps every value; level B's row 26 rule computed from
default_probability reproduces the row 26 answer file; the chain writes the same values under the new name; the runtime patch
is complete while active and leaves no trace afterwards; every file a frozen3 row task reads is mounted under the name and with
the columns and row count its input dictionary gives."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from llm_pipeline.stage2_codegen import ab_spec, contract, frozen3, grader_l1, levels, run_l1, run_levels, truncation_check  # noqa: E402

IN = ROOT / "data" / "stage2_l1" / "inputs"
TG = ROOT / "data" / "stage2_l1" / "targets"


def test_renamed_file_keeps_every_value():
    old = pq.read_table(IN / "oracle_d2d.parquet")
    new = pq.read_table(IN / "oracle_d2d_v3.parquet")
    assert old.column_names == ["cusip", "date", "d2d", "pd_naive"]
    assert new.column_names == ["cusip", "date", "d2d", "default_probability"]
    assert [f.type for f in old.schema] == [f.type for f in new.schema]
    for a, b in zip(old.column_names, new.column_names):
        assert old.column(a).equals(new.column(b))
    assert b"naive" not in (IN / "oracle_d2d_v3.parquet").read_bytes()


def test_level_b_row26_rule_from_default_probability_matches_the_answer(tmp_path):
    served_b = json.loads((ROOT / "reference_pipeline" / "frozen3_b_served.json").read_text())
    spec = " ".join(served_b["row26"]["specification"])
    assert "Use 0.05 + default probability as the denominator of the ratio." in spec
    assert "sign of that ratio times the natural logarithm of (1 + its absolute value)" in spec
    oas = pd.read_parquet(IN / "oracle_oas.parquet", columns=["cusip", "date", "oas"])
    d2d = pd.read_parquet(IN / "oracle_d2d_v3.parquet")
    for df in (oas, d2d):
        df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]") + pd.offsets.MonthEnd(0)
        df["cusip"] = df["cusip"].astype(str).str.strip().str.upper()
    m = oas.merge(d2d, on=["cusip", "date"], how="inner")
    o, dd, p = (m[c].to_numpy(float) for c in ("oas", "d2d", "default_probability"))
    ok = np.isfinite(o) & np.isfinite(dd)
    value = np.full(len(m), np.nan)
    value[ok] = np.sign(o[ok]) * np.log1p(np.abs(o[ok] / (0.05 + p[ok])))
    out = tmp_path / "result.parquet"
    m.assign(value=value)[["cusip", "date", "value"]].to_parquet(out)
    g = grader_l1.compare(out, TG / contract.target_name(26))
    assert g["outcome"] == "equivalent", g
    assert g["differ"] == 0, g


def test_chain_writes_the_same_values_under_the_new_name(tmp_path):
    generated = {23: TG / contract.target_name(23)}
    before = pd.read_parquet(run_levels.substituted_file("oracle_1", "oracle_d2d.parquet", generated, tmp_path / "old.parquet"))
    with frozen3.active():
        assert "oracle_d2d_v3.parquet" in levels.CHAIN_SUBST["oracle_1"]
        after = pd.read_parquet(run_levels.substituted_file("oracle_1", "oracle_d2d_v3.parquet", generated, tmp_path / "new.parquet"))
    assert list(after.columns) == ["cusip", "date", "d2d", "default_probability"]
    pd.testing.assert_frame_equal(before.rename(columns={"pd_naive": "default_probability"}), after)
    assert pq.read_schema(tmp_path / "new.parquet").types == pq.read_schema(IN / "oracle_d2d_v3.parquet").types


def snapshot():
    return (dict(ab_spec.FROZEN), ab_spec.SOURCES, ab_spec.served_names, ab_spec.system_for, contract.L1[26],
            json.dumps(levels.CHAIN_SUBST, sort_keys=True), dict(truncation_check.DATECOL), run_l1.full_connection, run_l1.settings)


def test_patch_while_active_and_no_trace_afterwards():
    before = snapshot()
    with frozen3.active():
        for s in ("frozen3_a", "frozen3_b"):
            assert s in ab_spec.SOURCES and ab_spec.fingerprint(s) == frozen3.FROZEN3[s] == ab_spec.FROZEN[s]
            assert ab_spec.system_for(s) == ab_spec.FROZEN2_SYSTEM
            assert ab_spec.thinking_for(s) == {"thinking": dict(ab_spec.THINKING)}
            names = ab_spec.served_names(s)
            assert names["oracle_d2d_v3.parquet"] == "supplied_d2d.parquet" and "oracle_d2d.parquet" not in names
        assert ab_spec.served_names("frozen2_a")["oracle_d2d.parquet"] == "supplied_d2d.parquet"
        assert contract.L1[26][3] == ["oracle_oas.parquet", "oracle_d2d_v3.parquet"]
        assert truncation_check.DATECOL["oracle_d2d_v3.parquet"] == "date"
        assert sum("oracle_d2d" in f for f in levels.CHAIN_SUBST["oracle_1"]) == 1
    assert snapshot() == before


@pytest.mark.parametrize("source", ["frozen3_a", "frozen3_b"])
def test_every_row_task_mounts_what_its_dictionary_says(source):
    with frozen3.active():
        served = json.loads(ab_spec.view_path(source).read_text())
        mounts = ab_spec.served_names(source)
        for row in contract.generated_rows("oracle_1"):
            task = served[f"row{row:02d}"]
            files = contract.L1[row][3]
            seen = {mounts.get(f, f): f for f in files}
            assert set(task["inputs"]) == set(seen), (row, sorted(task["inputs"]), sorted(seen))
            assert contract.target_name(row) not in files
            for name, entry in task["inputs"].items():
                disk = IN / seen[name]
                if disk.suffix != ".parquet":
                    continue
                schema = pq.read_schema(disk)
                assert list(entry["columns"]) == schema.names, (row, name)
                if "rows" in entry:
                    assert entry["rows"] == pq.ParquetFile(disk).metadata.num_rows, (row, name)
