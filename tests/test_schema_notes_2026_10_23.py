"""The data contract (data/stage2_l1/schema.json, served by get_data_contract) carries, for every input file, the date conventions and
the identifier type notes, so a regenerated schema.json without them (make_l1_inputs.py
writes only columns and rows) fails here instead of silently serving a thinner contract."""
import json
from pathlib import Path

import pytest

SCHEMA = Path(__file__).resolve().parents[1] / "data" / "stage2_l1" / "schema.json"
DATECOLS = {"datadate", "rdq", "DlyCalDt", "dlycaldt", "MthCalDt", "offering_date", "maturity", "rating_date", "eom", "date"}
ID_FILES = {"link.parquet": ("gvkey", "permno", "permco"), "link_o2.parquet": ("gvkey", "permno"), "ccm_annual.parquet": ("GVKEY",),
            "crsp_monthly.parquet": ("PERMNO",), "fisd_issue.parquet": ("issue_id",), "jkp_stock_o2.parquet": ("permno",)}


@pytest.mark.skipif(not SCHEMA.exists(), reason="the L1 inputs are built on the project machine")
def test_schema_carries_date_conventions_and_identifier_type_notes():
    s = json.loads(SCHEMA.read_text())
    for f, v in s.items():
        if f.endswith(".csv"):
            assert v.get("layout"), f
            continue
        if set(v["columns"]) & DATECOLS:           # kp_fixed_debt_o2.parquet has no date column at all (F, permno)
            assert v.get("date_conventions"), f
    for f, cols in ID_FILES.items():
        for c in cols:
            assert c in s[f]["type_notes"], (f, c)
    for c in ("gvkey", "permno", "permco"):
        # the note gives the type pandas actually returns (measured), here the nullable Int64
        import pandas as pd
        dt = str(pd.read_parquet(SCHEMA.parent / "inputs" / "link.parquet", columns=[c])[c].dtype)
        assert f"returns the column as {dt}" in s["link.parquet"]["type_notes"][c] and "not as text" in s["link.parquet"]["type_notes"][c]
    assert "int64" in s["ccm_annual.parquet"]["type_notes"]["GVKEY"]


def test_both_input_builders_annotate_before_writing_the_schema():
    """A rebuild of the L1 inputs must keep the data contract's notes."""
    root = Path(__file__).resolve().parents[1] / "llm_pipeline" / "stage2_codegen"
    for name in ("make_l1_inputs.py", "make_l1_inputs_o2.py"):
        t = (root / name).read_text()
        i_ann, i_write = t.find("schema = annotate(schema, IN)"), t.find('(OUT / "schema.json").write_text')
        assert 0 <= i_ann < i_write, name


def test_annotate_writes_every_kind_of_note(tmp_path):
    import pandas as pd
    from llm_pipeline.stage2_codegen.schema_notes import annotate
    pd.DataFrame({"cusip": ["A"], "date": pd.to_datetime(["2020-01-31"]), "gvkey": pd.array([1], dtype="Int64")}).to_parquet(tmp_path / "link.parquet")
    pd.DataFrame({"cusip": ["A"], "date": pd.to_datetime(["2020-01-31"]), "jf_spr": [1.0], "jf_dur": [2.0]}).to_parquet(tmp_path / "oracle_spread_o2.parquet")
    s = {"link.parquet": {"columns": {"cusip": "string", "date": "timestamp[ns]", "gvkey": "int64"}, "rows": 1},
         "oracle_spread_o2.parquet": {"columns": {"cusip": "string", "date": "timestamp[ns]", "jf_spr": "double", "jf_dur": "double"}, "rows": 1},
         "ff_factors.csv": {"columns": "raw CSV file", "rows": None}}
    out = annotate(s, tmp_path)
    assert out["link.parquet"]["date_conventions"]["date"] == "calendar month ends"
    assert "gvkey" in out["link.parquet"]["type_notes"]
    # date-time columns also carry a note on their resolution
    # cusip carries the cross-file type note in every file that has it
    assert set(out["oracle_spread_o2.parquet"]["column_notes"]) - {"date"} == {"jf_spr", "jf_dur", "cusip"}
    assert "9-character" in out["oracle_spread_o2.parquet"]["column_notes"]["cusip"]
    assert out["ff_factors.csv"]["layout"]
