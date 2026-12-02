"""The stage-two inputs carry what the rules need, so a correct program can
reproduce the targets: L1 panel.parquet's industry codes are the dated ones; crsp_monthly.parquet carries SICCD and the CCM annual
file the link columns; L2 base.parquet's tret is the formation-month hedge; ice_universe.parquet exists with its columns and notes."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

ROOT = Path(__file__).resolve().parents[1]
L1 = ROOT / "data/stage2_l1/inputs"
L2 = ROOT / "data/stage2_levels/oracle_1/L2/inputs"


def _need(p):
    if not p.exists():
        pytest.skip(f"build the stage-two inputs first ({p.relative_to(ROOT)})")


def test_l1_panel_industry_is_dated():
    _need(L1 / "panel.parquet")
    p = pd.read_parquet(L1 / "panel.parquet", columns=["cusip", "date", "ff17num"]).sample(20000, random_state=0)
    d = pd.read_parquet(ROOT / "data/industry_dated.parquet", columns=["cusip", "date", "ff17_dated"])
    d["cusip"] = d["cusip"].astype(str); p["cusip"] = p["cusip"].astype(str)
    m = p.merge(d, on=["cusip", "date"], how="left")
    assert np.allclose(m["ff17num"].to_numpy(float), m["ff17_dated"].to_numpy(float), equal_nan=True)


def test_l1_has_siccd_and_ccm_link_columns():
    _need(L1 / "crsp_monthly.parquet")
    assert "SICCD" in pq.read_schema(L1 / "crsp_monthly.parquet").names
    assert {"LPERMNO", "LINKPRIM", "LINKDT", "LINKENDDT", "sich"} <= set(pq.read_schema(L1 / "ccm_annual.parquet").names)


def test_l2_base_tret_is_the_formation_hedge():
    _need(L2 / "base.parquet")
    b = pd.read_parquet(L2 / "base.parquet", columns=["cusip", "date", "tret"]).dropna().sample(20000, random_state=0)
    t = pd.read_parquet(ROOT / "data/tret_formation.parquet", columns=["cusip", "date", "tret_f"])
    t["cusip"] = t["cusip"].astype(str).str.strip().str.upper(); t["date"] = pd.to_datetime(t["date"]) + pd.offsets.MonthEnd(0)
    b["cusip"] = b["cusip"].astype(str)
    m = b.merge(t, on=["cusip", "date"], how="left")
    assert np.allclose(m["tret"].to_numpy(float), m["tret_f"].to_numpy(float), equal_nan=True)


def test_l2_ice_universe_input_and_contract():
    _need(L2 / "ice_universe.parquet")
    names = set(pq.read_schema(L2 / "ice_universe.parquet").names)
    assert names == {"cusip", "date", "lockout_date", "composite_rating", "amount_outstanding", "in_default"}
    schema = json.loads((ROOT / "data/stage2_levels/oracle_1/schema.json").read_text())
    assert "ice_universe.parquet" in schema["L2"]
    import sys; sys.path.insert(0, str(ROOT))
    from llm_pipeline.stage2_codegen.levels import CONTRACT
    assert "ice_universe.parquet" in CONTRACT["L2"]["inputs"]["oracle_1"]
