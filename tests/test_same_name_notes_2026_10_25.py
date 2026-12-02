"""Every column name that appears in two or more files of ONE data contract with different
pandas dtypes carries a type note in every file (tools/check_same_name_notes_2026_10_25.py), and the CSV layouts name the traps."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(not (ROOT / "data/stage2_l1/inputs/panel.parquet").exists(), reason="inputs not present")
def test_no_same_named_column_without_a_type_note():
    r = subprocess.run([sys.executable, str(ROOT / "tools/check_same_name_notes_2026_10_25.py")], capture_output=True, text=True,
                       cwd=ROOT, timeout=170)
    assert "files and columns without a type note: 0" in r.stdout, r.stdout[-2000:]


def test_csv_layouts_name_the_traps():
    s = json.loads((ROOT / "data/stage2_l1/schema.json").read_text())
    ff, vx = s["ff_factors.csv"]["layout"], s["vix_history.csv"]["layout"]
    for w in ("4 lines before the header", "without a name", "Annual Factors", "repeated", "copyright", "default arguments", "percent"):
        assert w in ff, w
    for w in ("DATE,OPEN,HIGH,LOW,CLOSE", "MM/DD/YYYY", "index levels"):
        assert w in vx, w
