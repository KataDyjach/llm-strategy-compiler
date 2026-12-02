"""tools/stats_stage2_2026_10_25.py crossgrade_tables on a synthetic results folder (pass cells, memorization ratio,
rows 2, 3, 22 left out, crashed attempts left out, first and final attempts)."""
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("st", ROOT / "tools/stats_stage2_2026_10_25.py")
st = importlib.util.module_from_spec(spec)
spec.loader.exec_module(st)


def _att(base, row, run, att, own, other, so=1.0, sx=0.2):
    d = base / "m" / "oracle_1" / "name_only" / f"row{row:02d}" / f"run{run}" / f"attempt{att}"
    d.mkdir(parents=True)
    (d / "grade.json").write_text(json.dumps({"outcome": own, "share_within_tolerance": so}))
    if other is not None:
        (d / "grade_other.json").write_text(json.dumps({"outcome": other, "share_within_tolerance": sx}))


def test_crossgrade_tables(tmp_path):
    _att(tmp_path, 4, 1, 0, "equivalent", "ran_but_wrong")
    _att(tmp_path, 5, 1, 0, "ran_but_wrong", "equivalent", 0.3, 0.999)
    _att(tmp_path, 7, 1, 0, "ran_but_wrong", "ran_but_wrong", 0.2, 0.6)
    _att(tmp_path, 7, 1, 1, "equivalent", "ran_but_wrong")
    _att(tmp_path, 8, 1, 0, "crashed", "ran_but_wrong")
    _att(tmp_path, 22, 1, 0, "equivalent", "equivalent")
    t, d = st.crossgrade_tables(tmp_path)
    first = t[t["attempts"] == "first"].iloc[0]
    assert (first["n"], first["own_only"], first["other_only"], first["neither"], first["closer_to_other"]) == (3, 1, 1, 1, 1)
    assert first["memorization_ratio"] == 0.5
    final = t[t["attempts"] == "final"].iloc[0]
    assert (final["n"], final["own_only"], final["other_only"]) == (3, 2, 1)
    assert 22 not in set(d["row"]) and 8 not in set(d["row"])
