"""Boundaries: a stale or missing L5 band is rejected (benchmark not ready); the job supervisor refuses an
existing status file; the noise summary refuses an incomplete batch; rows 20 and 21 receive CRSP's monthly file."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from llm_pipeline.stage2_codegen import grader_levels as gl  # noqa: E402
from llm_pipeline.stage2_codegen.contract import L1  # noqa: E402


def test_band_bound_to_its_reference(tmp_path):
    ref = tmp_path / "monthly.csv"; ref.write_text("month,ls_gross\n2020-01-31,0.01\n")
    band = tmp_path / "L5_band.json"
    b, why = gl.load_current_band(band, ref)
    assert b is None and "not ready" in why                                   # missing band
    band.write_text(json.dumps({"band": {}, "reference_sha256": "0" * 64}))
    b, why = gl.load_current_band(band, ref)
    assert b is None and "another reference" in why                           # stale band
    band.write_text(json.dumps({"band": {}}))
    assert gl.load_current_band(band, ref)[0] is None                         # an old band without a reference identity
    band.write_text(json.dumps({"band": {}, "reference_sha256": gl.reference_sha256(ref)}))
    assert gl.load_current_band(band, ref)[0] is not None                     # built for this reference


def test_current_band_file_is_rejected_until_rebuilt():
    """A band built for other targets than the current refit's must not grade L5."""
    d = ROOT / "data/stage2_levels/oracle_1"
    b, why = gl.load_current_band(d / "L5_band.json", d / "L4" / "targets" / "monthly.csv")
    band = json.loads((d / "L5_band.json").read_text()) if (d / "L5_band.json").exists() else {}
    if "reference_sha256" not in band:
        assert b is None


def test_supervisor_refuses_an_existing_status(tmp_path):
    st = tmp_path / "x.status"; st.write_text("EXIT 0\n")
    r = subprocess.run([sys.executable, str(ROOT / "tools/refjob_2026_11_02.py"), "run", "--job", "t", "--stamp", "s",
                        "--log", str(tmp_path / "x.log"), "--status", str(st), "--", "true"], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 4 and "REFUSED" in r.stdout and st.read_text() == "EXIT 0\n"


def test_noise_summary_refuses_an_incomplete_batch(tmp_path):
    r = subprocess.run([sys.executable, str(ROOT / "tools/noise_seeds_summary_2026_11_04.py")], capture_output=True, text=True,
                       cwd=tmp_path)                                          # no results here at all
    assert r.returncode == 1 and "INVALID BATCH" in r.stdout


def test_rows_20_21_receive_crsp_monthly():
    for row in (20, 21):
        assert "crsp_monthly.parquet" in L1[row][3]
