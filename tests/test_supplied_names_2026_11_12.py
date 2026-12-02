"""In the corrected design the model meets the six files of supplied values under neutral
names, in the payload and inside the sandbox, and the same mapping is used in both places."""
import json
from pathlib import Path
from llm_pipeline.stage2_codegen import ab_spec, contract, grader_l1

def test_the_mapping_holds_six_names_for_the_corrected_design_only():
    assert len(ab_spec.served_names("frozen2_a")) == 6 == len(ab_spec.served_names("frozen2_b"))
    assert ab_spec.served_names("frozen_a") == {} == ab_spec.served_names("stage2_a")
    assert all(k.startswith("oracle_") and v == "supplied_" + k[len("oracle_"):] for k, v in ab_spec.served_names("frozen2_a").items())

def test_the_payload_names_are_the_contract_names_under_the_mapping():
    ren = ab_spec.served_names("frozen2_a")
    for s in ("frozen2_a", "frozen2_b"):
        raw = ab_spec.view_path(s).read_text()
        assert "oracle" not in raw.casefold()
        view = json.loads(raw)
        for row in contract.generated_rows("oracle_1"):
            assert list(view[f"row{row:02d}"]["inputs"]) == [ren.get(f, f) for f in contract.L1[row][3]]

def test_the_sandbox_mounts_a_file_under_the_mapped_name(monkeypatch, tmp_path):
    seen = {}
    class Done:
        returncode = 0; stderr = ""; stdout = ""
    def fake_run(cmd, *a, **k):
        seen["cmd"] = cmd; return Done()
    monkeypatch.setattr(grader_l1.subprocess, "run", fake_run)
    monkeypatch.setattr(grader_l1, "MOUNT_NAMES", ab_spec.served_names("frozen2_a"))
    (tmp_path / "module.py").write_text("")
    grader_l1.run_in_sandbox(tmp_path / "module.py", ["oracle_equity.parquet", "link.parquet"], tmp_path)
    mounts = [c for c in seen["cmd"] if ":/inputs/" in str(c)]
    assert any(str(c).endswith("oracle_equity.parquet:/inputs/supplied_equity.parquet:ro") for c in mounts) and any(str(c).endswith(":/inputs/link.parquet:ro") for c in mounts)
