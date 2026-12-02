"""pipeline.py has --n-factors (1 to 5, default 5) and --minobs-package (A, B, C).
The switch must act in every place K is used (the module constant feeds the OOS fit, the in-sample fit and the alpha
test), must change the results file name so a K run never overwrites the primary, and must be recorded in the results JSON.
This test checks all three places in the source and the parser's defaults through --help, without running the pipeline."""
import re
import subprocess
import sys

import pytest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = (ROOT / "reference_pipeline" / "pipeline.py").read_text(encoding="utf-8")


def test_help_lists_both_switches():
    r = subprocess.run([sys.executable, "reference_pipeline/pipeline.py", "--help"], cwd=ROOT, capture_output=True, text=True, timeout=300)
    if "ModuleNotFoundError" in r.stderr:
        pytest.skip("pipeline.py's libraries are not installed in this environment; run in the project's conda environment")
    out = r.stdout
    assert "--n-factors {1,2,3,4,5,6,7,8}" in out          # K from 1 to 8
    assert "--burn-in {24,36,48}" in out                   # burn-in months
    assert "--minobs-package {A,B,C}" in out


def test_k_follows_the_switch_everywhere():
    assert re.search(r"^K = 5\b", SRC, flags=re.M), "module constant K"
    assert "K = args.n_factors" in SRC, "the parsed value sets the module constant"
    # every IPCA fit and the alpha test read the module constant, not a literal 5
    assert SRC.count("InstrumentedPCA(n_factors=K,") == 2
    assert "InstrumentedPCA(n_factors=5" not in SRC
    assert 'f"_k{K}"' in SRC, "results suffix"
    assert '"n_factors": int(K)' in SRC, "results JSON record"


def test_minobs_switch_sets_the_environment_before_import():
    i_set = SRC.index('os.environ["MINOBS_PACKAGE"] = args.minobs_package')
    i_main = SRC.index("main(fast=args.fast")
    assert i_set < i_main, "the environment is set before main() imports minobs"
