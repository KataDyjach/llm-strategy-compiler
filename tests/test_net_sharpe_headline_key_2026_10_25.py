"""The results json key "net_sharpe" ("tangency_net_sharpe") holds the dollar-position COMPARISON figure; the headline (the cost
base stays on the scaled weights) is "net_sharpe_scaled_weights" ("tangency_net_sharpe_scaled_weights"). Every stage-two reader
and every stage-two module must use the scaled key or label the plain key as the comparison; and the json headline must equal the net Sharpe of the scaled-weight csv column."""
import json
import re
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
KEY = re.compile(r"""["'](tangency_)?net_sharpe["']""")
OK = ("comparison", "_scaled_weights", "None", "no tangency net")


def _files():
    out = sorted((ROOT / "llm_pipeline" / "stage2_codegen").glob("*.py"))
    for p in sorted((ROOT / "tools").glob("*.py")):
        m = re.search(r"2026_(\d\d)_(\d\d)", p.name)
        if m and (int(m.group(1)), int(m.group(2))) >= (10, 25) and not p.name.startswith(("code_edit_", "ledger_edit_")):
            out.append(p)
    return out


def test_plain_net_sharpe_key_is_never_read_as_the_headline():
    bad = [f"{p.relative_to(ROOT)}:{i}: {line.strip()[:120]}" for p in _files()
           for i, line in enumerate(p.read_text().splitlines(), 1)
           if KEY.search(line) and not any(o.lower() in line.lower() for o in OK)]
    assert not bad, "plain net_sharpe key used without the comparison label:\n" + "\n".join(bad)


@pytest.mark.parametrize("stem", ["reference_run_full", "reference_run_full_kp2022_universe_kp22w005_r14s_s2dkp_jf"])
def test_json_headline_matches_scaled_weight_column(stem):
    j, c = ROOT / "results" / f"{stem}.json", ROOT / "results" / f"{stem}_monthly.csv"
    if not (j.exists() and c.exists()):
        pytest.skip("refit results not present")
    sys.path.insert(0, str(ROOT / "reference_pipeline"))
    from utils import annualised_net_sharpe
    d, m = json.loads(j.read_text()), pd.read_csv(c)
    for key, net, gross in (("net_sharpe_scaled_weights", "ls_net_19bp_scaled_weights", "ls_gross"),
                            ("tangency_net_sharpe_scaled_weights", "tangency_net_19bp_scaled_weights", "tangency_gross")):
        ok = m[net].notna() & m[gross].notna()
        assert abs(annualised_net_sharpe(m.loc[ok, net].to_numpy(float), m.loc[ok, gross].to_numpy(float)) - d[key]) < 1e-6
