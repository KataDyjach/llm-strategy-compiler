"""The characteristic audit, rerunnable: independent recomputation of 5 fixed window bond-months per
characteristic (the first 5 of the seed-0 sample in data/_build/audit_2026-10-06/samples.parquet),
compared with the CURRENT built files.

The recomputation is the audit's own code in tools/audit_2026_10_06_*.py (no builder function is
imported). Each script is run with AUDIT_KMAX=5, which re-reads the built value from the current file
and writes *_k5.parquet beside the full-sample results.

Needs the CRSP cache of the audit (data/_build/audit_2026-10-06/crsp_monthly_sub.parquet and
crsp_daily_sub.parquet, written by tools/audit_2026_10_06_crsp_cache.py); skipped without it.
Equity and accounting rows are recomputed on the link copy data/_build/bond_firm_link_before_2026-10-06.parquet:
after a link rebuild, a mismatch on a row whose permno or gvkey changed is the link, not the builder. Such bond-months
are left out of the comparison and listed (link_changed); at least 3 of the 5 must remain (411336AA8 in Nov 2003 and
641423BU1 in Apr 2020 are unlinked).
Duration and Spread are recomputed for bullets only (plain discounting); callable bond-months are skipped.
Run: python3 -m pytest tests/test_audit_2026_10_06_builders_recompute.py -q -m slow   (about two minutes)
"""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "_build" / "audit_2026-10-06"
SCRIPTS = {"bond": "bond_results", "equity": "equity_results", "accounting": "accounting_results",
           "spread": "spread_results"}     # spread reads the accounting script's d2d_for_26, so it runs last
ROWS = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29}

pytestmark = pytest.mark.slow

need = [CACHE / "samples.parquet", CACHE / "crsp_monthly_sub.parquet", CACHE / "crsp_daily_sub.parquet"]
if not all(p.exists() for p in need):
    pytest.skip("audit cache missing: run tools/audit_2026_10_06_sample.py and tools/audit_2026_10_06_crsp_cache.py",
                allow_module_level=True)


@pytest.fixture(scope="module")
def results():
    env = dict(os.environ, AUDIT_KMAX="5")
    for name in SCRIPTS:
        r = subprocess.run([sys.executable, str(ROOT / "tools" / f"audit_2026_10_06_{name}.py")],
                           cwd=ROOT, env=env, capture_output=True, text=True, timeout=600)
        assert r.returncode == 0, f"{name}: {r.stderr[-2000:]}"
    out = pd.concat([pd.read_parquet(CACHE / f"{stem}_k5.parquet") for stem in SCRIPTS.values()], ignore_index=True)
    out["date"] = (pd.to_datetime(out["date"]) + pd.offsets.MonthEnd(0)).dt.normalize()
    cur = pd.read_parquet(ROOT / "data" / "bond_firm_link.parquet", columns=["cusip", "date", "permno", "gvkey"])
    cur["date"] = (pd.to_datetime(cur["date"]) + pd.offsets.MonthEnd(0)).dt.normalize()
    cur = cur.drop_duplicates(["cusip", "date"]).rename(columns={"permno": "permno_now", "gvkey": "gvkey_now"})
    out = out.merge(cur, on=["cusip", "date"], how="left")

    def _differs(a, b):
        a = pd.to_numeric(a, errors="coerce").astype(float).to_numpy()
        b = pd.to_numeric(b, errors="coerce").astype(float).to_numpy()
        return np.isfinite(a) & ~(b == a)     # the audit used an id that the current link no longer gives (NaN != x)

    out["link_changed"] = _differs(out["permno"], out["permno_now"]) | _differs(out["gvkey"], out["gvkey_now"])
    return out


def test_link_changes_are_listed(results):
    """Lists the audit bond-months that the current link no longer links as the audit did, and checks that no row
    loses more than two of its five to link changes, so at least three remain to compare with the builder."""
    ch = results[results.link_changed][["row", "cusip", "date", "permno", "gvkey", "permno_now", "gvkey_now"]]
    print(f"\naudit bond-months whose link changed since 6 Oct 2026: {len(ch)}\n{ch.to_string()}")
    per_row = ch.groupby("row").size()
    assert (per_row <= 2).all(), f"rows with more than two link changes: {per_row[per_row > 2].to_dict()}"


def test_every_characteristic_has_five(results):
    n = results.groupby("row").size()
    assert set(n.index) == ROWS
    assert (n == 5).all(), n[n != 5]


@pytest.mark.parametrize("row", sorted(ROWS))
def test_built_equals_recomputed(results, row):
    d = results[results.row == row]
    d = d[~d["note"].str.startswith("callable")]          # rows 6 and 18: lattice not recomputed
    d = d[~d["link_changed"]]                             # the link, not the builder (see the module docstring)
    assert len(d) >= 3, f"row {row}: fewer than 3 bond-months recomputable"
    b, r = d["built"].to_numpy(float), d["recomputed"].to_numpy(float)
    # a value missing by the book-equity rule is missing in both; only a built value missing where the audit's own
    # recomputation has one is a defect (for example 169905AE6 in Feb 2014, book equity -548.9)
    both_missing = ~np.isfinite(b) & ~np.isfinite(r)
    assert (np.isfinite(b) | both_missing).all(), f"row {row}: built value missing where the audit has one: {d[~np.isfinite(b) & np.isfinite(r)][['cusip', 'date']].values.tolist()}"
    assert both_missing.sum() < len(d), f"row {row}: every sampled value missing"
    tol = np.maximum(1e-5 * np.abs(r), 1e-7)
    bad = ~((np.abs(b - r) <= tol) | both_missing)
    assert not bad.any(), f"row {row} mismatches:\n{d[bad][['cusip', 'date', 'built', 'recomputed', 'note']].to_string()}"
