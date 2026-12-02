"""Three look-ahead properties, one test per property over every place that has it.

1. the Treasury hedge of return month t+1 is taken at the duration of formation month t: reference_pipeline/build_tret_formation.py
     reproduces OSBAP's interpolation exactly, and pipeline.py's primary replaces tret by it right after loading.
2. no builder classifies a firm-year by Compustat's header SIC (the current code back-filled); Profitability uses sich, else
     CRSP's dated SICCD; the industry of Mom. 6m industry is the dated Fama-French industry, not OSBAP's snapshot ff17num.
3. the OAS call schedule never reads FISD's next_call_date (a download-date snapshot)."""
import ast
import io
import re
import tokenize
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
RP = ROOT / "reference_pipeline"
OSBAP_TREASURY = ROOT / "data/trace-data-pipeline repo/stage2/lib/treasury.py"


def _code_only(path: Path) -> str:
    """The file without comments and docstrings, so a rule can be checked on what runs."""
    src = path.read_text()
    tree = ast.parse(src)
    doc_lines = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)) and ast.get_docstring(node):
            d = node.body[0]
            doc_lines.update(range(d.lineno, d.end_lineno + 1))
    out = []
    for tok in tokenize.generate_tokens(io.StringIO(src).readline):
        if tok.type == tokenize.COMMENT or tok.start[0] in doc_lines:
            continue
        out.append(tok.string)
    return " ".join(out)


# ---------------------------------------------------------------- 546
def _osbap_interpolate():
    src = OSBAP_TREASURY.read_text()
    fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "interpolate_tret")
    ns = {"np": np, "pd": pd}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(OSBAP_TREASURY), "exec"), ns)
    return ns["interpolate_tret"]


@pytest.mark.skipif(not OSBAP_TREASURY.exists(), reason="OSBAP repository not on disk")
def test_546_interpolation_equals_osbap():
    import sys
    sys.path.insert(0, str(RP))
    import build_tret_formation as B
    rng = np.random.default_rng(0)
    dates = pd.date_range("2005-01-31", periods=6, freq="ME")
    wide = pd.DataFrame(rng.normal(0, 0.01, (6, 8)), index=dates, columns=B.TERMS)
    wide.iloc[2, 3] = np.nan                     # a missing bracket: one-sided fallback
    pairs = pd.DataFrame({"date": rng.choice(dates, 400), "mod_dur": np.round(rng.uniform(0, 35, 400), 2)})
    pairs.loc[:5, "mod_dur"] = [0.05, 1 / 12, 30.0, 31.2, np.nan, 5.0]
    want = _osbap_interpolate()(pairs.drop_duplicates().reset_index(drop=True), wide)
    got = B.interpolate(want["date"], want["mod_dur"].to_numpy(), wide)
    assert np.allclose(got, want["tret"].to_numpy(), atol=1e-15, equal_nan=True)


def test_546_built_file_reproduces_shipped_hedge_and_uses_previous_month():
    f = ROOT / "data/tret_formation.parquet"
    if not f.exists():
        pytest.skip("run python3 reference_pipeline/build_tret_formation.py")
    t = pd.read_parquet(f)
    have = t["tret"].notna()
    assert ((t.loc[have, "tret_rebuilt"] - t.loc[have, "tret"]).abs() < 1e-7).mean() >= 0.999
    d = pd.read_parquet(ROOT / "data/mmn_price_based_signals_2025.parquet", columns=["cusip", "date", "md_dur_mmn"])
    s = t.dropna(subset=["md_dur_prev"]).sample(2000, random_state=1)
    prev = s[["cusip"]].assign(date=pd.to_datetime(s["date"]) + pd.offsets.MonthEnd(0) - pd.offsets.MonthEnd(1))
    d["date"] = pd.to_datetime(d["date"]) + pd.offsets.MonthEnd(0)
    m = prev.merge(d, on=["cusip", "date"], how="left")
    assert np.allclose(m["md_dur_mmn"].to_numpy(dtype=float), s["md_dur_prev"].to_numpy(dtype=float), equal_nan=True)


def test_546_primary_replaces_tret_right_after_loading():
    src = (RP / "pipeline.py").read_text()
    assert 'hedge: str = "formation"' in src and '"--hedge", choices=list(HEDGES), default="formation"' in src
    load = src.index("df = _pq.read_table(DATA_PATH, columns=base_cols).to_pandas()")
    swap = src.index('df["tret"] = df.pop("tret_f")')
    first_use = src.index('df["tret"]', load)
    assert load < swap and first_use >= src.index("if _hedge_used == \"formation\":", load), "tret is used before the hedge is replaced"
    assert '"hedge": hedge, "hedge_used": _hedge_used' in src            # the results record the hedge actually applied


# ---------------------------------------------------------------- 547
def test_547_no_builder_falls_back_to_the_header_sic():
    hits = []
    for f in sorted(RP.glob("*.py")):
        code = _code_only(f)
        if re.search(r"fillna \( a \[ \"sic\" \] \)", code) or re.search(r"sic_eff \" \] = a \[ \"sic \"", code):
            hits.append(f.name)
    assert not hits, f"header-SIC fallback in {hits}"
    code = _code_only(RP / "build_accounting_chars.py")
    assert 'a [ "sic_eff" ] = a [ "sich" ] . fillna ( a [ "siccd" ] )' in code
    assert '~ a [ "sic_known" ] , np . nan' in code            # unknown branch: no Profitability


# ---------------------------------------------------------------- 548
def test_548_call_schedule_never_reads_next_call_date():
    for f in sorted(RP.glob("*.py")):
        assert "next_call_date" not in _code_only(f), f"{f.name} reads next_call_date"


# ---------------------------------------------------------------- dated industries
def test_555_every_industry_demeaning_uses_the_dated_industry():
    """Every builder that groups by ff17num or ff30num (OSBAP's undated FISD industry) first replaces them with the dated
    industry (build_industry_dated.dated_industry), before the first grouping."""
    users = []
    for f in sorted(RP.glob("*.py")):
        if f.name == "build_industry_dated.py":
            continue
        code = _code_only(f)
        if re.search(r'"ff(17|30)num"', code):
            users.append(f.name)
            assert "dated_industry (" in code, f"{f.name} groups by OSBAP's undated industry"
            src = f.read_text()
            call = src.index("dated_industry(", src.index("def main"))
            for g in re.finditer(r'_demean\w*\(\s*\w+, "ff(17|30)num"', src):
                assert g.start() > call, f"{f.name}: an industry demeaning before the dated industry is applied"
    assert {"build_momentum_derived.py", "build_momentum_variants.py", "build_kp2022_chars.py"} <= set(users)


def test_555_dated_industry_file_is_dated():
    f = ROOT / "data/industry_dated.parquet"
    if not f.exists():
        pytest.skip("run python3 reference_pipeline/build_industry_dated.py")
    d = pd.read_parquet(f, columns=["cusip", "ff17_dated"]).dropna()
    assert (d.groupby("cusip", observed=True).ff17_dated.nunique() > 1).sum() > 0     # the industry can change over time


# ---------------------------------------------------------------- dated link corrections
def test_558_dated_link_corrections_hold_in_the_link_file():
    """Every 'dated:' override in docs/link_overrides.csv: in its months no bond of its issuer code carries the permno it names
    as wrong (tools/link_dated_check_2026_11_04.py does the same with a report)."""
    f = ROOT / "data/bond_firm_link.parquet"
    if not f.exists():
        pytest.skip("run python3 reference_pipeline/build_bond_firm_link.py")
    ov = pd.read_csv(ROOT / "docs/link_overrides.csv", dtype={"cusip6": "string"})
    ov = ov[ov.label.str.startswith("dated:")]
    assert len(ov) == 9
    lk = pd.read_parquet(f, columns=["cusip", "date", "permno"])
    lk["date"] = pd.to_datetime(lk["date"]) + pd.offsets.MonthEnd(0)
    c6 = lk["cusip"].astype(str).str[:6]
    for r in ov.itertuples():
        m = c6.eq(r.cusip6)
        if pd.notna(r.from_date):
            m &= lk.date >= pd.Timestamp(r.from_date)
        if pd.notna(r.before_date):
            m &= lk.date < pd.Timestamp(r.before_date)
        assert m.sum() > 0, r.label
        assert not (lk.loc[m, "permno"] == r.permno).any(), r.label
