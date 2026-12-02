"""Build the L1 input files and the grader's targets for stage two.

Inputs (data/stage2_l1/inputs/): the raw source tables, restricted to the columns and rows the oracle's builders read
(build_monthly_chars, build_fisd_chars, build_equity_chars, build_accounting_chars, build_momentum_derived,
build_derived_spread_chars, build_vix_beta), saved as parquet with the raw column names so generated code reads them fast;
plus the oracle's own outputs of earlier steps (oracle_*.parquet) where a characteristic is defined from another one.
Targets (data/stage2_l1/targets/): one parquet per generated characteristic, columns cusip, date (month end), value, from the
oracle's built files of tag oracle-v1.2. Never mounted into the generator's sandbox.
schema.json: for every input file its columns, dtypes and row count; no data values (the server serves this).

Run from the project root, in the project's conda environment (about 10 to 20 minutes, memory about 8 GB):
    python3 llm_pipeline/stage2_codegen/make_l1_inputs.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from llm_pipeline.stage2_codegen.contract import L1, target_name  # noqa: E402

DATA = ROOT / "data"
OUT = DATA / "stage2_l1"
IN, TG = OUT / "inputs", OUT / "targets"
FISD = DATA / "FISD_Mergent"


def month_end(s):
    return pd.to_datetime(s) + pd.offsets.MonthEnd(0)


def save(df: pd.DataFrame, name: str) -> None:
    df.to_parquet(IN / name, index=False, compression="zstd")
    print(f"  {name}: {len(df):,} rows, {len(df.columns)} columns", flush=True)


def read_csv_cols(path: Path, cols, extra=None):
    want = set(cols) | ({extra} if extra else set())
    return pd.read_csv(path, usecols=lambda c: c in want, low_memory=False)


def row26_floor(keys: pd.DataFrame) -> pd.DataFrame:
    """Oracle 1's row 26 as the primary uses it: on the
    given keys, pipeline.spread_to_d2d_floor of the built oas (oas_chars.parquet) and d2d (accounting_chars.parquet) at month t,
    before the lag, as the pipeline computes it at [1a]."""
    sys.path.insert(0, str(ROOT / "reference_pipeline"))
    from pipeline import spread_to_d2d_floor
    k = keys.copy()
    for f, c in (("oas_chars.parquet", "oas"), ("accounting_chars.parquet", "d2d")):
        x = pq.read_table(DATA / f, columns=["cusip", "date", c]).to_pandas().drop_duplicates(["cusip", "date"])
        k = k.merge(x, on=["cusip", "date"], how="left")
    assert len(k) == len(keys)
    return k.assign(value=spread_to_d2d_floor(k, "oas", "d2d"))[["cusip", "date", "value"]]


def main() -> None:
    t0 = time.time()
    IN.mkdir(parents=True, exist_ok=True)
    TG.mkdir(parents=True, exist_ok=True)
    print("panel", flush=True)
    panel = pq.read_table(DATA / "main_panel_2025.parquet",
                          columns=["cusip", "date", "ret_vw", "tret", "age", "fce_val", "ff17num", "ff30num", "country"]).to_pandas()
    # the industry codes are the dated Fama-French industries, not OSBAP's
    # undated FISD-based ff17num and ff30num (reference_pipeline/build_industry_dated.py)
    _ind = pq.read_table(DATA / "industry_dated.parquet", columns=["cusip", "date", "ff17_dated", "ff30_dated"]).to_pandas()
    _ind["_k"] = _ind.pop("cusip").astype(str)
    panel["_k"] = panel["cusip"].astype(str)             # a temporary key: panel's cusip keeps its category type (schema note)
    panel = panel.merge(_ind, on=["_k", "date"], how="left", validate="one_to_one").drop(columns="_k")
    panel["ff17num"] = panel.pop("ff17_dated"); panel["ff30num"] = panel.pop("ff30_dated")
    save(panel, "panel.parquet")
    print("link", flush=True)
    link = pq.read_table(DATA / "bond_firm_link.parquet", columns=["cusip", "date", "gvkey", "permno", "permco"]).to_pandas()
    save(link, "link.parquet")
    print("FISD", flush=True)
    save(pq.read_table(FISD / "fisd_mergedissue.parquet",
                       columns=["complete_cusip", "issue_id", "coupon", "coupon_type", "interest_frequency", "offering_date",
                                "maturity"]).to_pandas(), "fisd_issue.parquet")
    save(pq.read_table(FISD / "fisd_ratings.parquet", columns=["issue_id", "rating", "rating_date", "rating_type"]).to_pandas(),
         "fisd_ratings.parquet")

    print("CRSP monthly (rows of linked PERMNOs and PERMCOs, as build_equity_chars reads them)", flush=True)
    need = set(link["permno"].dropna().astype(int))
    need_pc = set(link["permco"].dropna().astype(int))
    keep = []
    for f in [DATA / "CRSP Quarterly Update Stock - Version 2 Monthly Stock File .csv"] + sorted(DATA.glob("*Monthly Stock File*extra*.csv")):
        cols = pd.read_csv(f, nrows=0).columns
        use = (["PERMNO", "PERMCO", "MthCalDt", "MthCap", "MthRet"] + (["SecurityType"] if "SecurityType" in cols else [])
               + (["SICCD"] if "SICCD" in cols else []))          # CRSP's dated industry code
        for ch in pd.read_csv(f, usecols=use, chunksize=500_000):
            ch = ch[ch["PERMNO"].isin(need) | ch["PERMCO"].isin(need_pc)]
            if "SecurityType" not in ch.columns:
                ch["SecurityType"] = pd.NA
            ch["source_file"] = f.name
            if len(ch):
                keep.append(ch)
    save(pd.concat(keep, ignore_index=True), "crsp_monthly.parquet")
    print("CRSP daily (linked PERMNOs)", flush=True)
    keep = []
    for f in [DATA / "CRSPQuarterly UpdateStock - Version 2 Daily Stock File.csv"] + sorted(DATA.glob("*Daily Stock File*extra*.csv")):
        for ch in pd.read_csv(f, usecols=["PERMNO", "DlyCalDt", "DlyRet"], chunksize=2_000_000):
            ch = ch[ch["PERMNO"].isin(need)]
            if len(ch):
                keep.append(ch)
    save(pd.concat(keep, ignore_index=True), "crsp_daily.parquet")
    save(pd.read_csv(DATA / "CRSP Daily Stock Market Indexes (NYSE:AMEX:NASDAQ:ARCA).csv", usecols=["dlycaldt", "vwretd"]),
         "crsp_index_daily.parquet")

    print("Compustat (the columns build_accounting_chars reads; the D1 files carry the reporting currency)", flush=True)
    acols = ["GVKEY", "datadate", "fyear", "at", "ceq", "che", "cogs", "dlc", "dltt", "dp", "ebitda", "ib", "invt", "lt", "mib",
             "pstk", "pstkl", "pstkrv", "revt", "sale", "seq", "xt", "sic", "sich",
             "LPERMNO", "LINKPRIM", "LINKDT", "LINKENDDT"]     # the CCM link at datadate, for CRSP's SICCD
    qcols = ["GVKEY", "datadate", "fyearq", "fqtr", "rdq", "atq", "revtq", "niq", "dlcq", "dlttq", "saleq", "cogsq", "oibdpq",
             "seqq", "ceqq", "pstkq", "pstkrq", "mibq", "cheq", "invtq", "ltq"]
    bcols = ["GVKEY", "datadate", "fyear", "tcoe", "tcor", "dp"]
    save(read_csv_cols(DATA / "CRSP:Compustat Merged - Fundamentals Annual(vol3).csv", acols), "ccm_annual.parquet")
    save(read_csv_cols(DATA / "CCM Fundamentals Annual(D1_44_GVKEY).csv", acols, "curncd"), "ccm_annual_d1.parquet")
    save(read_csv_cols(DATA / "CRSP:Compustat Merged Database - Fundamentals Quarterly(vol2).csv", qcols), "ccm_quarterly.parquet")
    save(read_csv_cols(DATA / "CCM Fundamentals Quarterly(D1_44_GVKEY).csv", qcols, "curncdq"), "ccm_quarterly_d1.parquet")
    save(read_csv_cols(DATA / "CRSP:Compustat Merged Database - Bank Annual.csv", bcols), "ccm_bank.parquet")
    save(read_csv_cols(DATA / "CCM Bank Annual(D1_44_GVKEY).csv", bcols, "curcd"), "ccm_bank_d1.parquet")
    save(pd.read_csv(DATA / "Compustat Exchange Rates Monthly(CAD USD GBP).csv", usecols=["datadate", "tocurm", "fromcurm", "exratm"]),
         "fx_monthly.parquet")
    for src, dst in (("F-F_Research_Data_Factors 2.csv", "ff_factors.csv"), ("VIX_History.csv", "vix_history.csv")):
        (IN / dst).write_bytes((DATA / src).read_bytes())
        print(f"  {dst}: copied", flush=True)

    print("oracle outputs served as inputs (earlier steps of a definition)", flush=True)
    save(pq.read_table(DATA / "equity_chars.parquet", columns=["cusip", "date", "mcap", "sd_E", "mu_E"]).to_pandas(), "oracle_equity.parquet")
    save(pq.read_table(DATA / "monthly_window_chars.parquet", columns=["cusip", "date", "mom6_m"]).to_pandas(), "oracle_mom6.parquet")
    save(pq.read_table(DATA / "fisd_chars.parquet", columns=["cusip", "date", "rating"]).to_pandas(), "oracle_rating.parquet")
    save(pq.read_table(DATA / "oas_chars.parquet", columns=["cusip", "date", "oas", "spread_dur"]).to_pandas(), "oracle_oas.parquet")
    save(pq.read_table(DATA / "accounting_chars.parquet", columns=["cusip", "date", "d2d", "pd_naive"]).to_pandas(), "oracle_d2d.parquet")
    save(pq.read_table(DATA / "def_term.parquet").to_pandas(), "oracle_def_term.parquet")

    print("targets (the oracle's built columns; never mounted for the generator)", flush=True)
    for row, (name, f, col, _inputs) in L1.items():
        t = pq.read_table(DATA / f, columns=["cusip", "date", col]).to_pandas().rename(columns={col: "value"})
        if row == 26:                # the primary's row 26 is pipeline.spread_to_d2d_floor, set at [1a]
            t = row26_floor(t[["cusip", "date"]])
        t["cusip"] = t["cusip"].astype(str)
        t["date"] = month_end(t["date"])
        t["value"] = pd.to_numeric(t["value"], errors="coerce").astype("float64")
        # every answer file holds panel bond-months only (row 29's file would hold 1,170,111 others)
        _pk = pq.read_table(IN / "panel.parquet", columns=["cusip", "date"]).to_pandas()
        _pk = set(zip(_pk["cusip"].astype(str), pd.to_datetime(_pk["date"]).dt.to_period("M")))
        t = t[[k in _pk for k in zip(t["cusip"], pd.to_datetime(t["date"]).dt.to_period("M"))]].reset_index(drop=True)
        t.to_parquet(TG / target_name(row), index=False, compression="zstd")
        print(f"  row {row:2d} {name}: {len(t):,} rows, {t['value'].notna().sum():,} non-missing", flush=True)

    schema = {}
    for p in sorted(IN.iterdir()):
        if p.suffix == ".parquet":
            s = pq.read_schema(p)
            schema[p.name] = {"columns": {n: str(s.field(n).type) for n in s.names}, "rows": pq.ParquetFile(p).metadata.num_rows}
        else:
            schema[p.name] = {"columns": "raw CSV file, copied unchanged; read its header", "rows": None}
    from llm_pipeline.stage2_codegen.schema_notes import annotate   # the notes are never dropped
    schema = annotate(schema, IN)
    (OUT / "schema.json").write_text(json.dumps(schema, indent=1))
    print(f"schema.json written; finished in {(time.time() - t0) / 60:.1f} minutes")


if __name__ == "__main__":
    main()
