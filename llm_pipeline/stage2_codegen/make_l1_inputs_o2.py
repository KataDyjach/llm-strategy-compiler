"""Oracle 2's L1 inputs and targets for stage two. Run AFTER make_l1_inputs.py.

Inputs (data/stage2_l1/inputs/, names ending in _o2): the raw tables Oracle 2's builders read (build_o2_link.py,
build_jkp_firm_chars.py --link o2, build_o2_d2d_ind.py, build_o2_bond.py, build_o2_row14.py, build_kp2022_chars.py), restricted to
the columns they read and to the firms of Oracle 2's link: link_o2 (data/o2_link.parquet); jkp_items_annual_o2 and
jkp_items_quarterly_o2 (the JKP Compustat items, all columns the builder reads, rows of the linked gvkeys); crsp_monthly_o2 and
crsp_daily_o2 (rows of the linked PERMNOs); jkp_stock_o2 (JKP's global stock file: eom, permno, sic, ret_6_1, every country, as the
industry mean needs); kp_fixed_debt_o2 (Kelly and Pruitt's F per PERMNO from their posted file); and Oracle 2's own outputs of
earlier steps: oracle_spread_o2 (its spread and Macaulay duration, rows 18 and 6, served as Oracle 1's are) and
oracle_d2d_o2 (row 23, which row 26 is built from).
Targets: data/stage2_l1/targets_o2/, one parquet per row (cusip, date, value) from Oracle 2's built files at tag oracle-v1.2.
schema.json is rewritten over every input file. Run from the project root in the project's conda environment (it reads the large
JKP and CRSP files; about 15 to 30 minutes, not timed):
    python3 llm_pipeline/stage2_codegen/make_l1_inputs_o2.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd
import pyarrow.dataset as ds
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "reference_pipeline"))
from llm_pipeline.stage2_codegen.contract import L1_O2, target_path_name  # noqa: E402
from build_jkp_firm_chars import A_ITEMS, Q_FLOWS, Q_STOCKS  # noqa: E402

DATA = ROOT / "data"
OUT = DATA / "stage2_l1"
IN, TG = OUT / "inputs", OUT / "targets_o2"


def save(df: pd.DataFrame, name: str) -> None:
    df.to_parquet(IN / name, index=False, compression="zstd")
    print(f"  {name}: {len(df):,} rows, {len(df.columns)} columns", flush=True)


def main() -> None:
    t0 = time.time()
    assert (IN / "panel.parquet").exists(), "run make_l1_inputs.py first"
    TG.mkdir(parents=True, exist_ok=True)
    link = pd.read_parquet(DATA / "o2_link.parquet", columns=["cusip", "date", "permno", "gvkey"])
    save(link, "link_o2.parquet")
    permnos = set(link["permno"].dropna().astype(int))
    gvkeys = set(pd.to_numeric(link["gvkey"], errors="coerce").dropna().astype(int))

    print("JKP Compustat items (the builder's columns, linked gvkeys)", flush=True)
    a_use = ["gvkey", "datadate", "fyr", "indfmt", "datafmt", "consol", "curcd"] + A_ITEMS
    q_use = (["gvkey", "datadate", "fyr", "fyearq", "fqtr", "curcdq", "indfmt", "datafmt", "consol"]
             + [c + "q" for c in Q_FLOWS + Q_STOCKS] + [c + "y" for c in Q_FLOWS])
    for src, cols, dst in ((DATA / "jkp_items_annual_2026-10-13.csv", a_use, "jkp_items_annual_o2.parquet"),
                           (DATA / "jkp_items_quarterly_2026-10-13.csv", q_use, "jkp_items_quarterly_o2.parquet")):
        keep = []
        for ch in pd.read_csv(src, usecols=lambda c, u=set(cols): c in u, low_memory=False, chunksize=500_000):
            keep.append(ch[pd.to_numeric(ch["gvkey"], errors="coerce").isin(gvkeys)])
        save(pd.concat(keep, ignore_index=True), dst)

    print("CRSP monthly and daily (Oracle 2's linked PERMNOs)", flush=True)
    keep = []
    for f in [DATA / "CRSP Quarterly Update Stock - Version 2 Monthly Stock File .csv"] + sorted(DATA.glob("Monthly Stock File(extra_*).csv")):
        for ch in pd.read_csv(f, usecols=["PERMNO", "MthCalDt", "MthCap", "MthRet"], chunksize=500_000):
            keep.append(ch[ch["PERMNO"].isin(permnos)])
    save(pd.concat(keep, ignore_index=True), "crsp_monthly_o2.parquet")
    keep = []
    for f in [DATA / "CRSPQuarterly UpdateStock - Version 2 Daily Stock File.csv"] + sorted(DATA.glob("Daily Stock File(extra_*).csv")):
        for ch in pd.read_csv(f, usecols=["PERMNO", "DlyCalDt", "DlyRet"], chunksize=2_000_000):
            keep.append(ch[ch["PERMNO"].isin(permnos)])
    save(pd.concat(keep, ignore_index=True), "crsp_daily_o2.parquet")

    print("JKP global stock file (every country: the industry mean of row 13 needs all stocks)", flush=True)
    t = ds.dataset(DATA / "jkp_global_usa_2002_2020.parquet").to_table(columns=["eom", "permno", "sic", "ret_6_1"])
    save(t.to_pandas(), "jkp_stock_o2.parquet")
    k = pd.read_csv(DATA / "kp2022_public/corp_jkp_mergedv2.csv", usecols=["PERMNO_permno", "F"])
    save(k.rename(columns={"PERMNO_permno": "permno"}), "kp_fixed_debt_o2.parquet")

    print("Oracle 2's outputs of earlier steps", flush=True)
    save(pd.read_parquet(DATA / "o2_bond.parquet", columns=["cusip", "date", "jf_spr", "jf_dur"]), "oracle_spread_o2.parquet")
    save(pd.read_parquet(DATA / "o2_d2d_ind.parquet", columns=["cusip", "date", "jf_d2d"]), "oracle_d2d_o2.parquet")

    print("targets (Oracle 2's built columns; never mounted for the generator)", flush=True)
    for row, (name, f, col, _inputs) in L1_O2.items():
        t = pd.read_parquet(DATA / f, columns=["cusip", "date", col]).rename(columns={col: "value"})
        t["cusip"] = t["cusip"].astype(str)
        t["date"] = pd.to_datetime(t["date"]) + pd.offsets.MonthEnd(0)
        t["value"] = pd.to_numeric(t["value"], errors="coerce").astype("float64")
        # every answer file holds panel bond-months only (row 29's file would hold 1,170,111 others)
        _pk = pq.read_table(IN / "panel.parquet", columns=["cusip", "date"]).to_pandas()
        _pk = set(zip(_pk["cusip"].astype(str), pd.to_datetime(_pk["date"]).dt.to_period("M")))
        t = t[[k in _pk for k in zip(t["cusip"], pd.to_datetime(t["date"]).dt.to_period("M"))]].reset_index(drop=True)
        t.to_parquet(TG / target_path_name(row, "oracle_2"), index=False, compression="zstd")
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
    print(f"schema.json rewritten; finished in {(time.time() - t0) / 60:.1f} minutes")


if __name__ == "__main__":
    main()
