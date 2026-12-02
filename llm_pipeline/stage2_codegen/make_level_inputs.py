"""Build the inputs and the grader's targets of stage two's levels L2 to L4, for one oracle.

Needs the oracle's dumps of chain J (tools/run_chain_2026_10_22_stage2_j.sh runs pipeline.py --dump-oos --dump-prepared for both
oracles) and the L1 targets (make_l1_inputs.py, make_l1_inputs_o2.py). Writes data/stage2_levels/<oracle>/<level>/inputs/ (mounted
read-only into the sandbox), .../targets/ (never mounted) and data/stage2_levels/<oracle>/schema.json (columns, types, row counts;
no data values; the server serves it). Contracts: llm_pipeline/stage2_codegen/levels.py.

Self-checks, printed and asserted: no input file holds a graded output column; the L2 characteristic file covers every
bond-month of the prepared panel; every L1 target equals, after its lag, the value the oracle ranks (by value, from the
--dump-prepared file _prepared_unranked.parquet; tools/check_l1_targets_vs_prepared_2026_10_22.py --exact).

Run from the project root after chain J (about 2 to 5 minutes, memory about 6 GB):
    python3 llm_pipeline/stage2_codegen/make_level_inputs.py --oracle oracle_1
    python3 llm_pipeline/stage2_codegen/make_level_inputs.py --oracle oracle_2
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from llm_pipeline.stage2_codegen.contract import L1, target_path_name  # noqa: E402
from llm_pipeline.stage2_codegen.levels import (BASE_COLS, BASE_COLS_O2, CHAR_COLS, CONTRACT, L2_GRADED, L4_SERIES,  # noqa: E402
                                                 RETURN_COLS, level_dir)

DATA = ROOT / "data"
L1_IN = DATA / "stage2_l1" / "inputs"
L1_TG = {"oracle_1": DATA / "stage2_l1" / "targets", "oracle_2": DATA / "stage2_l1" / "targets_o2"}
STEM = {"oracle_1": "results/reference_run_full",
        # Oracle 2 at KPP's 50 bp (its 20 bp run is a comparison run)
        "oracle_2": "results/reference_run_full_kp2022_universe_kp22w005_r14s_s2dkp_jf"}
SPREAD = {"oracle_1": ("oracle_oas.parquet", {"oas": "oas", "spread_dur": "spread_dur"}),
          "oracle_2": ("oracle_spread_o2.parquet", {"jf_spr": "oas", "jf_dur": "spread_dur"})}
FORBIDDEN = {"L2": set(RETURN_COLS) | {"t_idx", "e_idx"}, "L3": {"fitted", "expected", "predicted"},
             "L4": set(L4_SERIES) | {"ls_net_19bp", "tangency_net_19bp"}}


def keys(df: pd.DataFrame, col: str = "date") -> pd.DataFrame:
    df = df.copy()
    if "cusip" in df:
        df["cusip"] = df["cusip"].astype("string").str.strip().str.upper().astype(str)
    df[col] = pd.to_datetime(df[col].astype(str)) + pd.offsets.MonthEnd(0)
    return df


def save(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".csv":
        df.to_csv(path, index=False, float_format="%.10g")
    else:
        df.to_parquet(path, index=False, compression="zstd")
    print(f"  {path.relative_to(ROOT)}: {len(df):,} rows, {len(df.columns)} columns", flush=True)


def build(oracle: str) -> None:
    t0 = time.time()
    stem = ROOT / STEM[oracle]
    need = [Path(f"{stem}_prepared_panel.parquet"), Path(f"{stem}_prepared_unranked.parquet"), Path(f"{stem}_oos_fit.parquet"),
            Path(f"{stem}_oos_gammas.parquet"), Path(f"{stem}_oos_predictions.parquet"), Path(f"{stem}_factors_oos.csv"),
            Path(f"{stem}_oos_train_factors.parquet"), Path(f"{stem}_monthly.csv"), Path(f"{stem}_gamma_in_sample.csv"),
            Path(f"{stem}_factors_in_sample.csv"), Path(f"{stem}.json")]
    missing = [str(p.relative_to(ROOT)) for p in need if not p.exists()]
    if missing:
        raise SystemExit("run chain J first (pipeline.py --dump-oos --dump-prepared); missing: " + ", ".join(missing))

    print(f"{oracle}: L2 (preparation)", flush=True)
    d2 = level_dir(oracle, "L2")
    base = pq.read_table(DATA / "main_panel_2025.parquet", columns=BASE_COLS_O2 if oracle == "oracle_2" else BASE_COLS).to_pandas()
    base = keys(base)
    if oracle == "oracle_1":       # the hedge set at the beginning of the month (build_tret_formation.py)
        tf = keys(pq.read_table(DATA / "tret_formation.parquet", columns=["cusip", "date", "tret_f"]).to_pandas())
        base = base.merge(tf, on=["cusip", "date"], how="left", validate="one_to_one")
        base["tret"] = base.pop("tret_f")
    save(base, d2 / "inputs" / "base.parquet")
    chars = base[["cusip", "date"]].drop_duplicates()
    for row in sorted(L1):
        t = keys(pd.read_parquet(L1_TG[oracle] / target_path_name(row, oracle)))
        chars = chars.merge(t.drop_duplicates(["cusip", "date"]).rename(columns={"value": L1[row][2]}), on=["cusip", "date"],
                            how="left")
    f, ren = SPREAD[oracle]
    sp = keys(pd.read_parquet(L1_IN / f, columns=["cusip", "date", *ren])).rename(columns=ren).drop_duplicates(["cusip", "date"])
    chars = chars.merge(sp, on=["cusip", "date"], how="left")
    assert list(chars.columns) == ["cusip", "date", *CHAR_COLS], list(chars.columns)
    save(chars, d2 / "inputs" / "chars.parquet")
    if oracle == "oracle_1":                         # pipeline.py, universe kpp_index: the same two FISD reads
        ct = (pd.read_parquet(DATA / "fisd_chars.parquet", columns=["cusip", "coupon_type"])
              .assign(cusip=lambda x: x["cusip"].astype("string").str.strip().str.upper().astype(str)).dropna()
              .drop_duplicates("cusip"))
        iss = pd.read_parquet(DATA / "FISD_Mergent" / "fisd_mergedissue.parquet",
                              columns=["complete_cusip", "offering_date", "maturity", "private_placement", "rule_144a"])
        iss["cusip"] = iss.pop("complete_cusip").astype("string").str.strip().str.upper().astype(str)
        save(ct.merge(iss.drop_duplicates("cusip"), on="cusip", how="outer"), d2 / "inputs" / "fisd_universe.parquet")
        # the values known at ICE's lock-out date of each formation month
        ice = pd.read_parquet(DATA / "ice_universe_inputs.parquet",
                              columns=["cusip", "fdate", "lockout", "comp_lo", "amt_lo", "in_default_lo"])
        ice = keys(ice.rename(columns={"fdate": "date", "comp_lo": "composite_rating", "amt_lo": "amount_outstanding",
                                       "in_default_lo": "in_default", "lockout": "lockout_date"}))
        save(ice, d2 / "inputs" / "ice_universe.parquet")
    prep = keys(pd.read_parquet(f"{stem}_prepared_panel.parquet"))
    save(prep[["cusip", "date", *L2_GRADED]], d2 / "targets" / "prepared_panel.parquet")
    cover = prep[["cusip", "date"]].merge(chars[["cusip", "date"]], on=["cusip", "date"], how="left", indicator=True)
    assert (cover["_merge"] == "both").all(), "chars.parquet does not cover every bond-month of the prepared panel"

    print(f"{oracle}: L3 (estimation)", flush=True)
    d3 = level_dir(oracle, "L3")
    save(prep[["cusip", "date", *CHAR_COLS, *RETURN_COLS]], d3 / "inputs" / "prepared_panel.parquet")
    fit = keys(pd.read_parquet(f"{stem}_oos_fit.parquet"))
    exp = keys(pd.read_parquet(f"{stem}_oos_predictions.parquet", columns=["cusip", "date", "expected"]))
    fit = fit.merge(exp.drop_duplicates(["cusip", "date"]), on=["cusip", "date"], how="left")   # the expected-return grade
    assert fit["expected"].notna().all(), "an out-of-sample bond-month has no expected return"
    save(fit, d3 / "targets" / "oos_fit.parquet")
    save(pd.read_parquet(f"{stem}_oos_gammas.parquet"), d3 / "targets" / "gammas.parquet")
    # KPP Table III: the in-sample fitted values of the oracle's whole-sample fit (its Gamma and factor files)
    gis = pd.read_csv(f"{stem}_gamma_in_sample.csv", index_col=0)
    fis = pd.read_csv(f"{stem}_factors_in_sample.csv", index_col=0)
    fis.index = pd.to_datetime(fis.index.astype(str)) + pd.offsets.MonthEnd(0)
    zis = prep.assign(const=1.0)[list(gis.index)].to_numpy(float)
    fit_is = ((zis @ gis.to_numpy(float)) * fis.loc[prep["date"]].to_numpy(float)).sum(axis=1)
    save(prep[["cusip", "date"]].assign(actual=prep["r_dts"].to_numpy(float), fitted=fit_is), d3 / "targets" / "in_sample_fit.parquet")
    gl_is = gis.rename_axis("instrument").reset_index().melt(id_vars="instrument", var_name="factor", value_name="gamma")
    gl_is["factor"] = gl_is["factor"].str.lstrip("f").astype(int)
    save(gl_is, d3 / "targets" / "in_sample_gammas.parquet")             # KPP Table IX

    print(f"{oracle}: L4 (strategy)", flush=True)
    d4 = level_dir(oracle, "L4")
    oos = keys(pd.read_parquet(f"{stem}_oos_predictions.parquet")).rename(columns={"predicted": "fitted"})
    save(oos[["cusip", "date", "actual", "fitted", "expected", "r_exc", "scale_den"]], d4 / "inputs" / "oos_predictions.parquet")
    fo = pd.read_csv(f"{stem}_factors_oos.csv")
    fo = keys(fo.rename(columns={fo.columns[0]: "date"}))
    save(fo, d4 / "inputs" / "factors_oos.parquet")
    save(keys(pd.read_parquet(f"{stem}_oos_train_factors.parquet")), d4 / "inputs" / "train_factors.parquet")
    # the tangency net series needs the bond weights, so L4 reads the refit Gammas and the prepared panel
    save(pd.read_parquet(d3 / "targets" / "gammas.parquet"), d4 / "inputs" / "gammas.parquet")
    save(pd.read_parquet(d3 / "inputs" / "prepared_panel.parquet"), d4 / "inputs" / "prepared_panel.parquet")
    mon = keys(pd.read_csv(f"{stem}_monthly.csv"), "month")
    save(mon[["month", *L4_SERIES]], d4 / "targets" / "monthly.csv")
    # KPP Table VIII: the oracle's smoothing grid of both portfolios
    res = json.loads(Path(f"{stem}.json").read_text())
    sm = [{"portfolio": p, "gamma": float(g), "gross_sharpe": v["gross_sharpe"], "net_sharpe": v["net_sharpe_scaled_weights"],
           "turnover": v["turnover_kpp_scaled_weights"]}
          for p, key in (("spread", "gamma_sweep"), ("tangency", "tangency_gamma_sweep")) for g, v in sorted(res[key].items(), key=lambda x: float(x[0]))]
    save(pd.DataFrame(sm), d4 / "targets" / "smoothing.csv")
    # No estimation refit: reconstruct and reconcile the held portfolios from the saved L4 inputs.
    from llm_pipeline.stage2_codegen.portfolio_weights import build_reference
    build_reference(d4, d4 / "targets")

    print("self-checks", flush=True)
    schema = {}
    for lv in ("L2", "L3", "L4"):
        schema[lv] = {}
        for p in sorted((level_dir(oracle, lv) / "inputs").iterdir()):
            s = pq.read_schema(p)
            bad = FORBIDDEN[lv] & set(s.names)
            assert not bad, f"{lv} input {p.name} holds output columns {sorted(bad)}"
            schema[lv][p.name] = {"columns": {n: str(s.field(n).type) for n in s.names}, "rows": pq.ParquetFile(p).metadata.num_rows}
        # the level schemas carry the same notes as the L1 data contract
        from llm_pipeline.stage2_codegen.schema_notes import annotate
        schema[lv] = annotate(schema[lv], level_dir(oracle, lv) / "inputs")
        assert sorted(schema[lv]) == sorted(CONTRACT[lv]["inputs"][oracle]), (lv, sorted(schema[lv]))
    print("  no input file holds an output column; the input files are the contract's", flush=True)
    r = subprocess.run([sys.executable, str(ROOT / "tools" / "check_l1_targets_vs_prepared_2026_10_22.py"), "--oracle", oracle,
                        "--prepared", f"{STEM[oracle]}_prepared_panel.parquet", "--exact"], capture_output=True, text=True, cwd=ROOT)
    print("  " + "\n  ".join(r.stdout.strip().splitlines()[-3:]), flush=True)
    assert r.returncode == 0 and "below 99.9 percent: none" in r.stdout, "an L1 target differs from what the oracle ranks"
    (DATA / "stage2_levels" / oracle / "schema.json").write_text(json.dumps(schema, indent=1))
    print(f"{oracle}: schema.json written; finished in {(time.time() - t0) / 60:.1f} minutes", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage two: the inputs and targets of levels L2 to L4 for one oracle.")
    ap.add_argument("--oracle", required=True, choices=["oracle_1", "oracle_2"])
    build(ap.parse_args().oracle)


if __name__ == "__main__":
    main()
