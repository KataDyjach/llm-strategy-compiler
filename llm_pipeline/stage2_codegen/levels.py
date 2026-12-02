"""The data contracts of stage two's levels L2 to L5, with the same element rule at every level.

Each level starts from the ORACLE's output of the level before and is graded against the oracle's output of its own level
(docs/stage2_architecture.md section 4). The inputs and targets are made by make_level_inputs.py from the oracle's dumps of
chain J (pipeline.py --dump-prepared --dump-oos), one set per oracle, under data/stage2_levels/<oracle>/<level>/.
  L2 preparation: from the base panel and the 29 characteristic columns at month t (the 27 L1 targets plus the served spread
     and duration), the prepared panel: lag, filters, universe, complete case, return construction and scaling, rank
     standardisation, months kept.
  L3 estimation: from the oracle's prepared panel, the expanding-window out-of-sample IPCA (monthly refit):
     fitted values, expected returns, the factor realisations, the training factor histories and every refit's Gamma.
  L4 strategy: from the oracle's out-of-sample files, the quintile spread portfolio (gross, net of 19 bp on scaled weights,
     turnover) and the tangency portfolio, month by month.
  L5 end to end: no new code; the generated modules of one run chained (run_levels.py chain): the generated L1 modules, the served rows' columns taken from the oracle (SERVED_ROWS) (each
     characteristic built from another reads the GENERATED upstream column, not the oracle's), then L2, L3, L4; graded as L4.
No input file holds a target column (tests/test_levels_2026_10_22.py checks the names).
"""
from __future__ import annotations

from pathlib import Path

from llm_pipeline.stage2_codegen.contract import L1

ROOT = Path(__file__).resolve().parents[2]
LEVEL_DIR = ROOT / "data" / "stage2_levels"
LEVELS = ("L2", "L3", "L4")

# the 29 characteristic columns of the prepared panel: the 27 L1 targets (25 generated under Oracle 1, 24 under Oracle 2; rows 1
# and 3 served), then Spread and Duration (served)
CHAR_COLS = [L1[r][2] for r in sorted(L1)] + ["oas", "spread_dur"]
RETURN_COLS = ["r_dts", "r_exc", "scale_den"]
L2_GRADED = CHAR_COLS + RETURN_COLS
L4_SERIES = ["ls_gross", "ls_net_19bp_scaled_weights", "ls_turnover_raw_scaled_weights", "tangency_gross",
             "tangency_net_19bp_scaled_weights"]
BASE_COLS = ["cusip", "date", "country", "ret_vw", "tret", "md_dur", "cs", "ret_type"]       # pipeline.BASE_COLS
BASE_COLS_O2 = BASE_COLS + ["144a"]                     # Oracle 2's universe reads the 144A flag (pipeline.py, kp2022_universe)
ROWS_SAME = (2, 3, 22)                                   # the same in both oracles (the resolution layer's 'oracles' block)

_COMMON = (" Read inputs only from /inputs and write only to /output; there is no network. Use only numpy, pandas, pyarrow and "
           "scipy{extra}. Do not print data values. Dates are month ends (datetime64); cusip is the 9-character bond CUSIP as "
           "in the inputs.")

CONTRACT = {
    "L2": {
        "title": "the preparation of the panel",
        "sections": ["data_specification", "return_construction", "characteristic_standardisation"],
        "inputs": {"oracle_1": ["base.parquet", "chars.parquet", "fisd_universe.parquet", "ice_universe.parquet"],
                   "oracle_2": ["base.parquet", "chars.parquet"]},
        "output": ("Write /output/prepared_panel.parquet: one row per bond-month that enters the estimation, with columns cusip, "
                   "date, the 29 characteristic columns of chars.parquet (same names) standardised as the specification says, "
                   "and r_dts (the return the model explains, scaled), r_exc (the unscaled credit excess return) and scale_den "
                   "(the scaling denominator, so r_dts = r_exc / scale_den). chars.parquet holds each characteristic at month t "
                   "as built, before any lag; the lags, the filters and the standardisation are those of the specification sections "
                   "named above. Bond age (age) and Face value (fce_val) are not listed by list_characteristics, because they are given "
                   "as input columns; get_characteristic still returns their entries. The oas and spread_dur columns of chars.parquet are the values that the Spread and Duration entries "
                   "name in oracle_oas.parquet; that file is not given at this level. fisd_universe.parquet holds one row per "
                   "cusip; base.parquet and chars.parquet hold one row per cusip and date; ice_universe.parquet (Oracle 1) holds one "
                   "row per cusip and formation month (date), with the values known at ICE's lock-out date of that month." + _COMMON.format(extra="")),
        "graded": L2_GRADED,
    },
    "L3": {
        "title": "the out-of-sample estimation",
        "sections": ["estimation", "evaluation"],
        "inputs": {"oracle_1": ["prepared_panel.parquet"], "oracle_2": ["prepared_panel.parquet"]},
        "output": ("Write six files to /output: oos_predictions.parquet (cusip, date, actual = r_dts of the month, fitted = the "
                   "fit with that month's factor realisation, expected = the expected return knowable at formation, r_exc, "
                   "scale_den), one row per bond-month predicted; factors_oos.parquet (date, f1 .. fK: each month's factor "
                   "realisation); train_factors.parquet (date, position, f1 .. fK: for each predicted month, the factor series "
                   "of the training fit used for it, position 0 = its first month); gammas.parquet (refit_month as 'YYYY-MM', the "
                   "out-of-sample month the refit predicts (the model fitted on all months before it), instrument = the "
                   "characteristic's column name or 'const', factor = 1 .. K, gamma); in_sample_fit.parquet (cusip, date, actual = r_dts, "
                   "fitted = the in-sample fit of the estimation section, from the one fit on all sample months), one row per "
                   "bond-month of prepared_panel.parquet; in_sample_gammas.parquet (instrument, factor = 1 .. K, gamma: the Gamma of "
                   "that one fit). In prepared_panel.parquet the row of month t "
                   "already carries the characteristics dated t minus one, standardised as the specification says; the file has no "
                   "constant column. The ipca package (version 0.6.7, InstrumentedPCA) is available; its fit does not accept both a "
                   "starting Gamma and starting factors in one call."
                   + _COMMON.format(extra=" and the ipca package (0.6.7, InstrumentedPCA) if you wish")),
        "graded": ["fitted", "expected (Q15)", "total R2", "Gamma_beta up to rotation"],
    },
    "L4": {
        "title": "the trading strategy",
        "sections": ["portfolio_construction", "evaluation", "estimation"],
        "inputs": {"oracle_1": ["oos_predictions.parquet", "factors_oos.parquet", "train_factors.parquet", "gammas.parquet",
                                "prepared_panel.parquet"],
                   "oracle_2": ["oos_predictions.parquet", "factors_oos.parquet", "train_factors.parquet", "gammas.parquet",
                                "prepared_panel.parquet"]},
        "output": ("Write /output/monthly.csv with one row per out-of-sample month and columns month (the month end); ls_gross "
                   "(the long-short quintile spread's gross return in the month); ls_net_19bp_scaled_weights (the spread portfolio's "
                   "net return of the month: its gross return less the transaction cost of the evaluation section, charged on the "
                   "weights in the scaled returns; empty only in a month for which the specification defines no net return); "
                   "ls_turnover_raw_scaled_weights (the sum over bonds of the absolute changes of those weights that the cost of the month "
                   "is charged on; empty exactly where the net return is empty); tangency_gross (the tangency portfolio's gross return in each "
                   "of its months); and tangency_net_19bp_scaled_weights (the tangency portfolio's net return of the month, the same cost "
                   "charged on its bond weights in the scaled returns, as the portfolio construction section defines them). The inputs, as level 3 writes them: oos_predictions.parquet (cusip, date, actual = the bond's "
                   "scaled return of the month, fitted, expected = the expected return knowable at formation, r_exc, scale_den), "
                   "one row per bond-month predicted; factors_oos.parquet (date, f1 .. fK: each month's factor realisation); "
                   "train_factors.parquet (date = the out-of-sample month it serves, position 0 = its first training month, "
                   "f1 .. fK: the factor series of the training fit used for that month, the training factor returns of the "
                   "estimation section); gammas.parquet (refit_month as 'YYYY-MM' = the out-of-sample month the refit predicts, instrument = "
                   "a characteristic's column name or 'const', factor = 1 .. K, gamma); prepared_panel.parquet (the panel level 2 "
                   "prepares: cusip, date, the 29 characteristic columns, rank-standardised, on the row of month t dated t minus "
                   "one, then r_dts, r_exc, scale_den). Also write /output/smoothing.csv with one row per portfolio "
                   "('spread', 'tangency') and each value of the smoothing parameter gamma of the portfolio construction section's "
                   "grid, and columns portfolio, gamma (the parameter's value), gross_sharpe, net_sharpe, turnover: the evaluation "
                   "section's gross and net Sharpe ratios and turnover of the smoothed portfolio." + _COMMON.format(extra="")),
        "graded": L4_SERIES,
    },
}
OUTPUT_FILES = {"L2": ["prepared_panel.parquet"],
                "L3": ["oos_predictions.parquet", "factors_oos.parquet", "train_factors.parquet", "gammas.parquet",
                       "in_sample_fit.parquet", "in_sample_gammas.parquet"],
                "L4": ["monthly.csv", "smoothing.csv"]}
SMOOTHING_COLS = ["gross_sharpe", "net_sharpe", "turnover"]   # KPP Table VIII, per portfolio and gamma; net_sharpe is on _scaled_weights
TIME_LIMIT_S = {"L1": 1800, "L2": 1800, "L3": 5400, "L4": 1800} # L3 is the monthly refit (about 10 minutes on the project machine)

# L5: the oracle_* inputs of L1 that a generated row replaces in the chain (file -> {column: row}); 'ncdf:23' is N(-d2d) of row
# 23 (pd_naive equals N(-d2d) on all 1,631,733 rows of oracle_d2d.parquet). Columns not listed (sd_E and
# mu_E of oracle_equity, the spread and duration, the DEF and TERM factors) are not generated characteristics and stay the
# oracle's.
CHAIN_SUBST = {
    "oracle_1": {"oracle_equity.parquet": {"mcap": 9}, "oracle_mom6.parquet": {"mom6_m": 12},
                 "oracle_rating.parquet": {"rating": 22}, "oracle_d2d.parquet": {"d2d": 23, "pd_naive": "ncdf:23"}},
    "oracle_2": {"oracle_rating.parquet": {"rating": 22}, "oracle_d2d_o2.parquet": {"jf_d2d": 23}},
}


def level_dir(oracle: str, level: str) -> Path:
    return LEVEL_DIR / oracle / level


def chain_order(oracle: str, rows: list[int]) -> list[int]:
    """L5: the L1 rows in an order where every row that another row reads (through CHAIN_SUBST) runs first."""
    from llm_pipeline.stage2_codegen.contract import contract_for
    con = contract_for(oracle)
    src = {f: {int(str(v).split(":")[-1]) for v in cols.values()} for f, cols in CHAIN_SUBST[oracle].items()}
    deps = {r: set().union(*[src[f] for f in con[r][3] if f in src]) - {r} for r in rows}
    order, left = [], set(rows)
    while left:
        ready = sorted(r for r in left if not (deps[r] & left))
        assert ready, f"a cycle among {sorted(left)}"
        order += ready
        left -= set(ready)
    return order
