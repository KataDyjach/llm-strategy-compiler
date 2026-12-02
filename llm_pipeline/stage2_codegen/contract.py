"""The L1 data contract of stage two.

For each of the 27 L1 characteristics (25 generated under Oracle 1, 24 under Oracle 2: SERVED_ROWS), this module names:
  - the input files the generated code may read (all under the sandbox's /inputs, read-only), built by
    llm_pipeline/stage2_codegen/make_l1_inputs.py from the same raw files and columns the oracle's builders read;
  - the output: one parquet file /output/result.parquet with columns cusip (str), date (month end), value (float),
    one row per bond-month of the bond panel for which the characteristic is defined (missing allowed);
  - the oracle's built column the grader compares against (never shown to the generator).
Rows 6 (Duration) and 18 (Spread) are not generated: the oracle's built values are served as inputs
(oracle_oas.parquet). Row 30 (Constant) has nothing to generate.

Files named oracle_*.parquet are the oracle's own outputs of an earlier step, served as inputs where a characteristic is
built from another one (KPP's definitions do this: Mom. 6m industry from Mom. 6m; Spread-to-D2D from Spread and D2D).
"""
from __future__ import annotations

PANEL = ["panel.parquet"]
ACCOUNTING = ["link.parquet", "ccm_annual.parquet", "ccm_annual_d1.parquet", "ccm_quarterly.parquet", "ccm_quarterly_d1.parquet",
              "ccm_bank.parquet", "ccm_bank_d1.parquet", "fx_monthly.parquet", "oracle_equity.parquet"]
EQUITY = ["link.parquet", "crsp_monthly.parquet", "crsp_daily.parquet", "crsp_index_daily.parquet"]
FISD = ["panel.parquet", "fisd_issue.parquet", "fisd_ratings.parquet"]

# row: (resolution-layer name, oracle built file, oracle column, input files)
L1 = {
    1: ("Bond age", "main_panel_2025.parquet", "age", ["panel.parquet", "fisd_issue.parquet"]),
    2: ("Coupon", "fisd_chars.parquet", "coupon", FISD),
    3: ("Face value", "main_panel_2025.parquet", "fce_val", PANEL),
    4: ("Book-to-price", "accounting_chars.parquet", "bp", ACCOUNTING),
    5: ("Debt-to-EBITDA", "accounting_chars.parquet", "dte", ACCOUNTING),
    7: ("Mom. 6m equity", "equity_chars.parquet", "mom6_eq", EQUITY),
    8: ("Earnings-to-price", "accounting_chars.parquet", "ep", ACCOUNTING),
    9: ("Equity market cap.", "equity_chars.parquet", "mcap", EQUITY),
    10: ("Equity volatility", "equity_chars.parquet", "eq_vol", EQUITY),
    11: ("Firm total debt", "accounting_chars.parquet", "firm_debt", ACCOUNTING),
    12: ("Mom. 6m", "monthly_window_chars.parquet", "mom6_m", PANEL),
    13: ("Mom. 6m industry", "momentum_derived.parquet", "mom6_ind", PANEL + ["oracle_mom6.parquet"]),
    14: ("Mom. 6m x ratings", "momentum_derived.parquet", "mom6_rat", PANEL + ["oracle_mom6.parquet", "oracle_rating.parquet"]),
    15: ("Book leverage", "accounting_chars.parquet", "bk_lev", ACCOUNTING),
    16: ("Market leverage", "accounting_chars.parquet", "mkt_lev", ACCOUNTING),
    17: ("Turnover volatility", "accounting_chars.parquet", "turn_vol", ACCOUNTING),
    19: ("Operating leverage", "accounting_chars.parquet", "op_lev", ACCOUNTING),
    # the financial branch's SIC fallback is CRSP's SICCD at the fiscal year end
    20: ("Profitability", "accounting_chars.parquet", "prof", ACCOUNTING + ["crsp_monthly.parquet"]),
    21: ("Profitability change", "accounting_chars.parquet", "prof_chg", ACCOUNTING + ["crsp_monthly.parquet"]),
    22: ("Rating", "fisd_chars.parquet", "rating", FISD),
    23: ("Distance-to-default", "accounting_chars.parquet", "d2d", ACCOUNTING),
    24: ("Bond skewness", "monthly_window_chars.parquet", "bond_skew_m", PANEL),
    25: ("Mom. 6m log(Spread)", "derived_spread_chars.parquet", "mom6_spread", PANEL + ["oracle_oas.parquet"]),
    26: ("Spread-to-D2D", "derived_spread_chars.parquet", "spread_to_d2d", ["oracle_oas.parquet", "oracle_d2d.parquet"]),
    27: ("Bond volatility", "monthly_window_chars.parquet", "bond_vol_m", PANEL),
    28: ("Value-at-risk", "monthly_window_chars.parquet", "var_m", PANEL),
    29: ("VIX beta", "vix_beta.parquet", "vix_beta", PANEL + ["ff_factors.csv", "vix_history.csv", "oracle_def_term.parquet"]),
}
assert len(L1) == 27

# Rows 1 (Bond age) and 3 (Face value) under Oracle 1 are the OSBAP panel's own
# columns (age, fce_val), which panel.parquet carries, so a module could copy the answer; and OSBAP counts the age to the bond's last
# trade date in the month, which the input does not hold. They are served inputs, like Spread and Duration, not
# generated rows: Oracle 1 has 25 generated rows and its pass rates count 25. Row 3 is the same in both oracles (its
# Oracle 1 run would serve Oracle 2), so it is served under Oracle 2 as well; Oracle 2's row 1 (Kelly and Pruitt's offering-month
# arithmetic) stays generated. The L1 dictionaries keep all 27 rows: the targets, the levels and the L5 chain still need the columns.
SERVED_ROWS = {"oracle_1": (1, 3), "oracle_2": (3,)}

# the value is unlagged; pipeline_lag is applied later (pipeline.py), say so once here.
OUTPUT = ("Write the result to /output/result.parquet with exactly three columns: cusip (string, the 9-character bond CUSIP as in the "
          "inputs), date (the month end of the bond-month, datetime64), value (float64; NaN where the characteristic is not defined). "
          "One row per bond-month of panel keys you can compute; bond-months you leave out count as missing. Write on each bond-month "
          "the value dated at that month itself: an entry's pipeline_lag is applied by a later step of the study, not by this module, "
          "so do not shift the values. Read inputs only from "
          "/inputs; there is no network. Use only numpy, pandas, pyarrow and scipy.")


def target_name(row: int) -> str:
    return f"row{row:02d}_{L1[row][2]}.parquet"


# Oracle 2's L1 contract. Oracle 2 follows Kelly and Pruitt (2022)'s posted file and code (the
# resolution layer's 'oracles' block and each row's oracle_2 sub-block). Rows 2, 3 and 22 are the same in both oracles; rows 6
# and 18 (Oracle 2's Macaulay duration and spread) are served as inputs, as for Oracle 1. Inputs that only
# Oracle 2 reads end in _o2 (made by llm_pipeline/stage2_codegen/make_l1_inputs_o2.py from the raw files Oracle 2's builders read).
O2_FIRM = ["link_o2.parquet", "jkp_items_annual_o2.parquet", "jkp_items_quarterly_o2.parquet", "fx_monthly.parquet",
           "crsp_monthly_o2.parquet"]
O2_RET = PANEL                                   # the credit excess return is ret_vw - tret on the panel
L1_O2 = {
    1: ("Bond age", "o2_bond.parquet", "jf_age", ["panel.parquet", "fisd_issue.parquet"]),
    2: L1[2],
    3: L1[3],
    4: ("Book-to-price", "jkp_firm_chars_o2link.parquet", "jf_bp_o2l", O2_FIRM),
    5: ("Debt-to-EBITDA", "jkp_firm_chars_o2link.parquet", "jf_dte_o2l", O2_FIRM),
    7: ("Mom. 6m equity", "o2_d2d_ind.parquet", "jf_ret61", ["link_o2.parquet", "jkp_stock_o2.parquet"]),
    8: ("Earnings-to-price", "jkp_firm_chars_o2link.parquet", "jf_ep_o2l", O2_FIRM),
    9: ("Equity market cap.", "o2_d2d_ind.parquet", "jf_me", ["link_o2.parquet", "crsp_monthly_o2.parquet"]),
    10: ("Equity volatility", "jkp_firm_chars_o2link.parquet", "jf_eq_vol_o2l", ["link_o2.parquet", "crsp_daily_o2.parquet"]),
    11: ("Firm total debt", "jkp_firm_chars_o2link.parquet", "jf_firm_debt_o2l", O2_FIRM),
    12: ("Mom. 6m", "kp2022_chars.parquet", "mom6_kp_w005", O2_RET),
    13: ("Mom. 6m industry", "o2_d2d_ind.parquet", "jf_ret61ind", ["link_o2.parquet", "jkp_stock_o2.parquet"]),
    14: ("Mom. 6m x ratings", "o2_row14.parquet", "spr_rat_o2", ["oracle_spread_o2.parquet", "oracle_rating.parquet"]),
    15: ("Book leverage", "jkp_firm_chars_o2link.parquet", "jf_bk_lev_o2l", O2_FIRM),
    16: ("Market leverage", "jkp_firm_chars_o2link.parquet", "jf_mkt_lev_o2l", O2_FIRM),
    17: ("Turnover volatility", "jkp_firm_chars_o2link.parquet", "jf_turn_vol_o2l", O2_FIRM),
    19: ("Operating leverage", "jkp_firm_chars_o2link.parquet", "jf_op_lev_o2l", O2_FIRM),
    20: ("Profitability", "jkp_firm_chars_o2link.parquet", "jf_prof_o2l", O2_FIRM),
    21: ("Profitability change", "jkp_firm_chars_o2link.parquet", "jf_prof_chg_o2l", O2_FIRM),
    22: L1[22],
    23: ("Distance-to-default", "o2_d2d_ind.parquet", "jf_d2d", ["link_o2.parquet", "crsp_monthly_o2.parquet",
                                                               "ccm_quarterly.parquet", "kp_fixed_debt_o2.parquet"]),
    24: ("Bond skewness", "kp2022_chars.parquet", "bond_skew_kp_w005", O2_RET),
    25: ("Mom. 6m log(Spread)", "o2_bond.parquet", "jf_mom6_spread_cal", PANEL + ["oracle_spread_o2.parquet"]),
    26: ("Spread-to-D2D", "o2_row14.parquet", "spr_d2d_kp_o2", ["oracle_spread_o2.parquet", "oracle_d2d_o2.parquet"]),
    27: ("Bond volatility", "kp2022_chars.parquet", "bond_vol_kp_w005", O2_RET),
    28: ("Value-at-risk", "kp2022_chars.parquet", "var_kp_w005", O2_RET),
    29: ("VIX beta", "o2_returns.parquet", "jf_vix_beta", PANEL + ["ff_factors.csv", "vix_history.csv", "oracle_def_term.parquet"]),
}
assert set(L1_O2) == set(L1)


def contract_for(oracle: str) -> dict:
    """The L1 contract of one oracle: 'oracle_1' (KPP's words) or 'oracle_2' (Kelly and Pruitt 2022)."""
    if oracle == "oracle_1":
        return L1
    if oracle == "oracle_2":
        return L1_O2
    raise ValueError(f"oracle must be oracle_1 or oracle_2, got {oracle!r}")


# the served sentences start "Construction rule: " (no name and no date in what the model reads); the short prefix also
# matches the dated form of the prefix
CONSTRUCTION_RULE_PREFIX = "Construction rule"


def strip_construction_rules(entry: dict) -> dict:
    """The source ledger_norules: a served entry less every sentence of its decisions list that starts with
    'Construction rule'; every other field unchanged."""
    out = dict(entry)
    if isinstance(out.get("decisions"), list):
        out["decisions"] = [x for x in out["decisions"] if not str(x).startswith(CONSTRUCTION_RULE_PREFIX)]
    return out


def generated_rows(oracle: str) -> list[int]:
    """The L1 rows the generator writes for one oracle: the contract's rows without SERVED_ROWS. Oracle 2's rows
    that are the same in both oracles (levels.ROWS_SAME: 2, 3, 22) are still listed here; run_l1.py leaves them out of its runs."""
    return [r for r in sorted(contract_for(oracle)) if r not in SERVED_ROWS[oracle]]


def target_path_name(row: int, oracle: str) -> str:
    """The grader's target file for one row of one oracle (Oracle 2's under data/stage2_l1/targets_o2/)."""
    return f"row{row:02d}_{contract_for(oracle)[row][2]}.parquet"
