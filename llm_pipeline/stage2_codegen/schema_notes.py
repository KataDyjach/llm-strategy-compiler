"""The notes of the L1 data contract (data/stage2_l1/schema.json), in one place.

make_l1_inputs.py and make_l1_inputs_o2.py rebuild schema.json from scratch (columns, types, rows). Both builders call annotate()
before they write, so a rebuild keeps the notes; tests/test_schema_notes_2026_10_23.py checks the file and the two calls.

annotate() adds, measured from the files, no data value written:
  date_conventions what every date column's dates mean
  layout / notes    the CSV layouts; what the exchange-rate file and the three Canadian-dollar files hold
  type_notes        how pandas reads every identifier column and how to match it (idtypes_contract)
  column_notes      units and meaning of the served built inputs and of the columns a model needs
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

DATECOLS = {"datadate", "rdq", "DlyCalDt", "dlycaldt", "MthCalDt", "offering_date", "maturity", "rating_date", "eom", "date"}
EVENT = {"rdq", "offering_date", "maturity", "rating_date"}
IDS = {"gvkey", "permno", "permco", "issue_id", "complete_cusip", "cusip"}
FILE_NOTES = {
    "fx_monthly.parquet": "exratm is the number of units of currency tocurm per one unit of currency fromcurm; fromcurm is GBP (the "
                          "British pound) in every row, so a rate between two other currencies is the ratio of their two exratm values",
    "ccm_annual_d1.parquet": "the annual accounts of the firms that report in Canadian dollars, in that currency (column curncd)",
    "ccm_quarterly_d1.parquet": "the quarterly accounts of the firms that report in Canadian dollars, in that currency (column curncdq)",
    "ccm_bank_d1.parquet": "the bank accounts of the firms that report in Canadian dollars, in that currency (column curcd)",
}
CSV = {"ff_factors.csv": "Kenneth French's file as published: 4 lines before the header (3 lines of notes and a blank line); the "
                         "header line ',Mkt-RF,SMB,HML,RF' leaves the key column without a name; then monthly rows keyed YYYYMM (an "
                         "integer, no day; every month from the first to the last, values padded with spaces); then a line 'Annual "
                         "Factors: January-December', the header repeated, and annual rows keyed YYYY; the last line is a copyright "
                         "notice. pandas.read_csv with default arguments stops with an error on this file; the monthly rows must be "
                         "read on their own, without the annual section. Factor values in percent",
       "vix_history.csv": "daily rows, header DATE,OPEN,HIGH,LOW,CLOSE; DATE as text MM/DD/YYYY (trading days, sorted, no "
                          "duplicates); the four prices are index levels in points, not percent changes"}
COLUMN_NOTES = {
    # level 2's inputs
    "base.parquet": {
        "ret_vw": "the bond's total return from the previous month end to this month end, in decimals",
        "tret": "the return over the same month of the US Treasury hedge matched to the bond's modified duration at the end of the "
                "previous month (the hedge set at the beginning of the month), in decimals: the Treasury return the return "
                "construction section refers to",
        "md_dur": "the bond's modified duration, in years (not used by the panel preparation of this study unless the specification "
                  "names it)",
        "cs": "the bond's credit spread, its yield minus the maturity-matched Treasury yield, annualised, in decimals (not used by the "
              "panel preparation of this study unless the specification names it)",
        "ret_type": "the kind of return: 'standard', 'trad_in_def' (traded in default) or 'default_evnt' (the month of a default event)",
        "country": "the country of issuance, as a three-letter code ('USA' for US bonds)",
        "144a": "1 if the bond is a Rule 144A issue, 0 otherwise"},
    "chars.parquet": {
        "fce_val": "Face value (row 3): the amount outstanding in units of the bond, that is in thousands of US dollars of face value",
        "age": "Bond age (row 1), in years",
        "oas": "this oracle's Spread (row 18), in decimals (0.01 is 100 basis points), the spread the screens and the scaling use",
        "spread_dur": "this oracle's Duration (row 6), in years, the duration the screens and the scaling use"},
    # FISD code values for Oracle 1 universe rules (level 2); codes from data/trace-data-pipeline repo/stage0/DATA_DICTIONARY.md line 106
    # the universe inputs at ICE's lock-out date (level 2, Oracle 1)
    "ice_universe.parquet": {
        "date": "the formation month (month end); the values apply to the bond-month whose return month is the next month; a date-time stored at the resolution of nanoseconds",
        "lockout_date": "ICE's lock-out date of the formation month: the third Global Business Day before its last Global Business Day; a date-time stored at the resolution of nanoseconds",
        "composite_rating": "ICE's composite rating at the lock-out date, on the scale 1 (AAA) to 22 (D): the simple average of the "
                            "Moody's, S&P and Fitch ratings in force, rounded to the nearest integer (a half to the lower grade); "
                            "missing where no agency rates the bond",
        "amount_outstanding": "the amount outstanding at the lock-out date, in thousands of US dollars (the latest FISD amount "
                              "record on or before that date, else the offering amount)",
        "in_default": "True where the bond's S&P issue rating is 'D' or its Moody's rating is 'C' at the lock-out date"},
    "fisd_universe.parquet": {
        "coupon_type": "FISD's coupon type code: 'F' fixed, 'Z' zero coupon (a missing value: no code in FISD)",
        "private_placement": "FISD's flag: 'Y' a private placement, 'N' not",
        "rule_144a": "FISD's flag: 'Y' issued under Rule 144A, 'N' not"},
    # units and meaning of every served built input; no tracker labels
    "oracle_spread_o2.parquet": {
        "jf_spr": "Oracle 2's Spread (row 18), the oracle's built value, served as an input, in decimals (0.01 is 100 basis points), "
                  "dated at the month end t",
        "jf_dur": "Oracle 2's Duration (row 6), the oracle's built value, served as an input, in years, dated at the month end t"},
    "oracle_oas.parquet": {
        "oas": "Oracle 1's Spread (row 18), the oracle's built value, served as an input, in decimals (0.01 is 100 basis points), "
               "dated at the month end t",
        "spread_dur": "Oracle 1's Duration (row 6), the oracle's built value, served as an input, in years, dated at the month end t"},
    "oracle_d2d.parquet": {
        "d2d": "Oracle 1's Distance-to-default (row 23), the oracle's built value, dated at the month end t",
        "pd_naive": "the standard normal probability of minus d2d"},
    "oracle_d2d_o2.parquet": {"jf_d2d": "Oracle 2's Distance-to-default (row 23), the oracle's built value, dated at the month end t"},
    "oracle_mom6.parquet": {"mom6_m": "Oracle 1's Mom. 6m (row 12), the oracle's built value: a sum of monthly returns, in decimals"},
    "oracle_rating.parquet": {"rating": "the Rating (row 22), the oracle's built value: the numerical scale 1 (AAA) to 22 (D); missing "
                                        "where the bond has no graded rating"},
    "oracle_def_term.parquet": {
        "def_": "DEF: corp_ig_long minus govt20, a monthly return in decimals",
        "term": "TERM: govt20 minus rf, a monthly return in decimals",
        "corp_ig_long": "the face-value-weighted monthly return of the panel's bonds rated BBB- or better with 10 or more years to "
                        "maturity, in decimals",
        "govt20": "the CRSP 20-year Treasury index monthly return, in decimals",
        "rf": "the one-month Treasury bill return of the Fama-French file, in decimals",
        "n_bonds": "the number of bonds in corp_ig_long that month"},
    "oracle_equity.parquet": {
        "mcap": "Oracle 1's Equity market cap. (row 9), the oracle's built value, in thousands of US dollars",
        "sd_E": "row 23's equity volatility sd_E, the oracle's built value (annualised, in decimals)",
        "mu_E": "row 23's equity return mu_E, the oracle's built value (a twelve-month return, in decimals)"},
    "kp_fixed_debt_o2.parquet": {
        "F": "Kelly and Pruitt's fixed debt, in thousands of US dollars; missing on some rows",
        "permno": "the CRSP permno of the bond's stock"},
    "panel.parquet": {
        "ff17num": "the issuer's Fama-French 17 industry (1 to 17) in that month, from a dated SIC code: the issuer's Compustat "
                   "historical SIC (sich) of its latest fiscal year ending at least 6 months before the month, else CRSP's SICCD "
                   "of the linked security in that month; missing where neither code exists",
        "ff30num": "the same, on the Fama-French 30 industries (1 to 30)",
        "ret_vw": "the bond's monthly total return, in decimals, stored as a 4-byte floating-point number",
        "tret": "the duration-matched Treasury return of the month, in decimals, stored as a 4-byte floating-point number",
        "age": "the panel's own bond age in years (row 1)",
        "fce_val": "the amount outstanding, in thousands of US dollars (row 3)"},
    "crsp_monthly.parquet": {
        "SecurityType": "CRSP's security type (EQTY for an equity share class, FUND for a fund); missing on every row of one of the "
                        "CRSP extracts, which has no such column, and blank on some rows of the others",
        "source_file": "which CRSP extract the row comes from",
        "SICCD": "CRSP's SIC code of the security in that month (dated); 0 or missing where CRSP has none"},
    "ccm_annual.parquet": {
        "LPERMNO": "the CRSP permno linked to the firm by the CRSP/Compustat Merged link on this row",
        "LINKPRIM": "the link's primary marker (P primary, C primary by Compustat, J or N secondary)",
        "LINKDT": "the first day the link is valid, as text YYYY-MM-DD",
        "LINKENDDT": "the last day the link is valid, as text YYYY-MM-DD, or 'E' while it is still valid"},
    "crsp_monthly_o2.parquet": {"MthCap": "market value in thousands of US dollars"},
}
# what a file's rows are, where a model needs it to join or count
FILE_NOTES.update({
    "chars.parquet": ("one row per panel bond-month; each characteristic as built at month t, before any lag (the lags are those of the "
                      "specification); Bond age and Face value are included (not listed by list_characteristics, but get_characteristic returns their entries). The columns hold: "
                      + 'age = Bond age (row 1); coupon = Coupon (row 2); fce_val = Face value (row 3); bp = Book-to-price (row 4); dte = Debt-to-EBITDA (row 5); mom6_eq = Mom. 6m equity (row 7); ep = Earnings-to-price (row 8); mcap = Equity market cap. (row 9); eq_vol = Equity volatility (row 10); firm_debt = Firm total debt (row 11); mom6_m = Mom. 6m (row 12); mom6_ind = Mom. 6m industry (row 13); mom6_rat = Mom. 6m x ratings (row 14); bk_lev = Book leverage (row 15); mkt_lev = Market leverage (row 16); turn_vol = Turnover volatility (row 17); op_lev = Operating leverage (row 19); prof = Profitability (row 20); prof_chg = Profitability change (row 21); rating = Rating (row 22); d2d = Distance-to-default (row 23); bond_skew_m = Bond skewness (row 24); mom6_spread = Mom. 6m log(Spread) (row 25); spread_to_d2d = Spread-to-D2D (row 26); bond_vol_m = Bond volatility (row 27); var_m = Value-at-risk (row 28); vix_beta = VIX beta (row 29); oas = Spread (row 18); spread_dur = Duration (row 6)' + "."),
    "kp_fixed_debt_o2.parquet": "one row per bond-month of Kelly and Pruitt's posted file, with no date and no bond identifier, so a "
                                "permno appears on many rows",
    "link_o2.parquet": "one row per panel bond-month (the same keys as the bond panel)",
    "link.parquet": "one row per panel bond-month (the same keys as the bond panel)",
    "jkp_stock_o2.parquet": "JKP's global stock file: stocks of every country, so permno is missing for stocks without a CRSP "
                            "permno; ret_6_1 is a return in decimals; sic is a number (no leading zeros)",
})


# the level files' columns whose meaning came only from the task text
FILE_NOTES.update({
    "prepared_panel.parquet": ("one row per bond-month that enters the estimation; the row of return month t carries every "
                               "characteristic dated t minus one, rank-standardised within the month to the range minus one half "
                               "to plus one half; r_dts, r_exc and scale_den are of month t itself"),
    "oos_predictions.parquet": "one row per out-of-sample bond-month predicted; date is the month whose return is predicted",
    "gammas.parquet": "one row per refit, instrument and factor: the Gamma of the refit that predicts refit_month",
})
for _f in ("prepared_panel.parquet",):
    COLUMN_NOTES.setdefault(_f, {}).update({
        "age": "Bond age (row 1), rank-standardised, dated t minus one",
        "fce_val": "Face value (row 3), rank-standardised, dated t minus one",
        "mom6_m": "Mom. 6m (row 12), rank-standardised, dated t minus one",
        "r_exc": "the bond's credit excess return of month t (its total return minus the Treasury return), in decimals, unscaled",
        "r_dts": "r_exc divided by scale_den: the scaled return the model explains",
        "scale_den": "the scaling denominator of month t (the larger of the bond's DtS and 0.25)"})
COLUMN_NOTES.setdefault("oos_predictions.parquet", {}).update({
    "actual": "the bond's scaled return of month date (r_dts)",
    "r_exc": "the bond's credit excess return of month date, in decimals, unscaled",
    "scale_den": "the scaling denominator of month date, so actual = r_exc / scale_den"})

# same-named L1 columns whose pandas types differ between files
# (tools/check_same_name_notes_2026_10_25.py; measures data/_build/measure_trap_columns_2026-10-25.log)
_CUSIP_PD = {"panel.parquet": "category", "oracle_mom6.parquet": "object"}
for _f in ("panel.parquet", "link.parquet", "link_o2.parquet", "oracle_d2d.parquet", "oracle_d2d_o2.parquet", "oracle_equity.parquet",
           "oracle_mom6.parquet", "oracle_oas.parquet", "oracle_rating.parquet", "oracle_spread_o2.parquet"):
    COLUMN_NOTES.setdefault(_f, {})["cusip"] = (
        f"the bond's 9-character CUSIP as text, no missing values; in this file pandas reads it as {_CUSIP_PD.get(_f, 'string')}; "
        "other files hold the same 9 characters with pandas type string, object (oracle_mom6.parquet) or category (panel.parquet): "
        "joins on it match as text")
COLUMN_NOTES.setdefault("fisd_ratings.parquet", {})["rating"] = (
    "an agency's letter grade as text (for example 'AAA', 'Aaa', 'A2', 'BBB+'; 'NR' for not rated), one row per rating action; "
    "the letter scale depends on rating_type (codes FR, MR, SPR, DPR, SNP); not the numerical scale of oracle_rating.parquet's rating")
COLUMN_NOTES["ccm_annual_d1.parquet"] = {k: COLUMN_NOTES["ccm_annual.parquet"][k] for k in ("LPERMNO", "LINKPRIM", "LINKDT", "LINKENDDT")}
COLUMN_NOTES["oracle_rating.parquet"]["rating"] += (
    "; stored as float64 holding whole numbers, not the letter grades of fisd_ratings.parquet's rating column")
for _f in ("ccm_annual.parquet", "ccm_annual_d1.parquet"):
    COLUMN_NOTES.setdefault(_f, {})["sic"] = ("the four-digit SIC code as a whole number (int64, no missing values)")
COLUMN_NOTES.setdefault("jkp_stock_o2.parquet", {})["sic"] = (
    "the SIC code as float64 holding whole numbers, missing for many stocks; the Compustat files hold sic as int64: match them as "
    "numbers, not as text")


def _describe(s: pd.Series, col: str, is_text: bool) -> str:
    d = pd.to_datetime(s.dropna().astype(str), errors="coerce").dropna()
    fmt = "text in ISO format YYYY-MM-DD; " if is_text else ""
    if col in EVENT:
        return fmt + "event dates (any day of the month)"
    me, first = d.dt.is_month_end.mean(), (d.dt.day == 1).mean()
    # distinct dates per month: counting rows would label a monthly file with many securities a month
    # (crsp_monthly_o2.parquet) as trading days
    du = d.drop_duplicates()
    per_month = du.groupby(du.dt.to_period("M")).size().median() if len(du) else 0
    if me >= 0.999:
        return fmt + "calendar month ends"
    if first >= 0.999:
        return fmt + "the first day of the month; the row stands for that calendar month"
    if col in {"DlyCalDt", "dlycaldt"} or per_month > 2:
        return fmt + "trading days"
    return fmt + "the last trading day of the month (not always the calendar month end)"


def _type_note(t: str, nulls: int, pd_dtype: str) -> str:
    """The type pandas returns is measured (pd_dtype), not assumed: a file written from a nullable
    Int64 column reads back as Int64, not float64."""
    if t.startswith("int") and nulls:
        return (f"whole numbers stored as {t} with {nulls:,} missing values; pandas.read_parquet returns the column as {pd_dtype}. "
                f"The same identifier is int64 without missing values in the Compustat and CRSP files: the two match as numbers "
                f"(compare after dropping the missing rows, or cast both to a nullable integer type), not as text.")
    if t.startswith("int"):
        return f"whole numbers stored as {t}, no missing values; pandas reads it as {pd_dtype}."
    return (f"whole numbers stored as {t} ({nulls:,} missing values); pandas reads it as {pd_dtype}. Match it to the same "
            f"identifier elsewhere as a number, not as text.")


def annotate(schema: dict, inputs: Path) -> dict:
    """Adds the notes to a schema dict built from the files in `inputs`; returns the same dict."""
    for f, v in schema.items():
        if f in CSV:
            v["layout"] = CSV[f]
            continue
        p = inputs / f
        cols = v["columns"] if isinstance(v.get("columns"), dict) else {}
        conv, types = {}, {}
        for c, typ in cols.items():
            if c in DATECOLS:
                conv[c] = _describe(pq.read_table(p, columns=[c]).column(0).to_pandas(), c, typ.startswith("string"))
            if c.lower() in IDS and (typ.startswith("int") or typ.startswith("double") or typ.startswith("float")):
                types[c] = _type_note(typ, pq.read_table(p, columns=[c]).column(0).null_count,
                                      str(pd.read_parquet(p, columns=[c])[c].dtype))
            elif typ.startswith("date32"):
                # pandas reads a date32 column as Python date objects (dtype object)
                types[c] = ("calendar dates stored without a time; pandas.read_parquet returns them as Python date objects "
                            "(dtype object), not as datetime64; convert with pandas.to_datetime before comparing or joining with "
                            "the date-time columns of other files.")
            elif typ.startswith(("int", "uint", "dictionary")):
                # a column pandas reads as a nullable integer or a category
                _pdt = str(pd.read_parquet(p, columns=[c])[c].dtype)
                if _pdt.startswith(("Int", "UInt")):
                    types[c] = (f"whole numbers stored as {typ}; pandas.read_parquet returns the column as {_pdt}, a type that "
                                f"allows missing values, not plain {_pdt.lower()}; convert it right after reading if later steps need "
                                f"a plain integer (a join by nearest key requires identical types).")
                elif _pdt == "category":
                    types[c] = ("stored as dictionary-encoded text; pandas.read_parquet returns the column as category, not as "
                                "text; convert it right after reading (a groupby on a category column forms every category unless "
                                "observed=True, and .astype(str) turns a missing value into the text 'nan').")
        if conv:
            v["date_conventions"] = conv
        if f in FILE_NOTES:
            v["notes"] = FILE_NOTES[f]
        if types:
            v["type_notes"] = types
        if f in COLUMN_NOTES:
            v["column_notes"] = {c: n for c, n in COLUMN_NOTES[f].items() if c in cols}
        # every column whose name is also a pandas DataFrame attribute (df.at, df.lt) says so, in every file
        # every date-time column says its resolution (joining dates of different resolutions fails)
        for c, typ in cols.items():
            if str(typ).startswith("timestamp["):
                unit = {"ms": "milliseconds", "us": "microseconds", "ns": "nanoseconds", "s": "seconds"}.get(str(typ)[10:].split(",")[0].rstrip("]"), "")
                if unit:
                    v.setdefault("column_notes", {}).setdefault(
                        c, f"a date-time stored at the resolution of {unit}; other files store dates at other resolutions, so bring "
                           "both sides to the same resolution before joining on dates")
        clash = sorted(c for c in cols if c.isidentifier() and hasattr(pd.DataFrame, c))
        for c in clash:
            v.setdefault("column_notes", {}).setdefault(
                c, f"the name is also a pandas DataFrame attribute: select this column as df['{c}'], because df.{c} is the attribute")
    return schema
