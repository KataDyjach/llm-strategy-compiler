# Data

The input data are licensed or redistributed under their providers' terms and are not part of this repository. Place each file below under `data/` with exactly the name shown (the code opens these names literally, spaces and brackets included). `data/_build/` in this repository holds only aggregate optimisation results.

## Inputs to obtain

| Provider | File or folder under `data/` | Notes |
|---|---|---|
| Open Source Bond Asset Pricing, openbondassetpricing.com (TRACE-based, 2025 vintage) | `main_panel_2025.parquet` | monthly bond panel, package 1 |
| same | `mmn_price_based_signals_2025.parquet` | package 2 |
| same | `bond_firm_linker_2026/` (`fl_linker.parquet`, `fl_verdicts.parquet`, `firm_names.parquet`) | bond-to-firm linker, 2026 release |
| Mergent FISD (WRDS) | `FISD_Mergent/fisd_mergedissue.parquet`, `fisd_mergedissuer.parquet`, `fisd_mergedredemption.parquet`, `fisd_ratings.parquet`, `fisd_amt_out_hist.parquet`, `fisd_amount_outstanding.parquet`, `bondcrsp_link.parquet` | issue, issuer, call schedule, ratings, amount outstanding |
| WRDS bond-CRSP link | `Bond_CRSP_Link.csv` | |
| CRSP (WRDS) | `CRSP Quarterly Update Stock - Version 2 Monthly Stock File .csv` | note the space before `.csv` |
| CRSP (WRDS) | `CRSPQuarterly UpdateStock - Version 2 Daily Stock File.csv` | |
| CRSP (WRDS) | `CRSP Stock Header Information.csv` | |
| CRSP (WRDS) | `CRSP Daily Stock Market Indexes (NYSE:AMEX:NASDAQ:ARCA).csv` | |
| CRSP (WRDS) | `CRSP TREASURIES - Fixed Term Indexes.csv` | |
| CRSP (WRDS) | `Monthly Stock File(extra_*).csv`, `Daily Stock File(extra_*).csv` | further PERMNOs pulled after the main files; any number of files matching these patterns |
| CRSP/Compustat Merged (WRDS) | `CRSP:Compustat Merged - Fundamentals Annual(vol3).csv`, `CRSP:Compustat Merged Database - Fundamentals Quarterly(vol2).csv`, `CRSP:Compustat Merged Database - Bank Annual.csv` | |
| CRSP/Compustat Merged (WRDS) | `CCM Fundamentals Annual(D1_44_GVKEY).csv`, `CCM Fundamentals Quarterly(D1_44_GVKEY).csv`, `CCM Bank Annual(D1_44_GVKEY).csv` | further GVKEYs pulled after the main files |
| Compustat (WRDS) | `Compustat Exchange Rates Monthly(CAD USD GBP).csv` | |
| Kenneth French data library | `F-F_Research_Data_Factors 2.csv` | |
| Cboe | `VIX_History.csv` | |
| Liu and Wu Treasury yield curve | `liu_wu_yields.parquet` | zero-coupon yields used to price bonds for the option-adjusted spread |
| KPP's public replication materials (Dropbox link in the main README) | `kp2022_public/` (`JF2_pubdata.mat`, `JF2_pubdata_CHARSforsummary.mat`, `JF2_pubdata_DTSScaled25_IPCA_IS_Estimates_K5.mat`, `corp_jkp_mergedv2.csv`) | second reference (Oracle 2) only |
| Jensen, Kelly and Pedersen global factor data (WRDS) | `jkp_global_usa_2002_2020.parquet`, `jkp_items_annual_2026-10-13.csv`, `jkp_items_quarterly_2026-10-13.csv` | second reference (Oracle 2) only |

## Build order

Each builder in `reference_pipeline/` writes one file under `data/`. The order below follows the files each builder reads (taken from the code; the builders were not rerun for this release).

1. `build_fisd_chars.py` writes `fisd_chars.parquet`
2. `build_monthly_chars.py` writes `monthly_window_chars.parquet`
3. `build_bond_firm_link.py` writes `bond_firm_link.parquet`
4. `build_oas.py` writes `oas_chars.parquet` (needs 1)
5. `build_tret_formation.py` writes `tret_formation.parquet`
6. `build_def_term.py` writes `def_term.parquet` (needs 1)
7. `build_vix_beta.py` writes `vix_beta.parquet` (needs 6)
8. `build_equity_chars.py` writes `equity_chars.parquet` (needs 3)
9. `build_accounting_chars.py` writes `accounting_chars.parquet`
10. `build_derived_spread_chars.py` writes `derived_spread_chars.parquet` (needs 4 and 9)
11. `build_momentum_derived.py` writes `momentum_derived.parquet` (needs 1 and 2)
12. `build_industry_dated.py` writes `industry_dated.parquet` (needs 3)
13. `build_ice_universe_inputs.py` writes `ice_universe_inputs.parquet`

Then `python -m reference_pipeline.pipeline` fits the model and writes `results/reference_run_full.json`.

The second reference (Oracle 2) also needs `build_kp2022_chars.py`, `build_o2_link.py`, `build_o2_bond.py`, `build_o2_d2d_ind.py`, `build_o2_returns.py`, `build_o2_row14.py`, `build_jkp_firm_chars.py` and `build_momentum_variants.py`.
