# Later-period evaluation

This local program evaluates the fixed configurations that won completed Stage 3 searches. It has no model client, API key requirement or optimizer interface. Its inputs are a search-plan lock and the same prepared Oracle 1 files used by the signed search evaluator. Keep the real evaluation separate from development and from optimizer-facing data.

## Synthetic validation

Run from the merged project with its Mac interpreter. The tests create bond panels and search archives in temporary directories. The integrated test uses actual IPCA fits, resolves a selection lock, evaluates both strategies and writes an example report.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
PY=/usr/local/Caskroom/miniconda/base/envs/llm-compiler/bin/python
"$PY" -B -m pytest -q -p no:cacheprovider llm_pipeline/stage3_search/later
```

## Selection and release

Once the intended production cohort is complete, prepare a JSON plan with an `arms` array and a `blocks` array. Each block supplies a unique `block` ID, positive integer `replicate`, and relative archive `directory` containing a frozen replicate manifest and the two portfolio directories. The implementation reads the shared-opening archive format used by the four-arm financial-feedback run. Include every planned replicate and arm. Deciding the cohort is a study-design decision.

The `lock --plan PLAN.json --out LOCK.json` subcommand of `python -m llm_pipeline.stage3_search.later` reads the signed **search-period** table and checks the full 64-trial search records, opening identities, frozen manifests and summaries. It selects the first configuration attaining the best six-decimal score at each checkpoint (8, 16, 32 and 64). Trial 64 is primary. It also locks the unsmoothed reference and the best reference among the ten allowed smoothing values, choosing the smallest smoothing coefficient on a tie. Archive the SHA-256 printed by this command independently before opening later outcomes. An entirely failed search remains in the record.

The separate `evaluate --lock LOCK.json --sha256 DIGEST --out REPORT.json` operation reads **real later data**. Use it only after release of the entire study cohort for held-out analysis. The program checks the digest, reporting contract, signed search table and original search records before calling the later loader. It checks input fingerprints and requires every selected configuration's search Sharpe to reproduce to six decimals. The output path must be new. A failed run cannot publish a partial financial report.

## Financial calculation and output

Fits start with August 2003–July 2006 training returns. Each monthly forecast uses prior data. Estimation, prior target membership and signed dollar holdings continue through December 2013. January 2014 through August 2020 supply the 80 evaluation returns. September supplies only characteristics and positions for August's outgoing trade. Search returns are also reconstructed for the original 76 months. The global 125,280-configuration search table is never populated with later outcomes.

REPORT.json stores the selection identity for each method and checkpoint, both reference comparators per portfolio, monthly observations and full-precision financial summaries per distinct configuration. A financial failure is recorded against every affected selection. A configuration selected multiple times reuses one financial calculation and retains every selection record. Results include gross and net financial statistics, dollar trading costs, turnover, coverage, concentration, leverage, additive drawdown, worst month and losses of at least one unit of capital. Fixed-holdings sensitivities cover zero, 18.9 and 37.8 basis points; additional Sharpe definitions vary cost basis and volatility denominator.

Time-series uncertainty uses 10,000 paired circular block-bootstrap draws with a six-month primary block and three- and twelve-month sensitivities. The seed, 20261127, was chosen before real evaluation. All comparable portfolios use the same resampled months. Reported paired effects are left minus right. These intervals describe a fixed strategy selection on one market history. Variation across independent optimization replicates is a separate analysis.

For a spreadsheet-readable view use `summary REPORT.json`, which prints CSV. Filter on checkpoint 64 for the primary method results. The reference rows have an empty checkpoint. Rates use decimal units per dollar of fixed capital.
