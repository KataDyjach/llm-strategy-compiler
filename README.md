# Using LLMs to Extract, Implement, and Optimise Trading Strategies

Can a large language model read a published trading strategy, implement it and improve it? This project tests that from end to end on one published corporate bond factor model: the conditional factor model of Kelly, Palhares and Pruitt (2023), "Modeling Corporate Bond Returns", *Journal of Finance* (hereafter KPP). The model extracts the strategy's specification from the paper, writes the code that builds it, and searches over its settings; every stage is measured against a reference implementation of KPP built for this project.

MSc Computing dissertation project, Imperial College London, 2026.

KPP estimate an instrumented principal component analysis (IPCA) model with 29 bond and issuer characteristics and derive two trading strategies from it: a spread portfolio (long the highest-quintile and short the lowest-quintile expected returns) and a tangency portfolio of the factors.

The authors' MATLAB replication code, on which the reference pipeline's implementation choices rest, is distributed by the authors at:
https://www.dropbox.com/scl/fo/0na6wktek6ydredni1697/APpJBFtYGIrQt_rds6vbk1w?rlkey=j7kyimwnmzs62pzlsv0hus8av&e=1&dl=0

## What the project does

A language model is used in three stages, each evaluated against a reference implementation of KPP built for this project.

1. **Extraction** (`llm_pipeline/stage1_extraction/`). Retrieval-augmented extraction of the strategy specification from the paper and its internet appendix into a typed intermediate representation. Nine extraction runs are combined into a consensus, whose coverage, agreement and accuracy against an answer sheet taken from the paper are measured.
2. **Code generation** (`llm_pipeline/stage2_codegen/`). The model writes one program per task (characteristic construction, data preparation, estimation and portfolio calculations) from task texts at two information levels: level A holds what the paper fixes; level B adds the definitions that had to be resolved for this replication. Each program is graded against the reference pipeline's output, and programs are substituted into the reference pipeline one stage at a time to measure their effect on the strategies.
3. **Optimisation** (`llm_pipeline/stage3_search/`). Searches over the strategy's settings (for example the number of factors, the return scaling, the characteristic standardisation, the portfolio legs and their weights, a retention buffer, the factor mean and the fitting history; see `llm_pipeline/stage3_search/v46/domain.py`). The language model as optimiser is compared with random search and the tree-structured Parzen estimator (TPE, Optuna). Every search has a budget of 64 trials and starts from an opening batch of eight configurations proposed either by the model or at random. There are eleven repetitions for each opening source. The objective is the net (after-cost) Sharpe ratio on the search period; the selected configurations are then evaluated on a later, held-out period.

The **reference pipeline** (`reference_pipeline/`) implements KPP on the project's data: it builds the 29 characteristics from the panel and the linked firm data, fits IPCA on an expanding out-of-sample window (August 2003 to September 2020) and computes both strategies and their performance measures. `reference_pipeline/strategy_resolution.json` (the resolution layer) records each characteristic's definition and every construction choice that KPP's text does not fix, with its source.

## Models

| Stage | Model | Interface |
|---|---|---|
| Extraction | Claude Sonnet 4.6 (`claude-sonnet-4-6`) | Anthropic Python SDK |
| Code generation | Claude Sonnet 5.5 (`claude-sonnet-5-5`) | Anthropic Python SDK 0.116.0 |
| Optimisation | Claude Sonnet 5.5 (`claude-sonnet-5-5`); TPE and random search from Optuna 4.9.0 | Anthropic Python SDK 0.116.0 |

The language-model stages read the API key from the environment variable `ANTHROPIC_API_KEY`. No key is stored in this repository.

## Folder structure

```
reference_pipeline/   reference implementation of KPP: characteristic builders, pipeline.py (IPCA fit and strategies),
                      kpp_metrics.py, minobs.py, strategy_resolution.json (resolution layer),
                      frozen2_a_served.json and frozen2_b_served.json (task texts served to the model, levels A and B)
llm_pipeline/
  stage1_extraction/  extraction: chunking, retrieval, prompts, consensus, provenance
  stage2_codegen/     code generation: task inputs, runners, graders, specification server, sandbox
  stage3_search/      optimisation: v46 search runner, bond evaluator, feedback variants, later-period evaluation
tests/                test suite; tests/NO_DATA_TESTS.txt lists the test files that run without licensed data
tools/                only the scripts that produce a table, figure or number reported in the dissertation,
                      two modules imported by the code, the script that built this repository, and
                      check_syntax_tree_unchanged.py (see the note at the end)
data/                 README.md (the licensed data needed and where each file goes) and data/_build/ (aggregate
                      optimisation results: tables, figures and JSON summaries; regrade_20261125/: the code
                      generation programs regraded against the reference pipeline, with their grades)
results/
  stage1/             extraction: the nine runs (full record, specification, settings, assessments) and their
                      consensus specification
  stage2/             code generation: outcome table and the programs written by the model (l1 to l4)
  stage3/             optimisation: search records and later-period evaluations
  reference_run_full.json, reference_run_full_monthly.csv   reference pipeline summary and monthly portfolio returns
output/.../analysis_evidence/stage3_evidence.json   index of the optimisation search records (read by a tools/ script)
supplementary/        supplementary results and the task texts at both levels
MANIFEST.txt          every file in the repository with the reason it is included
```

## Installation

The working environment was macOS with conda (Python 3.12.3).

```sh
conda env create -f environment.yml        # full export of the working environment (name: llm-compiler)
conda activate llm-compiler
```

Alternatively, with any Python 3.10 or later:

```sh
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
```

The extraction stage needs the heavier packages listed in `requirements.txt` (docling, sentence-transformers, chromadb); the tests that need no data do not.

## Tests that need no data

```sh
python -m pytest -q -p no:cacheprovider -m "not integration and not system" $(grep -v '^#' tests/NO_DATA_TESTS.txt)
```

Run on the repository as published, without any file under `data/` except `data/_build/`, these 75 test files gave 1,305 passed tests and 91 skipped ones (the skipped tests need data). The other 81 test files fail, error or are skipped here; most of them read the licensed data, the built characteristic files or project records that are not published (see below).

## Licensed data

The data cannot be redistributed. `data/README.md` lists every input file, its provider and the exact file name and place under `data/` that the code expects. In short:

- the Open Source Bond Asset Pricing (OSBAP) TRACE-based monthly panel and its bond-to-firm linker (openbondassetpricing.com);
- Mergent FISD (WRDS);
- CRSP stock files, index files and Treasury fixed-term indexes (WRDS);
- CRSP/Compustat Merged fundamentals, annual, quarterly and bank (WRDS), and Compustat monthly exchange rates;
- public series: Fama-French factors, the Cboe VIX history, Treasury zero-coupon yields, and the public data of Kelly and Pruitt (2022) and Jensen, Kelly and Pedersen (JKP) used by the second reference (Oracle 2).

## Reproducing the reported tables and figures

All commands run from the repository root.

| Reported item | Command | Runs from this repository alone? |
|---|---|---|
| Reference pipeline results (out-of-sample R-squared, Sharpe ratios of both strategies, monthly returns) | build the characteristic files (`data/README.md`, section "Build order"), then `python -m reference_pipeline.pipeline` (writes `results/reference_run_full.json` and `results/reference_run_full_monthly.csv`) | No: needs the licensed data |
| Optimisation: settings changed per search | `python tools/stage3_settings_changed_2026_12_01.py` | Yes |
| Optimisation: search table, contrast table, best-so-far curves and contrast figure (eleven repetitions) | `python tools/stage3_eleven_report_2026_12_02.py` (writes `data/_build/stage3_eleven_20261202/`) | Yes |
| Optimisation: later-period table | `python tools/stage3_later_eleven_2026_12_02.py` | Yes |
| Optimisation: later-period check against the reference pipeline's monthly returns | `python tools/stage3_later_vs_reference_2026_12_02.py` | Yes |
| Optimisation: supplementary tables (`supplementary/app_stage3_details_eleven.tex`) | `mkdir -p output/pdf/dissertation_stage3_2026-12-01/source && : > output/pdf/dissertation_stage3_2026-12-01/source/main.tex && python tools/make_app_stage3_eleven_2026_12_02.py` (the script also edits the dissertation's main file, so an empty one is put in its place) | Yes |
| Extraction results section | `python tools/make_results_tex_2026_11_18.py` | No: it checks every quoted number against files that are not in this repository |
| Code generation figures (outcomes, performance) | `python tools/make_results_figures_2026_11_17.py` | No: it reads per-round performance summaries and recount files that are not in this repository |

The five optimisation commands were rerun on a copy of this repository before publication and reproduced the published files, apart from the creation-date field inside the two figure PDFs and one paragraph of `supplementary/app_stage3_details_eleven.tex` (on the shrinkage covariance estimator of Ledoit and Wolf), which was added by hand and is not written by the script.

The language-model runs themselves call the Anthropic API and need the licensed data; the next section gives their commands.

## Rerunning the pipeline

Every step needs the licensed data (section "Licensed data"); the language-model steps also need `ANTHROPIC_API_KEY`. Commands run from the repository root. The options are those of the reported runs: the settings of each extraction run are in `results/stage1/config_v37*.json`, and the code generation and optimisation launchers below fix theirs in the code.

**1. Reference pipeline.** Build the characteristic files in the order given in `data/README.md` ("Build order"), then fit the model and write the results, the out-of-sample frame and the prepared panel that the later stages read:

```sh
python -m reference_pipeline.pipeline --dump-oos --dump-prepared
```

**2. Extraction.** Obtain the paper (Kelly, Palhares and Pruitt, 2023, *Journal of Finance* 78(4), 1967 to 2008, doi:10.1111/jofi.13233) and its internet appendix from the journal, and join them, paper first, into `papers/kpp_combined.pdf`. The SHA-256 of the file used is recorded in `results/stage1/config_v37.json`. Then run the nine extractions (the settings recorded for the reported runs are the defaults of `extract.py`) and build their consensus:

```sh
for v in v37 v37b v37c v37d v37e v37f v37g v37h v37i; do
  python -m llm_pipeline.stage1_extraction.extract --pdf papers/kpp_combined.pdf --output results/stage1/strategy_spec_$v.json
done
python -m llm_pipeline.stage1_extraction.consensus v37 v37b v37c v37d v37e v37f v37g v37h v37i \
  --output results/stage1/consensus_spec_v37_measurement.json
```

**3. Code generation.** Build the sandbox image in which the generated programs run, then the inputs and grading targets of the tasks, then run the ten rounds at both levels:

```sh
docker build -t stage2-sandbox:2 llm_pipeline/stage2_codegen/sandbox
python3 llm_pipeline/stage2_codegen/make_l1_inputs.py
python3 llm_pipeline/stage2_codegen/make_level_inputs.py --oracle oracle_1
python3 tools/pilot_frozen2_2026_11_12.py --runs 10
```

The last script first requires an offline check record (`data/_build/frozen2_design_20261112/preflight.json`) that is not in this repository. Each task it runs is one call of `llm_pipeline/stage2_codegen/run_l1.py` (characteristics) or `run_levels.py generate` (levels L2 to L4); the exact arguments are in the script (function `run_batch`), and these commands can be run directly.

**4. Optimisation.** The searches read a precomputed table of every configuration's search-period score. Build and release it, then run the searches and evaluate the selected configurations on the later period:

```sh
python -m llm_pipeline.stage3_search.evaluator.sweep run     data/_build/stage3_table_mac_2026-11-26 --job full
python -m llm_pipeline.stage3_search.evaluator.sweep verify  data/_build/stage3_table_mac_2026-11-26
python -m llm_pipeline.stage3_search.evaluator.sweep release data/_build/stage3_table_mac_2026-11-26
python -B -m llm_pipeline.stage3_search.feedback_pilot.sharpe_only_runs --check
python -B -m llm_pipeline.stage3_search.later.all_repetitions --opening random --repetitions 1 2 3 4 5 6 --check
```

The paid searches are started by `feedback_pilot/recoverable_live.py` (from repetition 2) and `feedback_pilot/sharpe_only_runs.py` (from repetition 7). The docstring of `sharpe_only_runs.py` gives its full command and spending limit; `recoverable_live.py` takes the options `--paid --opening --repetition --portfolio both --max-usd --purpose`. A `--check` run makes no request; `--evaluate` in place of `--check` in the last command evaluates the later period. The acceptance checks of the released table used for the reported searches are in `results/stage3/full_2026_11_26b_audits/`.

## What is not included, and why

- **Licensed data** (`data/`): WRDS (CRSP, Compustat, Mergent FISD), TRACE-derived panels, ICE index information. Any file with bond-level or firm-level rows, including built characteristic files and per-bond outputs, is left out for the same reason.
- **Papers** (`papers/`): copyrighted.
- **Model requests and replies** of the optimisation searches (`requests/`, `replies/`, `intents/`, `dispatch_journal/`): the trial configurations and scores are kept; the message bodies are not.
- **Code generation program output**: the files that the generated programs wrote (about 2,900 parquet and 180 csv files), computed from licensed data. The programs themselves and their grades are included.
- **Per-round performance summaries of the code generation stage**, from which its performance figure was drawn: they were not found among the project's files when this repository was built.
- **Vendored third-party code** (PyBondLab, the IPCA code of Pruitt, the OSBAP pipeline repository): available from their authors.
- **Exploratory and diagnostic scripts** in `tools/` that produce no reported number.
- Absolute paths of the working computer were rewritten to repository-relative paths in three copied files (listed in `MANIFEST.txt`).

## Notes on this release

Comments and docstrings were tidied before publication without changing any code (checked with `tools/check_syntax_tree_unchanged.py`). The SHA-256 checksums of source files stored in the archived optimisation records therefore refer to the revision before that tidy-up. The extraction results were moved into `results/stage1/` for this release, and the folder named in the extraction code (and in `spec_server/server.py` and `tools/make_results_tex_2026_11_18.py`) was changed with them; the runs themselves wrote to `results/`.
