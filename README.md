# Using LLMs to Extract, Implement, and Optimise Trading Strategies

Code and aggregate results of an MSc Computing individual project (Imperial College London, 2026). The project is a case study of one published corporate bond factor model: the conditional factor model of Kelly, Palhares and Pruitt (2023), "Modeling Corporate Bond Returns", *Journal of Finance* (hereafter KPP). KPP estimate an instrumented principal component analysis (IPCA) model with 29 bond and issuer characteristics and derive two trading strategies from it: a spread portfolio (long the highest-quintile and short the lowest-quintile expected returns) and a tangency portfolio of the factors.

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
                      two modules imported by the code, the script that built this repository, and the check that
                      the comment clean-up left the code unchanged (check_syntax_tree_unchanged.py and its
                      recorded fingerprints)
data/                 README.md (the licensed data needed and where each file goes) and data/_build/ (aggregate
                      optimisation results: tables, figures and JSON summaries)
results/              aggregate results: reference pipeline summary and monthly portfolio returns, code generation
                      outcomes and performance summaries, optimisation search records and later-period evaluations
output/.../analysis_evidence/stage3_evidence.json   index of the optimisation search records (read by a tools/ script)
supplementary/        supplementary results (the report may not have appendices), task texts at both levels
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

These 76 test files passed (1,312 tests) on the repository as published, without any file under `data/` except `data/_build/`. The other 81 test files fail, error or are skipped here; most of them read the licensed data, the built characteristic files or project records that are not published (see below).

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
| Extraction results section | `python tools/make_results_tex_2026_11_18.py` | No: it checks every quoted number against the project's working records and the paper, which are not published |
| Code generation figures (outcomes, performance) | `python tools/make_results_figures_2026_11_17.py` | No: it reads per-task grading records that are not published |

The five optimisation commands were rerun on a copy of this repository before publication and reproduced the published files byte for byte.

The optimisation searches themselves (`llm_pipeline/stage3_search/v46/runner.py`) and the code generation runs call the Anthropic API and need the licensed data; their saved aggregate records are in `results/`.

## Comments, docstrings and archived fingerprints

Before publication the comments, docstrings and README text of the code were rewritten to state what the code does,
without project-management labels, dates of changes or change histories. No statement of code was changed: for every
edited Python file the syntax tree with docstrings removed is identical before and after. To check it:

```sh
python tools/check_syntax_tree_unchanged.py check . tools/syntax_tree_fingerprints_before_cleanup.json
```

Consequences of the clean-up:

- **Archived fingerprints refer to the working revision before the clean-up.** The optimisation records store the
  SHA-256 of the source files that ran (`results/stage3/feedback_live_journaled_20261128/rep_*/*/*/manifest.json`,
  `results/stage3/claude_opening_runs_1_6_heldout/*.json`, `results/stage3/later_period_by_repetition/*/*.json`).
  Eleven of the files they name were cleaned, so their current bytes no longer match those fingerprints:
  `llm_pipeline/stage3_search/evaluator/search.py`; `feedback_pilot/calls.py`, `claude_six_heldout.py`,
  `new_prompt.py`, `run.py`, `table.py`; `later/all_repetitions.py`, `later/selection.py`;
  `v46/evaluator_synthetic.py`, `v46/prompt_contract.py`, `v46/runner.py` (all under `llm_pipeline/stage3_search/`).
  Their syntax trees are the ones recorded in `tools/syntax_tree_fingerprints_before_cleanup.json`. A command that
  resumes or extends an archived search compares these fingerprints and stops; the published results and the five
  optimisation commands above do not depend on them (rerun after the clean-up: identical output files, apart from the
  creation-date field inside the two figure PDFs). The code-generation records of the working folder (not published)
  fingerprint `llm_pipeline/stage2_codegen/` and `reference_pipeline/kpp_metrics.py` in the same way.
- **Four files keep their comments unchanged**, because the code depends on their exact bytes:
  `reference_pipeline/pipeline.py` and `reference_pipeline/utils.py` (pinned by `REFERENCE_SHA256` in
  `llm_pipeline/stage3_search/evaluator/config.py` and checked by `validate_reference.py` and the evaluator tests), and
  `llm_pipeline/stage3_search/evaluator/config.py` and `portfolio.py` (their bytes name the evaluator's result cache).
- The `--help` text of `feedback_pilot/run.py` and `later/all_repetitions.py`, which prints the module docstring,
  reads differently.
- Rerunning `tools/make_submission_repo_2026_12_02.py` copies the files again from the working folder and would bring
  back the comments as they were there.

## What is not included, and why

- **Licensed data** (`data/`): WRDS (CRSP, Compustat, Mergent FISD), TRACE-derived panels, ICE index information. Any file with bond-level or firm-level rows, including built characteristic files and per-bond outputs, is left out for the same reason.
- **Papers** (`papers/`): copyrighted.
- **Model requests and replies** of the optimisation searches (`requests/`, `replies/`, `intents/`, `dispatch_journal/`): the trial configurations and scores are kept; the message bodies are not.
- **Code generation outputs** (`results/stage2/` apart from the outcome table and the performance summaries): about 2,900 parquet and 180 csv files of program output computed from licensed data, with the generated programs that wrote them.
- **Working records**: research log, decision and error registers, notes, logs, drafts of the dissertation, handover files, backups and archives, scratch folders, mutation-testing output and caches.
- **Vendored third-party code** (PyBondLab, the IPCA code of Pruitt, the OSBAP pipeline repository): available from their authors.
- **Exploratory and diagnostic scripts** in `tools/` that produce no reported number.
- Absolute paths of the working computer were rewritten to repository-relative paths in three copied files (listed in `MANIFEST.txt`).
