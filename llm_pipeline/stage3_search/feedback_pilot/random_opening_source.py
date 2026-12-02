"""Read the completed three-arm random branch and verify its reusable opening."""
from importlib.metadata import version
from pathlib import Path

from llm_pipeline.stage3_search.evaluator import search
from llm_pipeline.stage3_search.v46 import runner

from . import followon, new_prompt, recovery, table


ORIGINAL_ARMS = ["random", "tpe_random_start", "scalar"]


def require_fields(record, required, label):
    for field, value in required.items():
        if record.get(field) != value:
            raise ValueError(f"{label}: unexpected or missing {field}")


def load_source(source_folder, repetition, evaluator):
    """Validate both portfolios before allowing either continuation to dispatch."""
    source_folder = Path(source_folder)
    if evaluator.version != table.VERSION:
        raise ValueError("Use the released search-period table")
    block = f"rep_{repetition:03d}_random"
    freeze = recovery.read(source_folder / f"repetition_{repetition:02d}_freeze.json")
    require_fields(freeze, dict(repetition=repetition, block_id=block, offline=False,
                                opening_source="random", arms=ORIGINAL_ARMS, table_version=evaluator.version,
                                master_seed=followon.MASTER_SEED, trial_budget_per_arm=search.CAP,
                                finite_opening_trials=search.START, strategies=list(followon.STRATEGIES)),
                   "Original repetition")
    by_strategy = {}
    for strategy in followon.STRATEGIES:
        folder = source_folder / strategy
        recovery.verify_pin(folder)
        meta = recovery.read(folder / "manifest.json")
        require_fields(meta, dict(strategy=strategy, block=block, repetition=repetition, offline=False,
                                  opening_source="random", arms=ORIGINAL_ARMS, evaluator=evaluator.version,
                                  purpose=freeze["protocol_role"], excluded_from_production=freeze["excluded_from_production"],
                                  seed=followon.MASTER_SEED, cap=search.CAP, opening_successes=search.START,
                                  model=runner.MODEL, max_tokens=runner.MAX_TOKENS, thinking=runner.THINKING,
                                  prices=list(runner.PRICES[runner.MODEL]), anthropic=version("anthropic"),
                                  prompt_version=new_prompt.VERSION, prompt_sources=runner.src_fingerprints()), strategy)
        local = Path(followon.__file__).parent
        for filename, digest in meta["sources"].items():
            path = {"search.py": Path(search.__file__), "receipt.py": runner.HERE / "receipt.py"}.get(
                filename, local / filename)
            if followon.file_digest(path) != digest:
                raise ValueError(f"{strategy}: changed original source {filename}")
        seed = search.seed_of(followon.MASTER_SEED, strategy, block, "random_opening")
        order_seed = search.seed_of(followon.MASTER_SEED, strategy, f"rep_{repetition:03d}", "settings_order")
        require_fields(meta["seeds"], dict(random_opening=seed, settings_order=order_seed), strategy)

        # With no path, this reads the table and regenerates the original draws entirely in memory.
        expected = [dict(row, phase="opening") for row in search.random_opening(strategy, evaluator, seed)]
        opening = recovery.read(folder / "opening.json")
        digest = search.opening_digest(expected)
        identity = search.opening_identity("random", strategy, block, seed, evaluator.version)
        require_fields(opening, dict(rows=expected, digest=digest, opening_id=identity), f"{strategy} opening")
        if search.opening_state(expected) != "complete" or len(expected) >= search.CAP:
            raise ValueError(f"{strategy}: no continuation trials available from this opening")
        result = recovery.read(folder / "result.json")
        require_fields(result, dict(repetition=repetition, opening_digest=digest,
                                    opening_trials=len(expected), opening_finite=search.START,
                                    purpose=meta["purpose"], excluded_from_production=meta["excluded_from_production"]),
                       f"{strategy} result")
        if set(result["arms"]) != set(ORIGINAL_ARMS) or any(
            arm.get("slots") != search.CAP for arm in result["arms"].values()
        ):
            raise ValueError(f"{strategy}: original three-arm branch is incomplete or differs")
        by_strategy[strategy] = meta, opening
    return freeze, by_strategy
