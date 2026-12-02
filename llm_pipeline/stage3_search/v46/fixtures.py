"""Fictional search records. None of these examples contains a measured score."""
from dataclasses import replace

from prompt_contract import Observation

BLOCK = "offline-block"
SEED = 4901


def config(strategy, slot):
    x = {"factors": 1 + ((slot - 1) % 8), "return_scaling": "none", "characteristics": "clipped_z_score",
         "fit_history": "rolling_60", "pricing_alpha": "unrestricted", "factor_mean": "recent_36",
         "smoothing": ((slot - 1) // 8) / 10}
    if strategy == "spread":
        x.update(entry_fraction="one_tenth", leg_weights="amount_outstanding", retention_buffer=5)
    else:
        x.update(covariance_history="recent_36", covariance_estimator="ledoit_wolf")
    return x


def result(strategy, owner, slot):
    return Observation(strategy, BLOCK, owner, slot, config(strategy, slot), -311119 + slot * 52217)


def opening(strategy):
    batch = [result(strategy, "opening", i) for i in range(1, 11)]
    batch[2] = replace(batch[2], score_millionths=None, error="FIT_FAILED")
    batch[6] = replace(batch[6], proposal={"factors": "arbitrary unsafe diagnostic"}, score_millionths=None, error="INVALID_CONFIGURATION")
    return batch


def later(strategy, owner, total_used):
    seq = [result(strategy, owner, i) for i in range(11, total_used + 1)]
    if seq:
        seq[0] = replace(seq[0], score_millionths=None, error="PORTFOLIO_FAILED")
    return seq
