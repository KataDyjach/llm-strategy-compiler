"""Stage 3 bond evaluator, catalogue, score cache and classical search adapters (protocol 4.6, consolidated).

Public interface:  evaluator.interface.BondEvaluator, an object called as evaluate(strategy, canonical_config) that returns
(score in integer millionths, None) or (None, "FIT_FAILED" | "PORTFOLIO_FAILED" | "UNDEFINED_SCORE").
Everything else (monthly returns, costs, holdings, unrounded scores, later-period results) stays inside the cache directory."""
