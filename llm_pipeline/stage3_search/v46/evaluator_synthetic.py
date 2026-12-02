"""Declared synthetic score surface for the development experiment (protocol 4.6, amendment page 3: 'a declared synthetic surface
where every legal proposal can be evaluated'). It is NOT the bond evaluator and carries no financial information.
Score of a canonical configuration, in integer millionths: 0.30 + the sum of one fixed effect per setting value (drawn once from
N(0, 0.15) with a seed of strategy, setting and value) + 0.10 if factors >= 5 and pricing_alpha is restricted + a fixed
configuration-specific term from N(0, 0.05). Deterministic failures: FIT_FAILED for 2% of configurations, PORTFOLIO_FAILED
for a further 1%, both chosen by a hash of the configuration. The same configuration always gives the same result."""
import hashlib, json, random
VERSION = "synthetic-surface-v1"

def _h(*parts):
    return int(hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest(), 16)

def evaluate(strategy, config):
    """(score_millionths, None) or (None, error code)."""
    key = _h(VERSION, strategy, sorted(config.items()))
    if key % 100 < 2:
        return None, "FIT_FAILED"
    if key % 100 == 2:
        return None, "PORTFOLIO_FAILED"
    s = 0.30
    for name, value in sorted(config.items()):
        s += random.Random(_h(VERSION, strategy, name, value)).gauss(0, 0.15)
    if config.get("factors", 0) >= 5 and config.get("pricing_alpha") == "restricted":
        s += 0.10
    s += random.Random(key).gauss(0, 0.05)
    return round(s * 1e6), None
