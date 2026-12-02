from pathlib import Path

from fixtures import BLOCK, SEED, later, opening, result
from prompt_contract import build_request


def requests():
    for strategy in ("spread", "tangency"):
        start = opening(strategy)
        for label, stage in [("initial8", []), ("topup2", start[:8])]:
            yield f"{strategy}-{label}.json", build_request(strategy, BLOCK, "opening", stage, [], SEED)
        for mode in ("shown", "withheld"):
            eight = [result(strategy, "opening", slot) for slot in range(1, 9)]
            yield f"{strategy}-{mode}-slot9.json", build_request(strategy, BLOCK, mode, eight, [], SEED)
            for used in (10, 11, 63):
                yield f"{strategy}-{mode}-slot{used+1}.json", build_request(strategy, BLOCK, mode, start, later(strategy, mode, used), SEED)


if __name__ == "__main__":
    for name, payload in requests():
        Path("examples", name).write_bytes(payload)
