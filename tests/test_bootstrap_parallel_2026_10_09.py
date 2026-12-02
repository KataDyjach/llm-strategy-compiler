"""The bootstrap on several processes gives the same numbers as on one, and pipeline.py passes --boot-jobs
through. Full check against a single-process run: tools/check_bootstrap_parallel_2026_10_09.py."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "reference_pipeline"))
import kpp_bootstrap  # noqa: E402


def _data():
    rng = np.random.default_rng(1)
    T, N, L, K = 40, 100, 4, 2
    periods = np.repeat(np.arange(T), N)
    Z = np.column_stack([rng.normal(size=(T * N, L - 1)), np.ones(T * N)])
    G = rng.normal(size=(L, K))
    G[1, :] = 0.0
    F = rng.normal(size=(T, K)) * 0.05 + 0.02
    r = np.einsum("nk,nk->n", Z @ G, F[periods]) + rng.normal(scale=0.05, size=T * N)
    return Z, r, periods, K, [f"c{i}" for i in range(L)]


def test_jobs_do_not_change_the_numbers():
    Z, r, periods, K, names = _data()
    a = kpp_bootstrap.bootstrap_both(Z, r, periods, K, names, n_sim=10, n_jobs=1, verbose=False)
    b = kpp_bootstrap.bootstrap_both(Z, r, periods, K, names, n_sim=10, n_jobs=2, verbose=False)
    assert a == b


def test_both_equals_the_two_separate_tests():
    Z, r, periods, K, names = _data()
    p, w, rows = kpp_bootstrap.bootstrap_both(Z, r, periods, K, names, n_sim=10, verbose=False)
    p1, w1, _ = kpp_bootstrap.bootstrap_alpha(Z, r, periods, K, n_sim=10, verbose=False)
    assert (p, w) == (p1, w1)
    assert rows == kpp_bootstrap.bootstrap_gamma_beta(Z, r, periods, K, names, n_sim=10, verbose=False)


def test_pipeline_passes_boot_jobs():
    src = (ROOT / "reference_pipeline" / "pipeline.py").read_text(encoding="utf-8")
    assert '"--boot-jobs", type=int, default=1' in src
    assert "BOOT_JOBS = args.boot_jobs" in src
    assert "n_jobs=BOOT_JOBS, alpha_mode=BOOT_ALPHA_MODE" in src   # the alpha mode is passed too
    assert '"jobs": BOOT_JOBS' in src
