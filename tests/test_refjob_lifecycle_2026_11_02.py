"""The reference-job lifecycle: the supervisor tools/refjob_2026_11_02.py and the four shell
scripts, run in an isolated copy with fake jobs and a fake pytest. Each case is one failure mode:
  failed pre-flight starts nothing and leaves no lock; a second launch is refused while a job runs; stop ends the job's process group
  and the lock is free afterwards; a finished job writes 'EXIT 0'; the band is bound to the named refit's manifest, refuses changed
  targets, an unknown stamp and a failed refit; a stale record (supervisor gone) is removed by stop; stop of the other job is refused."""
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.system
SCRIPTS = ["refjob_2026_11_02.py", "launch_refit_2026_11_02.sh", "stop_refit_2026_11_02.sh", "launch_band_2026_11_02.sh",
           "stop_band_2026_11_02.sh", "targets_manifest_2026_11_02.py"]


def _setup(tmp_path: Path) -> Path:
    if sys.platform.startswith("win"):
        pytest.skip("Unix only")
    p = tmp_path / "proj"
    for d in ("tools", "bin", "logs", "data/_build", "data/stage2_levels/oracle_1/L2/targets", "data/stage2_l1/targets"):
        (p / d).mkdir(parents=True)
    for f in SCRIPTS:
        shutil.copy(ROOT / "tools" / f, p / "tools" / f)
    (p / "bin/python3").write_text('#!/bin/bash\nif [ "$1" = "-m" ] && [ "$2" = "pytest" ]; then '
                                   'if [ "${PROBE_TESTS_FAIL:-}" = "1" ]; then echo "1 failed"; exit 1; fi; echo "27 passed"; exit 0; fi\n'
                                   f'exec {sys.executable} "$@"\n')
    (p / "tools/run_refit_2026_11_02.sh").write_text(
        '#!/bin/bash\nS=${REFIT_STAMP:-none}\nmkdir -p "data/_build/before_refit_$S"\necho "t $S" > data/stage2_levels/oracle_1/L2/targets/x.txt\n'
        'if [ "${PROBE_FAIL:-}" = "1" ]; then echo "simulated failure"; exit 1; fi\n'
        'for i in $(seq 1 ${PROBE_SECONDS:-3}); do echo "working $i"; sleep 1; done\n'
        'python3 tools/targets_manifest_2026_11_02.py write "$S" || exit 1\necho "REFIT 2026-11-02 DONE"\n')
    (p / "tools/l5_band_rebuild_2026_11_02.py").write_text('import sys, time\nprint("args", sys.argv[1:])\ntime.sleep(2)\nprint("L5 BAND REBUILT")\n')
    for f in (p / "bin/python3", p / "tools/run_refit_2026_11_02.sh"):
        f.chmod(0o755)
    return p


def _sh(p: Path, cmd: str, **env) -> subprocess.CompletedProcess:
    e = {**os.environ, "PATH": f"{p / 'bin'}:{os.environ['PATH']}", **env}
    return subprocess.run(cmd, shell=True, cwd=p, capture_output=True, text=True, env=e, timeout=120)


def _status(p: Path, kind: str) -> list:
    return sorted((p / "logs").glob(f"{kind}_*.status"))


def _lock_free(p: Path) -> bool:
    r = _sh(p, "python3 tools/refjob_2026_11_02.py status")
    return "lock held: False" in r.stdout


def test_failed_preflight_starts_nothing_and_leaves_no_lock(tmp_path):
    p = _setup(tmp_path)
    r = _sh(p, "bash tools/launch_refit_2026_11_02.sh", PROBE_TESTS_FAIL="1")
    assert r.returncode == 1 and "PRE-FLIGHT TESTS FAILED" in r.stdout, r.stdout + r.stderr
    assert _status(p, "refit")[0].read_text().startswith("EXIT_PREFLIGHT") and not list((p / "data/_build").glob("before_refit_*"))
    assert _lock_free(p) and not (p / "data/_build/reference_job.json").exists()
    r = _sh(p, "bash tools/launch_refit_2026_11_02.sh", PROBE_SECONDS="1")          # the retry works
    assert "refit started" in r.stdout, r.stdout + r.stderr


def test_immediate_failure_is_reported_and_lock_free(tmp_path):
    p = _setup(tmp_path)
    r = _sh(p, "bash tools/launch_refit_2026_11_02.sh", PROBE_FAIL="1")
    assert r.returncode == 1 and "ENDED AT ONCE" in r.stdout and _lock_free(p), r.stdout


def test_running_job_refuses_a_second_launch_and_stop_ends_it(tmp_path):
    p = _setup(tmp_path)
    r = _sh(p, "bash tools/launch_refit_2026_11_02.sh", PROBE_SECONDS="30")
    assert "refit started" in r.stdout, r.stdout + r.stderr
    assert not _lock_free(p)
    r2 = _sh(p, "bash tools/launch_refit_2026_11_02.sh", PROBE_SECONDS="30")
    assert r2.returncode == 1 and "BUSY" in r2.stdout, r2.stdout
    assert len(_status(p, "refit")) == 0                                              # the first job untouched, no second status
    r3 = _sh(p, "bash tools/stop_band_2026_11_02.sh")
    assert r3.returncode == 1 and "not 'band'" in r3.stdout                           # the other job's stop refuses
    r4 = _sh(p, "bash tools/stop_refit_2026_11_02.sh")
    assert "sent TERM" in r4.stdout and "released the lock" in r4.stdout, r4.stdout
    assert _lock_free(p) and _status(p, "refit")[0].read_text().startswith("EXIT ")


def test_finished_refit_then_band_bound_to_its_manifest(tmp_path):
    p = _setup(tmp_path)
    r = _sh(p, "bash tools/launch_refit_2026_11_02.sh", PROBE_SECONDS="1")
    stamp = r.stdout.split("stamp ")[1].split()[0]
    for _ in range(30):
        time.sleep(1)
        if (p / f"logs/refit_{stamp}.status").exists():
            break
    assert (p / f"logs/refit_{stamp}.status").read_text().strip() == "EXIT 0" and _lock_free(p)
    assert (p / f"data/_build/targets_manifest_{stamp}.json").exists() and (p / f"data/_build/before_refit_{stamp}").exists()
    (p / "data/_build/targets_manifest_99999999_999999.json").write_text("{}")         # a newer, bogus manifest must be ignored
    assert "no status file" in _sh(p, "bash tools/launch_band_2026_11_02.sh 19990101_000000").stdout
    (p / "logs/refit_bad.status").write_text("EXIT 1\n")
    assert "not rebuilt on a failed refit" in _sh(p, "bash tools/launch_band_2026_11_02.sh bad").stdout
    r = _sh(p, f"bash tools/launch_band_2026_11_02.sh {stamp}")
    assert "band rebuild started" in r.stdout, r.stdout + r.stderr
    for _ in range(30):
        time.sleep(1)
        if _status(p, "l5_band_rebuild"):
            break
    log = next((p / "logs").glob("l5_band_rebuild_*.log")).read_text()
    assert f"targets_manifest_{stamp}.json" in log and "L5 BAND REBUILT" in log and _lock_free(p)
    (p / "data/stage2_levels/oracle_1/L2/targets/x.txt").write_text("changed")           # targets changed: refused
    r = _sh(p, f"bash tools/launch_band_2026_11_02.sh {stamp}")
    assert "not those of refit" in r.stdout and _lock_free(p), r.stdout


def test_stale_record_is_removed_by_stop(tmp_path):
    p = _setup(tmp_path)
    (p / "data/_build/reference_job.json").write_text('{"job": "refit", "stamp": "x", "supervisor_pid": 999999, "pgid": 999998}')
    r = _sh(p, "bash tools/stop_refit_2026_11_02.sh")
    assert "stale record was removed" in r.stdout and not (p / "data/_build/reference_job.json").exists()
