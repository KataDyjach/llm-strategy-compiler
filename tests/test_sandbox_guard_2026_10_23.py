"""When Docker itself fails, run_in_sandbox raises SandboxUnavailable (the runner stops instead of paying for attempts
that cannot be graded); a crash of the generated code (exit code 1) is returned as a result."""
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llm_pipeline.stage2_codegen import grader_l1  # noqa: E402


class R:
    def __init__(self, rc, err):
        self.returncode, self.stderr = rc, err


def test_docker_failure_stops(tmp_path, monkeypatch):
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: R(125, "docker: Cannot connect to the Docker daemon at unix:///var/run/docker.sock"))
    with pytest.raises(grader_l1.SandboxUnavailable):
        grader_l1.run_in_sandbox(tmp_path / "m.py", [], tmp_path)


def test_code_crash_is_returned(tmp_path, monkeypatch):
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: R(1, "Traceback ...\nValueError: x"))
    assert grader_l1.run_in_sandbox(tmp_path / "m.py", [], tmp_path)["exit_code"] == 1
