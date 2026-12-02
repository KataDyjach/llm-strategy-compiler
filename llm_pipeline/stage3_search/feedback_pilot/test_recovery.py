import json
from unittest.mock import Mock

import anthropic
import httpx
import pytest

from . import calls, followon, followon_live, recoverable_live, recovery
from .test_followon import FictionalMarket

TRIAL = "scalar_009.json"
BODY = b"identical test prompt"


def receipt(text="{}", id="msg_original"):
    return {"type": "message", "role": "assistant", "model": calls.R.MODEL, "id": id,
            "content": [{"type": "text", "text": text}], "usage": {"input_tokens": 100, "output_tokens": 10}}


class Provider:
    anthropic = anthropic

    def __init__(self, *steps):
        self.steps = list(steps)
        self.seen = []

    def send(self, body):
        self.seen.append(body)
        step = self.steps.pop(0)
        if isinstance(step, BaseException):
            raise step
        return step["content"][0]["text"], step, step["usage"]


def rejected(status=429, reason=None, code=None, **headers):
    kind = "rate_limit_error" if status == 429 else "overloaded_error"
    raw = {"error": {"type": kind, "message": reason or kind}}
    if code is not None:
        raw["error"]["details"] = {"error_code": code}
    response = httpx.Response(status, json=raw, headers={"request-id": "req_limit", **headers},
                              request=httpx.Request("POST", "https://test.invalid/messages"))
    error = anthropic.APIStatusError(kind, response=response, body=raw)
    exc = calls.R.Transport("provider rejection")
    exc.__cause__ = error
    return exc


@pytest.fixture
def root(tmp_path):
    folder = tmp_path / "rep_002" / "llm"
    folder.mkdir(parents=True)
    (folder / "run.lock").touch()
    followon.freeze_repetition(folder, 2, "llm", FictionalMarket(), 10, "separate-pilot")
    return folder / "spread"


def make_calls(root, provider, monkeypatch):
    monkeypatch.setattr(recoverable_live.runner, "AnthropicAdapter", lambda: provider)
    wrapped = recoverable_live.pinned_adapter(root.parent, root.name)
    return calls.PilotCalls(root, wrapped, 2)


def run_one(callset):
    return callset.call("scalar", BODY, 9)


def inspect(root):
    folder, binding = recovery.current_attempt(root, TRIAL)
    return folder, binding


def apply(root, action, meta, proof=None):
    argv = [action, str(root), "--trial-file", TRIAL, "--attempt-id", meta["attempt_id"]]
    if proof:
        argv += ["--evidence", str(proof)]
    recovery.main(argv)


def proof(root, meta, **extra):
    p = root / "provider-export.json"
    p.write_text(json.dumps({**meta, "provider_reference": "provider-support-example",
                            "verified_by": "fixture reviewer", "evidence_text": "Test provider verified this exact transaction.",
                            **extra}))
    return p


@pytest.mark.parametrize("status", [429, 529])
def test_rejected_request_retry_requires_deliberate_reconciliation(root, monkeypatch, status):
    p = Provider(rejected(status), receipt())
    job = make_calls(root, p, monkeypatch)
    with pytest.raises(RuntimeError, match="no confirmed receipt"):
        run_one(job)
    folder, meta = inspect(root)
    assert recovery.event(folder, "rejected.json")["http_status"] == status
    with pytest.raises(RuntimeError, match="Unresolved"):
        run_one(job)
    recovery.main(["status", str(root)])
    apply(root, "prepare-retry", meta)
    apply(root, "prepare-retry", meta)
    original = (folder / "intent.json").read_bytes()
    assert len(p.seen) == 1 and not (root / "intents" / TRIAL).exists()
    run_one(job)
    run_one(job)
    assert p.seen == [BODY, BODY] and job.summary()["calls"] == 1
    assert (folder / "intent.json").read_bytes() == original


@pytest.mark.parametrize("failure", [rejected(**{"retry-after": "9999"}), rejected(**{"x-should-retry": "false"}),
                                     rejected(code="enforced_spend_limit_reached")])
def test_retry_limits(root, monkeypatch, failure):
    job = make_calls(root, Provider(failure), monkeypatch)
    with pytest.raises(RuntimeError):
        run_one(job)
    _, meta = inspect(root)
    with pytest.raises(ValueError, match="forbids retry"):
        apply(root, "prepare-retry", meta)


def test_timeout_without_confirmation_stops_both_arms_and_billed_missing_output_stays_blocked(root, monkeypatch):
    p = Provider(TimeoutError())
    job = make_calls(root, p, monkeypatch)
    with pytest.raises(RuntimeError):
        run_one(job)
    _, meta = inspect(root)
    with pytest.raises((ValueError, FileNotFoundError)):
        apply(root, "prepare-retry", meta)
    wrong = proof(root, {**meta, "strategy": "tangency"}, outcome="confirmed_unexecuted_unbilled", executed=False, billed=False)
    with pytest.raises(ValueError, match="different strategy"):
        apply(root, "prepare-retry", meta, wrong)
    billed = proof(root, meta, outcome="response_missing", executed=True, billed=True)
    with pytest.raises(ValueError):
        apply(root, "prepare-retry", meta, billed)
    with pytest.raises(RuntimeError, match="Unresolved"):
        job.call("financial", b"other", 9)
    assert len(p.seen) == 1


def test_provider_confirmed_nonexecution_and_no_billing_is_bound_to_one_attempt(root, monkeypatch):
    p = Provider(TimeoutError(), TimeoutError(), receipt())
    job = make_calls(root, p, monkeypatch)
    with pytest.raises(RuntimeError):
        run_one(job)
    folder, meta = inspect(root)
    verification = proof(root, meta, outcome="confirmed_unexecuted_unbilled", executed=False, billed=False)
    apply(root, "prepare-retry", meta, verification)
    assert recovery.read(folder / "external_evidence.json")["provider_reference"] == "provider-support-example"
    with pytest.raises(RuntimeError):
        run_one(job)
    _, new = inspect(root)
    assert meta["attempt_id"] != new["attempt_id"]
    with pytest.raises(ValueError, match="stale"):
        apply(root, "prepare-retry", meta, verification)
    with pytest.raises(ValueError, match="different attempt_id"):
        apply(root, "prepare-retry", new, verification)
    apply(root, "prepare-retry", new, proof(root, new, outcome="confirmed_unexecuted_unbilled", executed=False, billed=False))
    run_one(job)
    assert len(p.seen) == 3


def test_charge_and_original_response_recovered_once(root, monkeypatch):
    p = Provider(TimeoutError())
    job = make_calls(root, p, monkeypatch)
    with pytest.raises(RuntimeError):
        run_one(job)
    _, meta = inspect(root)
    raw = receipt('{"x":1}')
    verified = proof(root, meta, outcome="response_recovered", message_id=raw["id"], response=raw)
    apply(root, "use-receipt", meta, verified)
    apply(root, "use-receipt", meta, verified)
    assert run_one(job)[0] == '{"x":1}'
    assert len(p.seen) == job.summary()["calls"] == 1
    assert job.summary()["usd"] == pytest.approx(0.0003)


def test_crash_after_response_reinstalls_bytes_without_send(root, monkeypatch):
    p = Provider(receipt())
    job = make_calls(root, p, monkeypatch)
    original = calls._save_once
    def crash(path, data):
        if path == root / "replies" / TRIAL:
            raise OSError("disk interruption")
        original(path, data)
    with monkeypatch.context() as local:
        local.setattr(calls, "_save_once", crash)
        with pytest.raises(OSError):
            run_one(job)
    folder, meta = inspect(root)
    apply(root, "use-receipt", meta)
    assert recovery.read(root / "replies" / TRIAL) == recovery.event(folder, "received.json")
    assert run_one(job)[0] == "{}" and len(p.seen) == 1


def test_wrong_rejection_and_fingerprint_refused(root, monkeypatch):
    job = make_calls(root, Provider(rejected()), monkeypatch)
    with pytest.raises(RuntimeError):
        run_one(job)
    folder, meta = inspect(root)
    logged = recovery.read(folder / "rejected.json")
    logged["attempt"]["attempt_id"] = "wrong"
    (folder / "rejected.json").write_text(json.dumps(logged))
    with pytest.raises(RuntimeError, match="different dispatch"):
        apply(root, "prepare-retry", meta)
    pin = root.parent / "dispatch_protocol.json"
    pin.write_text("{}")
    with pytest.raises(RuntimeError, match="differs"):
        recovery.main(["status", str(root)])


def test_live_archive_is_separate_and_pre_dispatch_gap_stays_blocked(root, monkeypatch):
    assert recoverable_live.LIVE_ARCHIVE != followon_live.LIVE_ARCHIVE
    p = Provider(receipt())
    job = make_calls(root, p, monkeypatch)
    with monkeypatch.context() as local:
        local.setattr(recovery, "start_attempt", Mock(side_effect=SystemExit))
        with pytest.raises(SystemExit):
            run_one(job)
    recovery.main(["status", str(root)])
    recovery.main(["identify-interruption", str(root), "--trial-file", TRIAL])
    folder, meta = inspect(root)
    with pytest.raises(RuntimeError, match="Unresolved"):
        run_one(job)
    assert len(p.seen) == 0


def test_active_run_cannot_be_reconciled(root, monkeypatch):
    job = make_calls(root, Provider(TimeoutError()), monkeypatch)
    with pytest.raises(RuntimeError):
        run_one(job)
    with followon.repetition_lock(root.parent):
        with pytest.raises(RuntimeError, match="active"):
            recovery.main(["status", str(root)])


def test_repeated_rejection_stops_after_three_dispatches(root, monkeypatch):
    p = Provider(rejected(), rejected(), rejected())
    job = make_calls(root, p, monkeypatch)
    for n in range(3):
        with pytest.raises(RuntimeError):
            run_one(job)
        _, meta = inspect(root)
        if n < 2:
            apply(root, "prepare-retry", meta)
    with pytest.raises(ValueError, match="unavailable"):
        apply(root, "prepare-retry", meta)
    assert len(p.seen) == 3


def test_guarded_live_command_fake_transport_resume_and_original_archive_collision(tmp_path, monkeypatch):
    assert recoverable_live.LIVE_ARCHIVE != followon_live.LIVE_ARCHIVE
    flags = ["--paid", "--opening", "random", "--repetition", "2", "--portfolio", "both",
             "--max-usd", "10", "--purpose", "separate-pilot"]
    monkeypatch.setenv("ANTHROPIC_API_KEY", "offline-fixture")
    monkeypatch.setattr(recoverable_live, "LIVE_ARCHIVE", tmp_path / "new")
    monkeypatch.setattr(followon_live, "LIVE_ARCHIVE", tmp_path / "legacy")
    monkeypatch.setattr(recoverable_live.table, "open_table", lambda _: FictionalMarket())
    old = tmp_path / "legacy/rep_002/random"
    old.mkdir(parents=True)
    (old / "repetition_02_freeze.json").write_text("{}")
    with pytest.raises(SystemExit):
        recoverable_live.main(flags)
    assert not (tmp_path / "new").exists()
    (old / "repetition_02_freeze.json").unlink()
    dispatched = []

    class Simulated:
        anthropic = anthropic

        def send(self, body):
            dispatched.append(body)
            if len(dispatched) == 2:
                raise rejected()
            # Testing chronology, cost and crash recovery: a readable invalid configuration uses one trial.
            raw = receipt("{}", "msg_" + str(len(dispatched)))
            return "{}", raw, raw["usage"]

    monkeypatch.setattr(recoverable_live.runner, "AnthropicAdapter", Simulated)
    with pytest.raises(RuntimeError, match="no confirmed receipt"):
        recoverable_live.main(flags)
    root = tmp_path / "new/rep_002/random/spread"
    [pending] = recovery.outstanding(root)
    _, meta = recovery.current_attempt(root, pending)
    recovery.main(["prepare-retry", str(root), "--trial-file", pending, "--attempt-id", meta["attempt_id"]])
    recoverable_live.main(flags)
    assert len(dispatched) == 113 and dispatched[1] == dispatched[2]
    recoverable_live.main(flags)
    assert len(dispatched) == 113
    for strategy in ("spread", "tangency"):
        summary = recovery.read(root.parent / strategy / "result.json")
        assert summary["api_usage"]["calls"] == 56
        assert all(s["slots"] == 64 for s in summary["arms"].values())
