"""Local recovery of journaled Stage 3 live requests. Recovery operations never send a request."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import time
from uuid import uuid4

from . import calls
from llm_pipeline.stage3_search.v46.receipt import provider_text

MAX_ATTEMPTS = 3
NAME = re.compile(r"(opening|financial|scalar)_\d{3}\.json")


def read(path):
    return json.loads(path.read_bytes())


def record(path, value):
    data = calls._encoded(value)
    if path.exists():
        if path.read_bytes() != data:
            raise RuntimeError(f"Existing recovery record differs: {path}")
    else:
        calls._save_once(path, data)


def sync_dir(folder):
    fd = os.open(folder, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def bind(root, name):
    if not NAME.fullmatch(name):
        raise ValueError("Expected a registered trial filename, e.g. scalar_041.json")
    intent = root / "intents" / name
    request = root / "requests" / name
    dispatch = read(intent)
    digest = hashlib.sha256(request.read_bytes()).hexdigest()
    rates = [str(rate) for rate in calls.R.PRICES[calls.R.MODEL]]
    if (name != f"{dispatch['arm']}_{dispatch['trial']:03d}.json" or digest != dispatch["request_sha256"]
            or dispatch["model"] != calls.R.MODEL or dispatch["rates"] != rates):
        raise RuntimeError("Intent does not match the original request, trial or tariff")
    return intent, digest


def attempts(root, name):
    return sorted((root / "dispatch_journal" / name[:-5]).glob("attempt_[0-9][0-9][0-9]"))


def start_attempt(root, name):
    intent, digest = bind(root, name)
    previous = attempts(root, name)
    if previous:
        last = previous[-1]
        if not (last / "retry_approved.json").exists() or os.path.samefile(intent, last / "intent.json"):
            raise RuntimeError("Previous dispatch requires reconciliation")
    if len(previous) >= MAX_ATTEMPTS:
        raise RuntimeError("Per-trial dispatch limit reached")
    folder = root / "dispatch_journal" / name[:-5] / f"attempt_{len(previous)+1:03d}"
    folder.mkdir(parents=True)
    os.link(intent, folder / "intent.json")
    meta = {"attempt_id": str(uuid4()), "request_sha256": digest, "trial_file": name,
            "strategy": root.name, "block": root.parent.parent.name + "/" + root.parent.name,
            "model": calls.R.MODEL, "created_utc": datetime.now(timezone.utc).isoformat()}
    record(folder / "meta.json", meta)
    sync_dir(folder.parent)
    sync_dir(folder.parent.parent)
    sync_dir(root)
    return folder


def rejection(exc, sdk):
    # The frozen adapter wraps Anthropic's rate-limit and overload status exceptions.
    cause = exc.__cause__
    if not isinstance(cause, sdk.APIStatusError) or cause.status_code not in (429, 529):
        return None
    headers = cause.response.headers
    request_id = headers.get("request-id")
    body = cause.body if isinstance(cause.body, dict) else {}
    detail = body.get("error", body)
    if not isinstance(detail, dict) or not request_id:
        return None
    kind = detail.get("type")
    if kind not in {"rate_limit_error", "overloaded_error"}:
        return None
    now = time.time()
    delay = headers.get("retry-after")
    allowed = headers.get("x-should-retry", "").lower() != "false"
    details = detail.get("details")
    error_code = details.get("error_code") if isinstance(details, dict) else None
    error_text = str(detail.get("message", "")).lower()
    if error_code == "enforced_spend_limit_reached" or any(term in error_text for term in ("spend_limit", "spending limit", "spend limit", "credit balance")):
        allowed = False
    until = now
    if delay is not None:
        try:
            seconds = float(delay)
            if not math.isfinite(seconds) or seconds < 0:
                raise ValueError()
            until += seconds
        except ValueError:
            try:
                until = parsedate_to_datetime(delay).timestamp()
            except (TypeError, ValueError, OverflowError):
                allowed = False
    return {"http_status": cause.status_code, "error_type": kind, "error_code": error_code, "request_id": request_id,
            "retry_after": delay, "retry_after_unix": until, "retry_allowed": allowed}


class JournalAdapter:
    def __init__(self, root, wrapped):
        self.root = root
        self.wrapped = wrapped

    def send(self, body):
        # PilotCalls holds the portfolio lock, writes the request and intent, and checks
        # every previous receipt before invoking this method.
        pending = outstanding(self.root)
        if len(pending) != 1:
            raise RuntimeError("Expected exactly one pending intent under the writer lock")
        name, = pending
        if (self.root / "requests" / name).read_bytes() != body:
            raise RuntimeError("Dispatched body differs from the pending request")
        folder = start_attempt(self.root, name)
        try:
            text, response, usage = self.wrapped.send(body)
        except Exception as exc:
            rejected = rejection(exc, self.wrapped.anthropic)
            if rejected is not None:
                event(folder, "rejected.json", rejected)
            raise
        original = {**response, "usage": usage, "_text": text, "_pilot_request_sha256": read(folder / "meta.json")["request_sha256"]}
        event(folder, "received.json", original)
        return text, response, usage


def outstanding(root):
    return [p.name for p in sorted((root / "intents").glob("*.json")) if not (root / "replies" / p.name).exists()]


@contextmanager
def stopped_writer(root):
    if not (root / "manifest.json").is_file():
        raise ValueError("Provide the portfolio archive containing its manifest")
    # The runner owns the repetition lock across both portfolios and takes the portfolio lock during each call.
    with (root.parent / "run.lock").open("r") as run_lock, (root / ".pilot-calls.lock").open("a+b") as local_lock:
        for lock in (run_lock, local_lock):
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError("The runner is active. Wait for it to exit.") from exc
        yield


def verify_pin(root):
    from . import recoverable_live
    marker = read(root.parent / "dispatch_protocol.json")
    src = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(__file__), Path(recoverable_live.__file__))}
    freeze_file, = root.parent.glob("repetition_*_freeze.json")
    if (marker.get("version") != 1 or marker["sources"] != src
            or marker["freeze_sha256"] != hashlib.sha256(freeze_file.read_bytes()).hexdigest()
            or read(freeze_file)["portfolio_manifest_sha256"].get(root.name) != hashlib.sha256((root / "manifest.json").read_bytes()).hexdigest()):
        raise RuntimeError("Recovery source or archive differs from its frozen manifest")


def identify_interruption(root, name):
    """Bind an interrupted pre-dispatch journal without inferring whether the provider executed."""
    intent, digest = bind(root, name)
    directories = attempts(root, name)
    if directories:
        last = directories[-1]
        pinned = last / "intent.json"
        if not pinned.exists():
            os.link(intent, pinned)
        if os.path.samefile(intent, pinned):
            if not (last / "meta.json").exists():
                record(last / "meta.json", {"attempt_id": str(uuid4()), "request_sha256": digest,
                       "trial_file": name, "strategy": root.name, "model": calls.R.MODEL,
                       "block": root.parent.parent.name + "/" + root.parent.name,
                       "created_utc": datetime.now(timezone.utc).isoformat(), "identified_after_interruption": True})
            return current_attempt(root, name)
    start_attempt(root, name)
    return current_attempt(root, name)


def event(folder, name, value=None):
    """Bind a saved provider event to this dispatch, even when two requests had identical bytes."""
    meta = read(folder / "meta.json")
    path = folder / name
    if value is not None:
        record(path, {"attempt": meta, "payload": value})
    payload = read(path)
    if payload["attempt"] != meta:
        raise RuntimeError("Provider event belongs to a different dispatch")
    return payload["payload"]


def current_attempt(root, name):
    intent, digest = bind(root, name)
    available = attempts(root, name)
    if not available or not (available[-1] / "meta.json").is_file():
        raise RuntimeError("Incomplete pre-dispatch journal. Preserve the archive for operator investigation.")
    folder = available[-1]
    if not os.path.samefile(folder / "intent.json", intent):
        raise RuntimeError("Attempt and pending intent identity differ; preserve the archive for investigation")
    meta = read(folder / "meta.json")
    if (meta["request_sha256"] != digest or meta["trial_file"] != name or meta["strategy"] != root.name
            or meta["block"] != root.parent.parent.name + "/" + root.parent.name or meta["model"] != calls.R.MODEL):
        raise RuntimeError("Attempt identity differs from the pending request")
    return folder, meta


def check_receipt(root, response, digest):
    if (not isinstance(response, dict) or not isinstance(response.get("id"), str)
            or not response["id"].startswith("msg_") or response.get("role") != "assistant"
            or response.get("type") != "message" or response.get("model") != calls.R.MODEL):
        raise ValueError("Expected the original provider assistant response from the pinned model")
    if "_pilot_request_sha256" in response and response["_pilot_request_sha256"] != digest:
        raise ValueError("Recovered receipt belongs to a different request")
    calls._counts(response.get("usage"))
    text = provider_text(response)
    for receipt in root.parent.glob("*/replies/*.json"):
        if read(receipt).get("id") == response["id"]:
            raise ValueError("Provider message ID is already recorded")
    return {**response, "_text": text, "_pilot_request_sha256": digest}


def provider_evidence(path, meta):
    if path is None or not path.is_file():
        raise ValueError("Provide independent provider or transport evidence for this attempt")
    evidence = read(path)
    for key in ("attempt_id", "request_sha256", "trial_file", "strategy", "block", "model"):
        if evidence.get(key) != meta[key]:
            raise ValueError(f"External evidence has a different {key}")
    for key in ("provider_reference", "verified_by", "evidence_text"):
        if not isinstance(evidence.get(key), str) or not evidence[key].strip():
            raise ValueError(f"External evidence needs {key}")
    return evidence


def reconcile(root, name, attempt_id, action, evidence_path=None):
    if not NAME.fullmatch(name):
        raise ValueError("Invalid trial filename")
    previous = attempts(root, name)
    if not previous or read(previous[-1] / "meta.json")["attempt_id"] != attempt_id:
        raise ValueError("Unknown or stale attempt identifier")
    folder = previous[-1]
    reply_path = root / "replies" / name
    if reply_path.exists():
        # Standard receipt installation may have finished before an operator resumed.
        existing = read(reply_path)
        if (existing.get("_pilot_request_sha256") != read(folder / "meta.json")["request_sha256"]
                or existing.get("_text") != provider_text(existing)):
            raise ValueError("The existing receipt is inconsistent")
        return "Receipt already saved"
    if not (root / "intents" / name).exists() and (folder / "retry_approved.json").exists():
        return "Retry already prepared"
    folder, meta = current_attempt(root, name)
    captured = folder / "received.json"
    rejected = folder / "rejected.json"
    if action == "use-receipt":
        if rejected.exists() or (folder / "retry_approved.json").exists():
            raise ValueError("A rejected dispatch cannot have a successful response")
        if captured.exists():
            response = event(folder, "received.json")
        else:
            evidence = provider_evidence(evidence_path or (folder / "external_evidence.json"), meta)
            if (evidence.get("outcome") != "response_recovered" or not isinstance(evidence.get("response"), dict)
                    or evidence.get("message_id") != evidence["response"].get("id")):
                raise ValueError("Evidence must identify the provider response and message ID")
            response = evidence["response"]
        receipt = check_receipt(root, response, meta["request_sha256"])
        if not captured.exists():
            record(folder / "external_evidence.json", evidence)
        record(reply_path, receipt)
        return "Recovered original receipt; normal budget accounting includes its usage"
    if action != "prepare-retry" or captured.exists() or len(previous) >= MAX_ATTEMPTS:
        raise ValueError("Retry unavailable for this attempt")
    if rejected.exists():
        info = event(folder, "rejected.json")
        if not info["retry_allowed"] or time.time() < info["retry_after_unix"]:
            raise ValueError("Provider forbids retry or the Retry-After interval has not elapsed")
        reason = "provider_rejection"
    else:
        evidence = provider_evidence(evidence_path or (folder / "external_evidence.json"), meta)
        if (evidence.get("outcome") != "confirmed_unexecuted_unbilled"
                or evidence.get("executed") is not False or evidence.get("billed") is not False):
            raise ValueError("Retry needs independent confirmation that this attempt was never executed and never billed")
        record(folder / "external_evidence.json", evidence)
        reason = "provider_confirmed_no_execution"
    record(folder / "retry_approved.json", {"attempt_id": attempt_id, "reason": reason, "request_sha256": meta["request_sha256"]})
    intent = root / "intents" / name
    # The exact original intent remains durably hard-linked in this attempt's journal.
    if not os.path.samefile(intent, folder / "intent.json"):
        raise RuntimeError("Intent identity changed; retry preparation aborted")
    intent.unlink()
    sync_dir(intent.parent)
    return "Retry prepared. The same live command may now resubmit the saved request once."


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("status", "use-receipt", "prepare-retry", "identify-interruption"))
    parser.add_argument("portfolio_dir", type=Path)
    parser.add_argument("--trial-file")
    parser.add_argument("--attempt-id")
    parser.add_argument("--evidence", type=Path)
    args = parser.parse_args(argv)
    root = args.portfolio_dir
    with stopped_writer(root):
        verify_pin(root)
        if args.action == "status":
            pending = {}
            for name in outstanding(root):
                try:
                    folder, meta = current_attempt(root, name)
                except RuntimeError as exc:
                    pending[name] = {"state": "inspect_pre_dispatch_binding", "detail": str(exc)}
                    continue
                pending[name] = {**meta, "provider_rejection": event(folder, "rejected.json") if (folder / "rejected.json").exists() else None,
                                 "original_response_captured": (folder / "received.json").exists()}
            print(json.dumps({"pending": pending}, indent=2))
        elif args.action == "identify-interruption":
            if args.trial_file not in outstanding(root):
                parser.error("Specify the pending --trial-file shown by status.")
            _, meta = identify_interruption(root, args.trial_file)
            print(json.dumps(meta, indent=2))
        else:
            if not args.attempt_id or not args.trial_file:
                parser.error("Copy the exact --trial-file and --attempt-id from status.")
            print(reconcile(root, args.trial_file, args.attempt_id, args.action, args.evidence))


if __name__ == "__main__":
    main()
