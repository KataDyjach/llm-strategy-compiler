"""Durable single-flight model calls and usage-based cost estimates for one experiment block."""
import fcntl
import hashlib
import json
import os
from decimal import Decimal
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

from llm_pipeline.stage3_search.v46 import runner as R
from llm_pipeline.stage3_search.v46.receipt import provider_text

MILLION = Decimal(1_000_000)
TOKEN_FIELDS = ("input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
# The adapter sends one UTF-8 text message. One token per byte plus room for
# provider framing gives a conservative pre-call estimate under the pinned tariff.
FRAMING_ALLOWANCE = 8192


def _save_once(path, data):
    # Install an fsynced file atomically; never replace an earlier receipt/intent.
    with NamedTemporaryFile(dir=path.parent, suffix=".partial", delete=False) as tmp:
        name = tmp.name
        try:
            tmp.write(data)
            tmp.flush()
            os.fsync(tmp.fileno())
            os.link(name, path)
            fd = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        finally:
            os.unlink(name)


def _encoded(value):
    return json.dumps(value, allow_nan=False, sort_keys=True).encode("utf-8")


def _counts(usage):
    if not isinstance(usage, dict):
        raise RuntimeError("Missing provider token usage; reconcile the saved receipt.")
    counts = {}
    for key in TOKEN_FIELDS:
        number = usage.get(key) if key in TOKEN_FIELDS[:2] else usage.get(key, 0)
        if number is None and key in TOKEN_FIELDS[2:]:
            number = 0
        if type(number) is not int or number < 0:
            raise RuntimeError(f"Invalid provider usage for {key}; reconcile the receipt.")
        counts[key] = number
    return counts


class PilotCalls:
    """Hold one job-wide request lock and retain the send intent across crashes."""

    def __init__(self, root, adapter, ceiling_usd, *, stop_path=None):
        self.root = Path(root)
        self.adapter = adapter
        self.stop_path = stop_path
        self.ceiling = Decimal(str(ceiling_usd))
        if not self.ceiling.is_finite() or self.ceiling < 0:
            raise ValueError("Pilot dollar ceiling must be finite and nonnegative.")
        self.rates = tuple(Decimal(str(rate)) for rate in R.PRICES[R.MODEL])
        for folder in ("requests", "replies", "intents"):
            (self.root / folder).mkdir(parents=True, exist_ok=True)

    def _ledger(self):
        totals = {}
        usd_total = Decimal(0)
        # An interrupted send may have been charged. Until reconciled, allowing
        # even a different new call could exceed the ceiling.
        for path in sorted((self.root / "intents").glob("*.json")):
            intent = json.loads(path.read_bytes())
            reply = self.root / "replies" / path.name
            if not reply.exists():
                raise RuntimeError(f"Unresolved dispatch {path.name}; check provider records before any further call.")
            receipt = json.loads(reply.read_bytes())
            provider_text(receipt)
            if path.name != f"{intent['arm']}_{intent['trial']:03d}.json":
                raise RuntimeError(f"Wrong arm or trial in {path.name}.")
            req = self.root / "requests" / path.name
            if intent["model"] != R.MODEL or intent["rates"] != list(map(str, self.rates)):
                raise RuntimeError("Recorded model or tariff differs from the current adapter.")
            if (receipt["_pilot_request_sha256"] != intent["request_sha256"]
                    or hashlib.sha256(req.read_bytes()).hexdigest() != intent["request_sha256"]):
                raise RuntimeError(f"Request fingerprint mismatch in {path.name}.")
            counts = _counts(receipt["usage"])
            usd = sum(counts[field] * rate for field, rate in zip(TOKEN_FIELDS, self.rates)) / MILLION
            arm = intent["arm"]
            row = totals.setdefault(arm, {"calls": 0, "usd": Decimal(0), "usage": dict.fromkeys(TOKEN_FIELDS, 0)})
            row["calls"] += 1
            row["usd"] += usd
            usd_total += usd
            for field, amount in counts.items():
                row["usage"][field] += amount
        return usd_total, totals

    def summary(self):
        usd, arms = self._ledger()
        return {"usd": float(usd), "calls": sum(row["calls"] for row in arms.values()),
                "arms": {arm: {**row, "usd": float(row["usd"])} for arm, row in arms.items()}}

    def call(self, arm, body, trial_id):
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]*", arm) or type(trial_id) is not int or trial_id < 1:
            raise ValueError("Invalid pilot arm or trial ID.")
        if not isinstance(body, bytes):
            raise TypeError("The pilot request must be UTF-8 bytes.")
        name = f"{arm}_{trial_id:03d}.json"
        relative = f"requests/{name}"
        req = self.root / relative
        reply = self.root / "replies" / name
        intent = self.root / "intents" / name
        digest = hashlib.sha256(body).hexdigest()
        with (self.root / ".pilot-calls.lock").open("a+b") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if req.exists() and req.read_bytes() != body:
                raise RuntimeError(f"Pending or completed {relative} has different request bytes.")
            if reply.exists() and not intent.exists():
                raise RuntimeError(f"Unbound receipt {name}; reconcile before proceeding.")
            spent, _ = self._ledger()
            if reply.exists():
                return provider_text(json.loads(reply.read_bytes())), relative
            if self.stop_path is not None and self.stop_path.exists():
                raise SystemExit("Graceful stop requested. Confirmed replies are saved; no new request sent.")
            reserve = ((len(body) + FRAMING_ALLOWANCE) * max(self.rates[0], self.rates[2], self.rates[3])
                       + R.MAX_TOKENS * self.rates[1]) / MILLION
            if spent + reserve > self.ceiling:
                raise RuntimeError(f"Pilot ceiling before dispatch: used USD {spent}, conservative reserve USD {reserve}, ceiling USD {self.ceiling}.")
            if not req.exists():
                _save_once(req, body)
            _save_once(intent, _encoded({"arm": arm, "trial": trial_id, "model": R.MODEL,
                                         "rates": list(map(str, self.rates)), "request_sha256": digest}))
            try:
                text, raw, usage = self.adapter.send(body)
            except Exception as exc:
                raise RuntimeError(f"Dispatch {name} has no confirmed receipt ({type(exc).__name__}); reconcile before retry.") from exc
            _save_once(reply, _encoded({**raw, "_text": text, "usage": usage, "_pilot_request_sha256": digest}))
            self._ledger()    # Fail closed if stored usage is incomplete.
            return provider_text(json.loads(reply.read_bytes())), relative
