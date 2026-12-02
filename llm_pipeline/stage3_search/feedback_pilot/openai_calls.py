"""One stateless OpenAI Responses request per trial, with durable receipts and spending limits."""
import argparse
from dataclasses import asdict, dataclass
from email.utils import parsedate_to_datetime
from decimal import Decimal
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import time
from uuid import uuid4

from .calls import FRAMING_ALLOWANCE, MILLION, _encoded, _save_once


ENDPOINT = "https://api.openai.com/v1/responses"
TOKEN_FIELDS = ("input_tokens", "cached_tokens", "cache_write_30m_tokens", "cache_write_12h_tokens",
                "output_tokens", "reasoning_tokens")
# The request does not select a cache-write lifetime. OpenAI's standard, implicit write uses 30 minutes.
WRITE_30M_MULTIPLIER = Decimal("1.25")
WRITE_12H_MULTIPLIER = Decimal("2.5")


@dataclass(frozen=True)
class OpenAISettings:
    model: str
    reasoning_effort: str
    max_output_tokens: int
    input_usd_per_million: float
    cached_input_usd_per_million: float
    output_usd_per_million: float

    def __post_init__(self):
        if not isinstance(self.model, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.\-]*", self.model):
            raise ValueError("Choose an OpenAI model identifier")
        if self.reasoning_effort not in {"none", "minimal", "low", "medium", "high", "xhigh", "max", "ultra"}:
            raise ValueError("Choose an explicit reasoning effort supported by the selected model")
        if type(self.max_output_tokens) is not int or self.max_output_tokens < 1:
            raise ValueError("Choose a positive output-token cap")
        prices = [Decimal(str(p)) for p in (self.input_usd_per_million, self.cached_input_usd_per_million,
                                             self.output_usd_per_million)]
        if (not all(p.is_finite() for p in prices) or
                not (prices[0] > 0 and prices[2] > 0 and 0 <= prices[1] <= prices[0])):
            raise ValueError("Invalid prices for the standard text token tariff")

    def as_dict(self):
        return asdict(self)

    def payload(self, body):
        return {"model": self.model, "input": [{"role": "user", "content": body.decode("utf-8")}],
                "max_output_tokens": self.max_output_tokens, "reasoning": {"effort": self.reasoning_effort},
                "service_tier": "default", "store": False}


class OpenAIProvider:
    def __init__(self):
        if not os.environ.get("OPENAI_API_KEY"):
            raise RuntimeError("Set OPENAI_API_KEY in the launch terminal")

    def send(self, payload, dispatch_id):
        import httpx
        headers = {"Authorization": "Bearer " + os.environ["OPENAI_API_KEY"],
                   "X-Client-Request-Id": dispatch_id}
        # One POST. Never retry or follow a redirect carrying a bearer token.
        response = httpx.post(ENDPOINT, json=payload, headers=headers, timeout=600, follow_redirects=False)
        response.raise_for_status()
        return response.json()


def _count(mapping, key, default=None):
    value = mapping.get(key, default)
    if type(value) is not int or value < 0:
        raise RuntimeError(f"Invalid Response usage field {key!r}")
    return value


def _usage(response):
    usage = response["usage"]
    details = usage.get("input_tokens_details") or {}
    writes = _count(details, "cache_write_tokens", 0)
    split = details.get("cache_write_tokens_details")
    short_writes, long_writes = writes, 0
    if split is not None:
        short_writes = _count(split, "ttl_30m_tokens")
        long_writes = _count(split, "ttl_12h_tokens")
        if short_writes + long_writes != writes:
            raise RuntimeError("Cache-write token counts disagree")
    result = dict(input_tokens=_count(usage, "input_tokens"), cached_tokens=_count(details, "cached_tokens", 0),
                  cache_write_30m_tokens=short_writes, cache_write_12h_tokens=long_writes,
                  output_tokens=_count(usage, "output_tokens"),
                  reasoning_tokens=_count(usage.get("output_tokens_details") or {}, "reasoning_tokens", 0))
    if (result["cached_tokens"] + writes > result["input_tokens"] or
            result["reasoning_tokens"] > result["output_tokens"] or
            usage.get("total_tokens", result["input_tokens"] + result["output_tokens"]) !=
            result["input_tokens"] + result["output_tokens"]):
        raise RuntimeError("Response token breakdown is inconsistent")
    return result


def _result(response, settings):
    if (response.get("object") != "response" or not isinstance(response.get("id"), str)
            or not response["id"].startswith("resp_") or response.get("model") != settings.model
            or response.get("service_tier", "default") != "default"):
        raise RuntimeError("Unexpected provider response identity, model or service tier")
    status = response.get("status")
    if status not in {"completed", "incomplete"}:
        raise RuntimeError(f"Provider returned status {status!r}; inspect the archived response before proceeding")
    if status == "incomplete" and (response.get("incomplete_details") or {}).get("reason") != "max_output_tokens":
        return ""
    parts = []
    for item in response["output"]:
        if item.get("type") == "reasoning":
            continue
        if item.get("type") != "message" or item.get("role") != "assistant":
            raise RuntimeError("Unexpected output item in the tool-free experiment")
        if item.get("phase") == "commentary":
            continue
        if item.get("phase") not in (None, "final_answer"):
            raise RuntimeError("Unknown assistant output phase")
        if item.get("status", "completed") not in {"completed", "incomplete"}:
            raise RuntimeError("Unexpected message status in terminal response")
        for part in item["content"]:
            if part["type"] == "refusal":
                return ""
            if part["type"] != "output_text" or not isinstance(part.get("text"), str):
                raise RuntimeError("Unexpected assistant content in text-only response")
            parts.append(part["text"])
    return "\n".join(parts)


class OpenAICalls:
    def __init__(self, directory, settings, ceiling_usd, *, paid=False, adapter=None, stop_path=None):
        self.root = Path(directory)
        self.settings = settings
        self.ceiling = Decimal(str(ceiling_usd))
        if not self.ceiling.is_finite() or self.ceiling <= 0:
            raise ValueError("Choose a positive finite dollar ceiling")
        if paid and adapter is not None:
            raise ValueError("The paid path uses the OpenAI transport")
        if not paid and getattr(adapter, "offline_only", False) is not True:
            raise ValueError("Offline calls require an explicitly offline adapter")
        self.paid = paid
        self.adapter = OpenAIProvider() if paid else adapter
        self.stop_path = stop_path
        self.input_rate = Decimal(str(settings.input_usd_per_million))
        self.read_rate = Decimal(str(settings.cached_input_usd_per_million))
        self.output_rate = Decimal(str(settings.output_usd_per_million))
        for name in ("requests", "replies", "intents", "incidents"):
            (self.root / name).mkdir(exist_ok=True, parents=True)

    def has_receipt(self, arm, trial):
        return (self.root / "replies" / f"{arm}_{trial:03d}.json").is_file()

    def _ledger(self):
        intents = {p.name for p in (self.root / "intents").glob("*.json")}
        replies = {p.name for p in (self.root / "replies").glob("*.json")}
        if intents != replies:
            raise RuntimeError(f"Unresolved dispatch or unbound receipt: {sorted(intents ^ replies)}. "
                               "Preserve the archive and reconcile with provider evidence before any further call.")
        totals = {}
        ids = set()
        spent = Decimal(0)
        for name in sorted(intents):
            intent = json.loads((self.root / "intents" / name).read_bytes())
            request = (self.root / "requests" / name).read_bytes()
            digest = sha256(_encoded(self.settings.payload(request))).hexdigest()
            record = json.loads((self.root / "replies" / name).read_bytes())
            response = record["response"]
            if (name != f"{intent['arm']}_{intent['trial']:03d}.json" or digest != intent["payload_sha256"]
                    or self.settings.as_dict() != intent["settings"] or intent["paid"] != self.paid
                    or record["dispatch_id"] != intent["dispatch_id"] or record["payload_sha256"] != digest
                    or record["response_sha256"] != sha256(_encoded(response)).hexdigest()
                    or response["id"] in ids):
                raise RuntimeError(f"Inconsistent saved OpenAI receipt for {name}")
            ids.add(response["id"])
            _result(response, self.settings)
            usage = _usage(response)
            uncached = (usage["input_tokens"] - usage["cached_tokens"] - usage["cache_write_30m_tokens"]
                        - usage["cache_write_12h_tokens"])
            cost = (self.input_rate * (uncached + WRITE_30M_MULTIPLIER * usage["cache_write_30m_tokens"]
                                       + WRITE_12H_MULTIPLIER * usage["cache_write_12h_tokens"])
                    + self.read_rate * usage["cached_tokens"] + self.output_rate * usage["output_tokens"]) / MILLION
            arm = totals.setdefault(intent["arm"], {"calls": 0, "usd": Decimal(0), "usage": dict.fromkeys(TOKEN_FIELDS, 0)})
            arm["calls"] += 1
            arm["usd"] += cost
            for key in TOKEN_FIELDS:
                arm["usage"][key] += usage[key]
            spent += cost
        return spent, totals

    def summary(self):
        spent, arms = self._ledger()
        return {"calls": sum(a["calls"] for a in arms.values()), "usd": float(spent),
                "arms": {k: {**v, "usd": float(v["usd"])} for k, v in arms.items()}}

    def call(self, arm, body, trial):
        if arm not in {"scalar", "financial"} or type(trial) is not int or trial < 1 or not isinstance(body, bytes):
            raise ValueError("Expected a scalar or financial trial and UTF-8 request bytes")
        name = f"{arm}_{trial:03d}.json"
        request = self.root / "requests" / name
        receipt = self.root / "replies" / name
        payload = self.settings.payload(body)
        digest = sha256(_encoded(payload)).hexdigest()
        with (self.root / ".openai-calls.lock").open("a+b") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            spent, _ = self._ledger()
            if request.exists() and request.read_bytes() != body:
                raise RuntimeError(f"Changed request bytes for {name}")
            if receipt.exists():
                return _result(json.loads(receipt.read_bytes())["response"], self.settings)
            if self.stop_path is not None and Path(self.stop_path).exists():
                raise SystemExit("Graceful stop requested before new dispatch")
            # BPE tokens cannot exceed UTF-8 bytes for this text-only input; allow provider framing.
            # Reserve the most expensive cache-write rate. Actual billed usage is reconciled below.
            reserve = ((len(body) + FRAMING_ALLOWANCE) * self.input_rate * WRITE_12H_MULTIPLIER
                       + self.settings.max_output_tokens * self.output_rate) / MILLION
            if spent + reserve > self.ceiling:
                raise RuntimeError(f"Spending ceiling before {name}: spent {spent}, reserve {reserve}, cap {self.ceiling}")
            if not request.exists():
                _save_once(request, body)
            dispatch_id = str(uuid4())
            intent = {"arm": arm, "trial": trial, "paid": self.paid, "settings": self.settings.as_dict(),
                      "dispatch_id": dispatch_id, "payload_sha256": digest}
            _save_once(self.root / "intents" / name, _encoded(intent))
            try:
                raw = self.adapter.send(payload, dispatch_id) if self.paid else self.adapter.send(payload)
            except Exception as exc:
                reply = getattr(exc, "response", None)
                incident = {"dispatch_id": dispatch_id, "trial_file": name, "exception_type": type(exc).__name__}
                if reply is not None:
                    incident.update(http_status=reply.status_code, provider_request_id=reply.headers.get("x-request-id"))
                    if self.paid:
                        incident.update(_rejection_evidence(exc, dispatch_id))
                _save_once(self.root / "incidents" / (dispatch_id + ".json"), _encoded(incident))
                raise RuntimeError(f"Unresolved OpenAI dispatch {name} ({dispatch_id}); no automatic retry") from exc
            record = {"dispatch_id": dispatch_id, "payload_sha256": digest,
                      "response_sha256": sha256(_encoded(raw)).hexdigest(), "response": raw}
            _save_once(receipt, _encoded(record))
            text = _result(raw, self.settings)
            _usage(raw)
            return text


def _rejection_evidence(exc, dispatch_id):
    import httpx
    if not isinstance(exc, httpx.HTTPStatusError):
        return {}
    reply = exc.response
    if (reply.status_code not in {401, 429} or str(reply.request.url) != ENDPOINT
            or reply.request.headers.get("x-client-request-id") != dispatch_id
            or not reply.headers.get("x-request-id")):
        return {}
    try:
        error = reply.json()["error"]
        code = error["code"]
    except (ValueError, TypeError, KeyError):
        return {}
    if not isinstance(code, str) or not re.fullmatch(r"[a-z0-9_]{1,80}", code):
        return {}
    approved = (reply.status_code, code) in {(401, "invalid_api_key"), (429, "rate_limit_exceeded")}
    now = time.time()
    delay = reply.headers.get("retry-after")
    # A malformed server delay requires independent review. Never guess an eligible earlier time.
    if delay is None:
        retry_at = now
    elif re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", delay):
        retry_at = now + float(delay)
    else:
        try:
            retry_at = parsedate_to_datetime(delay).timestamp()
        except (ValueError, TypeError, OverflowError):
            return {"provider_error_code": code}
    return {"provider_error_code": code, "confirmed_rejection": approved, "earliest_retry_unix": retry_at}


def prepare_retry(directory, arm, trial, dispatch_id):
    """Archive one confirmed rejection and clear only that active intent. The operator relaunches separately."""
    directory = Path(directory)
    if arm not in {"scalar", "financial"} or type(trial) is not int or trial < 1:
        raise ValueError("Invalid arm or trial")
    name = f"{arm}_{trial:03d}.json"
    intent_file = directory / "intents" / name
    with (directory / ".openai-calls.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        intent = json.loads(intent_file.read_bytes())
        if (intent["dispatch_id"] != dispatch_id or intent["arm"] != arm or intent["trial"] != trial or
                not intent["paid"] or (directory / "replies" / name).exists()):
            raise RuntimeError("No matching unresolved paid attempt")
        incident = json.loads((directory / "incidents" / (dispatch_id + ".json")).read_bytes())
        payload = OpenAISettings(**intent["settings"]).payload((directory / "requests" / name).read_bytes())
        if (intent["payload_sha256"] != sha256(_encoded(payload)).hexdigest() or
                incident["dispatch_id"] != dispatch_id or incident["trial_file"] != name or
                incident.get("confirmed_rejection") is not True or not incident.get("provider_request_id") or
                (incident.get("http_status"), incident.get("provider_error_code")) not in
                {(401, "invalid_api_key"), (429, "rate_limit_exceeded")}):
            raise RuntimeError("This attempt lacks a verified authentication or rate-limit rejection. Do not resend.")
        if time.time() < incident["earliest_retry_unix"]:
            raise RuntimeError("The provider's Retry-After interval has not elapsed")
        previous = directory / "rejected_attempts"
        previous.mkdir(exist_ok=True)
        audit_path = previous / (dispatch_id + ".json")
        data = _encoded({"intent": intent, "incident": incident})
        if not audit_path.exists():
            _save_once(audit_path, data)
        elif audit_path.read_bytes() != data:
            raise RuntimeError("Archived rejection differs")
        intent_file.unlink()
        fd = os.open(intent_file.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def main():
    parser = argparse.ArgumentParser(description="Inspect or clear a recorded OpenAI rejection without API access.")
    parser.add_argument("action", choices=("status", "prepare-retry"))
    parser.add_argument("portfolio_directory", type=Path)
    parser.add_argument("--arm", choices=("scalar", "financial"))
    parser.add_argument("--trial", type=int)
    parser.add_argument("--dispatch-id")
    args = parser.parse_args()
    directory = args.portfolio_directory
    if not (directory / "intents").is_dir():
        parser.error("Choose the portfolio archive containing the intents directory")
    if args.action == "status":
        for path in sorted((directory / "intents").glob("*.json")):
            if not (directory / "replies" / path.name).exists():
                intent = json.loads(path.read_bytes())
                incident = directory / "incidents" / (intent["dispatch_id"] + ".json")
                print(json.dumps({"trial_file": path.name, "dispatch_id": intent["dispatch_id"],
                                  "incident": json.loads(incident.read_bytes()) if incident.exists() else None}))
    else:
        if not (args.arm and args.trial and args.dispatch_id):
            parser.error("Supply --arm, --trial and --dispatch-id from status")
        prepare_retry(directory, args.arm, args.trial, args.dispatch_id)
        print("Rejection archived. Rerun the original command to submit the same trial.")


if __name__ == "__main__":
    main()
