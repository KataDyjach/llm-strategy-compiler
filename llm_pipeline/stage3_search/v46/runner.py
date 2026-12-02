"""Stage 3, protocol 4.6: one search block (common LLM opening, then the scored and the score-withheld continuations to slot 64),
or an opening alone. The model-visible request bytes come only from prompt_contract.build_request; the runner adds the API envelope.

Files of a block, results/stage3/<tag>/<strategy>/<block>/:
  meta.json       strategy, block, order seed, model, API settings, evaluator version, source fingerprints
  events.jsonl    append-only: request (sha256 of the exact bytes), reply (usage, cost), observation, incident
  requests/       the exact bytes of each request, written and flushed BEFORE the request is sent
  replies/        the provider's full reply (including reasoning summaries) for each request
Resumption: the state is rebuilt from events.jsonl; a request written but not answered is rebuilt, checked byte for byte
against the stored file and held for reconciliation if delivery is uncertain; a reply stored but not yet entered is entered without a new call.
Dispatch inside a block: the two continuations alternate slot by slot; which one goes first is fixed by the block's seed."""
import fcntl, hashlib, json, os, random, sys, tempfile, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import prompt_contract as pc                        # noqa: E402
from prompt_contract import Observation, build_request, CAP, START   # noqa: E402
from domain import read_proposal                    # noqa: E402
from receipt import provider_text
from reply_parser import parse_reply                # noqa: E402

MODEL = "claude-sonnet-5-5"
MAX_TOKENS = 16000
THINKING = {"type": "adaptive", "display": "summarized"}     # as stage two (llm_pipeline/stage2_codegen/ab_spec.py THINKING)
PRICES = {"claude-sonnet-5-5": (2.0, 10.0, 2.50, 0.10)}      # USD per million: input, output, cache write, cache read (as stage two)

def src_fingerprints():
    return {f: hashlib.sha256((HERE / f).read_bytes()).hexdigest() for f in ("domain.py", "prompt_contract.py", "reply_parser.py", "runner.py", "evaluator_synthetic.py", "receipt.py")}

def cost(usage):
    pi, po, pw, pr = PRICES[MODEL]
    g = lambda k: (usage.get(k) or 0)
    return (g("input_tokens") * pi + g("output_tokens") * po + g("cache_creation_input_tokens") * pw + g("cache_read_input_tokens") * pr) / 1e6

class Transport(Exception):
    """A delivery failure (connection, timeout, rate limit, server error): the same request is sent again."""

class AnthropicAdapter:
    def __init__(self, client=None):
        import anthropic
        self.anthropic = anthropic
        self.client = client or anthropic.Anthropic(timeout=600.0, max_retries=0)
    def send(self, body: bytes):
        a = self.anthropic
        try:
            r = self.client.messages.create(model=MODEL, max_tokens=MAX_TOKENS, thinking=dict(THINKING),
                                            messages=[{"role": "user", "content": body.decode("utf-8")}])
        except a.APIConnectionError as e:
            raise RuntimeError("Unconfirmed API delivery; reconcile before retry.") from e
        except a.APIStatusError as e:
            if e.status_code not in (429, 529):
                raise
            raise Transport(f"{type(e).__name__}: {e}") from e
        raw = r.model_dump(mode="json")
        text = "".join(b.get("text", "") for b in raw["content"] if b.get("type") == "text")
        return text, raw, raw.get("usage", {})

def durable_json(path, value):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as tmp:
        tmp_path = Path(tmp.name)
        try:
            json.dump(value, tmp, allow_nan=False)
            tmp.flush()
            os.fsync(tmp.fileno())
            os.replace(tmp_path, path)
            directory = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        finally:
            tmp_path.unlink(missing_ok=True)


class Spend:
    def __init__(self, path, ceiling):
        self.path, self.ceiling = Path(path), ceiling
    def total(self):
        return json.loads(self.path.read_text())["usd"] if self.path.exists() else 0.0
    def add(self, usd, receipt_key):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.with_suffix(".lock").open("a+b") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            ledger = json.loads(self.path.read_bytes()) if self.path.exists() else {"usd": 0.0}
            charges = ledger.setdefault("receipts", {})
            if receipt_key in charges:
                if charges[receipt_key] != usd:
                    raise RuntimeError("Saved receipt has inconsistent usage.")
                return
            charges[receipt_key] = usd
            ledger["usd"] = round(ledger["usd"] + usd, 6)
            durable_json(self.path, ledger)
    def check(self):
        if self.total() >= self.ceiling:
            raise SystemExit(f"STOP: spending {self.total():.4f} reached the ceiling {self.ceiling:.2f}")

class Block:
    def __init__(self, root, strategy, block, order_seed, evaluate, adapter, spend, kind="paired", sleep=time.sleep, max_tries=6):
        self.dir = Path(root) / strategy / block
        self.strategy, self.block, self.seed, self.kind = strategy, block, order_seed, kind
        self.evaluate, self.adapter, self.spend, self.sleep, self.max_tries = evaluate, adapter, spend, sleep, max_tries
        (self.dir / "requests").mkdir(parents=True, exist_ok=True); (self.dir / "replies").mkdir(exist_ok=True)
        meta = {"strategy": strategy, "block": block, "order_seed": order_seed, "kind": kind, "model": MODEL, "max_tokens": MAX_TOKENS,
                "thinking": THINKING, "tools": None, "system": None, "evaluator": getattr(evaluate, "version", "unnamed"),
                "sources": src_fingerprints()}
        mp = self.dir / "meta.json"
        if mp.exists():
            old = json.loads(mp.read_text())
            if {k: old.get(k) for k in meta} != meta:
                raise SystemExit(f"STOP: {mp} was written under other settings; a block is resumed only under the same")
        else:
            mp.write_text(json.dumps(meta, indent=1))
        self.cache = {}
        self.events = [json.loads(l) for l in (self.dir / "events.jsonl").read_text().splitlines()] if (self.dir / "events.jsonl").exists() else []

    # ----- search record
    def _log(self, ev):
        with open(self.dir / "events.jsonl", "a") as f:
            f.write(json.dumps(ev, sort_keys=True) + "\n"); f.flush(); os.fsync(f.fileno())
        self.events.append(ev)
    def obs(self, owner):
        return [Observation(self.strategy, self.block, e["owner"], e["slot"], e["proposal"], e.get("score_millionths"), e.get("error"))
                for e in self.events if e["type"] == "observation" and e["owner"] == owner]
    def _outcome(self, config):
        key = json.dumps(sorted(config.items()), default=str)
        if key not in self.cache:
            self.cache[key] = self.evaluate(self.strategy, config)
        return self.cache[key]

    # ----- one model call, with capture, retry and resumption
    def _call(self, arm, body):
        n = sum(1 for e in self.events if e["type"] == "request" and e["arm"] == arm)
        pending = [e for e in self.events if e["type"] == "request" and e["arm"] == arm]
        last = pending[-1] if pending else None
        if last and not any(e["type"] == "reply" and e["request"] == last["file"] for e in self.events):
            stored = (self.dir / last["file"]).read_bytes()          # resumption: an unanswered request
            if stored != body:
                raise SystemExit(f"STOP: the rebuilt request differs from the stored {last['file']}")
            if self._recover_saved_reply(last):
                receipt = self.dir / last["file"].replace("requests/", "replies/")
                return provider_text(json.loads(receipt.read_bytes())), last["file"]
            raise RuntimeError(f"Unconfirmed dispatch {last['file']}; reconcile before retry.")
        else:
            name = f"requests/{arm}_{n + 1:03d}.json"
            p = self.dir / name
            with open(p, "wb") as f:
                f.write(body); f.flush(); os.fsync(f.fileno())
            self._log({"type": "request", "arm": arm, "file": name, "sha256": hashlib.sha256(body).hexdigest(), "bytes": len(body)})
        for attempt in range(1, self.max_tries + 1):
            self.spend.check()
            t0 = time.time()
            try:
                text, raw, usage = self.adapter.send(body)
            except Transport as e:
                self._log({"type": "incident", "what": "transport", "request": name, "attempt": attempt, "error": str(e)[:300]})
                self.sleep(min(60, 2 ** attempt)); continue
            rname = name.replace("requests/", "replies/")
            saved = {**raw, "usage": usage, "_text": text, "_request_sha256": hashlib.sha256(body).hexdigest()}
            durable_json(self.dir / rname, saved)
            self._record_receipt(name, rname, saved, attempt=attempt, seconds=round(time.time() - t0, 2))
            return provider_text(saved), name
        raise SystemExit(f"STOP: {self.max_tries} delivery failures for {name}; resume later")

    def _record_receipt(self, name, rname, receipt, *, attempt=None, seconds=None):
        if receipt.get("_request_sha256") != hashlib.sha256((self.dir / name).read_bytes()).hexdigest():
            raise RuntimeError("Saved receipt is bound to a different request.")
        provider_text(receipt)
        usage = receipt["usage"]
        if any(type(usage.get(k)) is not int or usage[k] < 0 for k in ("input_tokens", "output_tokens")):
            raise RuntimeError("Incomplete usage on saved provider receipt; reconcile before replay.")
        usd = cost(usage)
        self.spend.add(usd, str((self.dir / rname).resolve()))
        self._log({"type": "reply", "request": name, "file": rname, "usage": usage, "usd": round(usd, 6),
                   "seconds": seconds, "attempt": attempt, "stop_reason": receipt.get("stop_reason")})

    def _recover_saved_reply(self, request):
        name = request["file"]
        rname = name.replace("requests/", "replies/")
        path = self.dir / rname
        if not path.exists():
            return False
        self._record_receipt(name, rname, json.loads(path.read_bytes()))
        return True

    def _enter(self, owner, slot, raw_item, request, parsed, invalid_reason=None):
        config, err = (None, "INVALID_CONFIGURATION") if invalid_reason else read_proposal(self.strategy, raw_item)
        if config is not None:
            score, err = self._outcome(config)
        else:
            score = None
            invalid_reason = invalid_reason or "invalid_value"
        self._log({"type": "observation", "owner": owner, "slot": slot, "proposal": raw_item, "score_millionths": score,
                   "error": err, "request": request, "extraction": parsed.extraction, "parse_status": parsed.status,
                   "invalid_reason": invalid_reason if config is None else None})

    def _width(self, req_file):
        """Positions a stored request asked for: N for 'Submit exactly N configurations', else 1."""
        r = json.loads((self.dir / req_file).read_bytes())["request"]
        return int(r.split()[2]) if r.startswith("Submit exactly") else 1

    def _enter_reply(self, arm, req_file, text):
        """Enter the positions of one stored reply that are not yet in the search record (all of them on first use; the rest after a
        restart that stopped part-way through a batch). One parse event per reply; one observation per requested position."""
        width = self._width(req_file)
        done = [e for e in self.events if e["type"] == "observation" and e.get("request") == req_file]
        parsed = parse_reply(text, "array" if arm == "opening" else "object")
        if not any(e["type"] == "parse" and e["request"] == req_file for e in self.events):
            items = parsed.value if (parsed.status == "ok" and isinstance(parsed.value, list)) else None
            self._log({"type": "parse", "request": req_file, "status": parsed.status, "extraction": parsed.extraction,
                       "items": (len(items) if items is not None else (1 if parsed.status == "ok" else 0)),
                       "surplus": max(0, len(items) - width) if items is not None else 0})
        owner = "opening" if arm == "opening" else arm
        first = (min(e["slot"] for e in done) if done else None)
        base = (first - 1) if done else (len(self.obs("opening")) + (len(self.obs(arm)) if arm != "opening" else 0))
        for j in range(len(done), width):
            if parsed.status != "ok":
                self._enter(owner, base + j + 1, None, req_file, parsed, parsed.status)
            elif arm == "opening":
                items = parsed.value
                if j < len(items):
                    self._enter(owner, base + j + 1, items[j], req_file, parsed)
                else:
                    self._enter(owner, base + j + 1, None, req_file, parsed, "missing_position")
            else:
                self._enter(owner, base + j + 1, parsed.value, req_file, parsed)

    def _finish_pending(self, arm):
        """After a restart: a reply that is stored but whose positions are not all entered is entered from the stored text,
        with no new call."""
        reqs = [e for e in self.events if e["type"] == "request" and e["arm"] == arm]
        if not reqs:
            return False
        last = reqs[-1]["file"]
        rep = [e for e in self.events if e["type"] == "reply" and e["request"] == last]
        if not rep:
            if not self._recover_saved_reply(reqs[-1]):
                raise RuntimeError(f"Unconfirmed dispatch {last}; reconcile before retry.")
            rep = [self.events[-1]]
        n = sum(1 for e in self.events if e["type"] == "observation" and e.get("request") == last)
        if n >= self._width(last):
            return False
        self._log({"type": "incident", "what": "batch completed from the stored reply after restart", "request": last, "entered_before": n})
        self._enter_reply(arm, last, provider_text(json.loads((self.dir / rep[-1]["file"]).read_bytes())))
        return True

    # ----- phases
    def opening(self):
        self._finish_pending("opening")
        while True:
            op = self.obs("opening")
            finite = sum(o.score_millionths is not None for o in op)
            if finite >= START or len(op) >= CAP:
                return op
            body = build_request(self.strategy, self.block, "opening", op, [], self.seed)
            text, req = self._call("opening", body)
            self._enter_reply("opening", req, text)

    def continue_arms(self, arms=("shown", "withheld")):
        op = self.opening()
        if sum(o.score_millionths is not None for o in op) < START:
            self._log({"type": "incident", "what": "opening incomplete at slot 64; block stops"}); return
        for a in arms:
            self._finish_pending(a)
        order = list(arms)
        if random.Random(f"{self.block}:dispatch").random() < 0.5:
            order.reverse()
        while True:
            left = [a for a in order if len(op) + len(self.obs(a)) < CAP]
            if not left:
                return
            arm = min(left, key=lambda a: (len(self.obs(a)), order.index(a)))
            body = build_request(self.strategy, self.block, arm, op, self.obs(arm), self.seed)
            text, req = self._call(arm, body)
            self._enter_reply(arm, req, text)

    def summary(self):
        out = {"strategy": self.strategy, "block": self.block}
        for arm in ("opening", "shown", "withheld"):
            o = self.obs(arm)
            out[arm] = {"slots": len(o), "finite": sum(x.score_millionths is not None for x in o),
                        "errors": sum(x.error is not None for x in o)}
        op = self.obs("opening")
        for arm in ("shown", "withheld"):
            allo = op + self.obs(arm)
            fin = [x for x in allo if x.score_millionths is not None]
            best = max(fin, key=lambda x: (x.score_millionths, -x.slot)) if fin else None
            out[arm]["best_by_slot64_millionths"] = best.score_millionths if best else None
            out[arm]["best_slot"] = best.slot if best else None
            for cp in (8, 16, 32, 64):
                f = [x.score_millionths for x in allo if x.slot <= cp and x.score_millionths is not None]
                out[arm][f"incumbent_{cp}"] = max(f) if f else None
        reps = [e for e in self.events if e["type"] == "reply"]
        out["calls"] = len(reps); out["usd"] = round(sum(e["usd"] for e in reps), 6)
        out["input_tokens"] = sum(e["usage"].get("input_tokens", 0) for e in reps)
        out["output_tokens"] = sum(e["usage"].get("output_tokens", 0) for e in reps)
        out["transport_incidents"] = sum(1 for e in self.events if e["type"] == "incident" and e["what"] == "transport")
        out["seconds"] = round(sum(e["seconds"] for e in reps), 1)
        return out
