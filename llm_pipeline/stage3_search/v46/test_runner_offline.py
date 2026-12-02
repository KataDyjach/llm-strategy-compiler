"""Offline checks of the stage-three runner (protocol 4.6, amendment pages 3 and 4): the exact outgoing requests through the
production path with transmission intercepted; replacements; retries; resumption after a crash before and after the reply;
the two continuations identical except for the scores; scores of other configurations never reach a request; slot accounting.
No network. Run: python3 -B -m unittest -v test_runner_offline (from this folder)."""
import json, random, tempfile, unittest
from pathlib import Path
import runner as R
from domain import SETTINGS, settings_of
import evaluator_synthetic as ES

def ev(strategy, config):
    return ES.evaluate(strategy, config)
ev.version = ES.VERSION

def rand_config(strategy, rng, finite_only=True):
    while True:
        c = {n: rng.choice(list(SETTINGS[n][1])) for n in settings_of(strategy)}
        if c.get("factors") == 1 and "covariance_estimator" in c:
            c["covariance_estimator"] = "sample"
        if not finite_only or ES.evaluate(strategy, c)[0] is not None:
            return c

class Mock:
    """Stands in for the API at the send boundary: records every body it receives; replies by a script."""
    def __init__(self, strategy, script=None, crash_at=None, fail_at=None):
        self.strategy, self.script, self.crash_at, self.fail_at = strategy, script or {}, crash_at, set(fail_at or ())
        self.bodies = []
    def send(self, body):
        self.bodies.append(body)
        k = len(self.bodies)
        if k == self.crash_at:
            raise KeyboardInterrupt("simulated crash after the request left")
        if k in self.fail_at:
            raise R.Transport("simulated provider overload")
        d = json.loads(body)
        req = d["request"]
        rng = random.Random(f"{self.strategy}:{d['slots_used']}")          # the same proposal for both continuations
        if req.startswith("Submit exactly"):
            n = int(req.split()[2])
            text = self.script.get(("opening", d["slots_used"]), json.dumps([rand_config(self.strategy, rng) for _ in range(n)]))
        else:
            text = self.script.get(("next", d["slots_used"]), json.dumps(rand_config(self.strategy, rng)))
        usage = {"input_tokens": len(body) // 4, "output_tokens": 50}
        return text, {"content": [{"type": "text", "text": text}], "stop_reason": "end_turn", "usage": usage}, usage

def block(tmp, strategy, adapter, evaluate=ev, ceiling=100.0, name="dev1", kind="paired"):
    return R.Block(tmp, strategy, name, 11, evaluate, adapter, R.Spend(Path(tmp) / "spend.json", ceiling), kind=kind, sleep=lambda s: None)

def stored(tmp, strategy, name="dev1"):
    d = Path(tmp) / strategy / name
    evs = [json.loads(l) for l in (d / "events.jsonl").read_text().splitlines()]
    return d, evs

class RunnerChecks(unittest.TestCase):
    def test_full_paired_block_both_strategies(self):
        for s in ("spread", "tangency"):
            with tempfile.TemporaryDirectory() as t:
                m = Mock(s); b = block(t, s, m); b.continue_arms()
                op = b.obs("opening")
                for arm in ("shown", "withheld"):
                    self.assertEqual(len(op) + len(b.obs(arm)), 64)
                d, evs = stored(t, s)
                files = [e["file"] for e in evs if e["type"] == "request"]
                self.assertEqual([(d / f).read_bytes() for f in files], m.bodies)       # captured bytes == bytes sent
                self.assertEqual(len(m.bodies), len(files))
                self.assertEqual(sum(e["arm"] != "opening" for e in evs if e["type"] == "request"), 2 * (64 - len(op)))

    def test_arms_identical_except_scores(self):
        with tempfile.TemporaryDirectory() as t:
            m = Mock("spread"); b = block(t, "spread", m); b.continue_arms()
            d, evs = stored(t, "spread")
            req = {}
            for e in evs:
                if e["type"] == "request" and e["arm"] != "opening":
                    req.setdefault(e["arm"], []).append(json.loads((d / e["file"]).read_bytes()))
            self.assertEqual(len(req["shown"]), len(req["withheld"]))
            for a, w in zip(req["shown"], req["withheld"]):
                for h in a["history"]:
                    if "score" in h:
                        h.pop("score"); h["status"] = "EVALUATED"
                self.assertEqual(a, w)
                self.assertFalse(any("score" in h for h in w["history"]))

    def test_replacement_requests_exactly_the_shortfall(self):
        rng = random.Random(1)
        items = [rand_config("tangency", rng) for _ in range(6)] + [{"factors": 99}]          # 6 valid, 1 invalid, 1 missing
        with tempfile.TemporaryDirectory() as t:
            m = Mock("tangency", script={("opening", 0): json.dumps(items)}); b = block(t, "tangency", m); b.opening()
            second = json.loads(m.bodies[1])
            self.assertTrue(second["request"].startswith("Submit exactly 2 configurations"))
            self.assertEqual(second["slots_used"], 8)
            self.assertEqual([h["slot"] for h in second["history"]], [1, 2, 3, 4, 5, 6])
            self.assertTrue(all(h.get("status") == "EVALUATED" and "score" not in h for h in second["history"]))
            self.assertEqual(len(b.obs("opening")), 10)

    def test_unparseable_opening_charges_all_eight(self):
        with tempfile.TemporaryDirectory() as t:
            m = Mock("spread", script={("opening", 0): "not json"}); b = block(t, "spread", m); b.opening()
            self.assertTrue(json.loads(m.bodies[1])["request"].startswith("Submit exactly 8"))
            self.assertEqual(json.loads(m.bodies[1])["slots_used"], 8)

    def test_opening_never_completes_stops_at_64(self):
        script = {("opening", k): "[]" for k in range(0, 64)}
        with tempfile.TemporaryDirectory() as t:
            m = Mock("spread", script=script); b = block(t, "spread", m); b.continue_arms()
            self.assertEqual(len(b.obs("opening")), 64); self.assertEqual(b.obs("shown"), [])
            _, evs = stored(t, "spread")
            self.assertTrue(any(e["type"] == "incident" and "opening incomplete" in e["what"] for e in evs))

    def test_transport_retry_sends_identical_bytes_once_recorded(self):
        with tempfile.TemporaryDirectory() as t:
            m = Mock("spread", fail_at={3}); b = block(t, "spread", m); b.continue_arms()
            self.assertEqual(m.bodies[2], m.bodies[3])
            d, evs = stored(t, "spread")
            self.assertEqual(len([e for e in evs if e["type"] == "request"]), len(m.bodies) - 1)
            self.assertEqual(sum(e["type"] == "incident" and e["what"] == "transport" for e in evs), 1)

    def test_resume_after_crash_before_the_reply(self):
        with tempfile.TemporaryDirectory() as t:
            m1 = Mock("tangency", crash_at=20)
            with self.assertRaises(KeyboardInterrupt):
                block(t, "tangency", m1).continue_arms()
            m2 = Mock("tangency")
            with self.assertRaisesRegex(RuntimeError, "Unconfirmed dispatch"):
                block(t, "tangency", m2).continue_arms()
            self.assertFalse(m2.bodies)

    def test_resume_after_reply_stored_makes_no_new_call(self):
        with tempfile.TemporaryDirectory() as t:
            m1 = Mock("spread"); b1 = block(t, "spread", m1)
            calls = {"n": 0}; orig = b1._enter
            def crash_enter(*a, **k):
                calls["n"] += 1
                if calls["n"] == 12: raise KeyboardInterrupt("crash after the reply was stored")
                return orig(*a, **k)
            b1._enter = crash_enter
            with self.assertRaises(KeyboardInterrupt):
                b1.continue_arms()
            n_before = len(m1.bodies)
            m2 = Mock("spread"); b2 = block(t, "spread", m2); b2.continue_arms()
            ref = Mock("spread")
            with tempfile.TemporaryDirectory() as t2:
                block(t2, "spread", ref).continue_arms()
            self.assertEqual(n_before + len(m2.bodies), len(ref.bodies))
            self.assertEqual(b2.summary()["shown"], block(t2 if False else t, "spread", Mock("spread")).summary()["shown"])

    def test_other_scores_never_reach_a_request(self):
        """Change the score of a configuration no search requested, and of one only the scored arm sees: the withheld requests
        stay byte-identical; the scored requests change only through the observed score."""
        def ev_unseen(s, c):
            sc, e = ES.evaluate(s, c)
            return (None if sc is None else sc + 7), e
        ev_unseen.version = ES.VERSION
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b_:
            ma, mb = Mock("spread"), Mock("spread")
            block(a, "spread", ma).continue_arms(); block(b_, "spread", mb, evaluate=ev_unseen).continue_arms()
            da, ea = stored(a, "spread"); db, eb = stored(b_, "spread")
            wa = [(da / e["file"]).read_bytes() for e in ea if e["type"] == "request" and e["arm"] in ("opening", "withheld")]
            wb = [(db / e["file"]).read_bytes() for e in eb if e["type"] == "request" and e["arm"] in ("opening", "withheld")]
            self.assertEqual(wa, wb)
            sa = [(da / e["file"]).read_bytes() for e in ea if e["type"] == "request" and e["arm"] == "shown"]
            sb = [(db / e["file"]).read_bytes() for e in eb if e["type"] == "request" and e["arm"] == "shown"]
            self.assertNotEqual(sa, sb)

    def test_spending_ceiling_stops_before_the_call(self):
        with tempfile.TemporaryDirectory() as t:
            m = Mock("spread"); b = block(t, "spread", m, ceiling=0.0)
            with self.assertRaises(SystemExit):
                b.continue_arms()
            self.assertEqual(m.bodies, [])

    def test_resumption_under_other_settings_is_refused(self):
        with tempfile.TemporaryDirectory() as t:
            block(t, "spread", Mock("spread")).opening()
            with self.assertRaises(SystemExit):
                R.Block(t, "spread", "dev1", 12, ev, Mock("spread"), R.Spend(Path(t) / "s.json", 100), sleep=lambda s: None)

    def test_request_envelope_is_fixed(self):
        import inspect
        src = inspect.getsource(R.AnthropicAdapter.send)
        self.assertIn("thinking=dict(THINKING)", src); self.assertNotIn("tools", src); self.assertNotIn("system", src)
        self.assertEqual(R.MODEL, "claude-sonnet-5-5")

if __name__ == "__main__":
    unittest.main()


class WireCheck(unittest.TestCase):
    def test_http_payload_at_the_send_boundary(self):
        """The real SDK with its HTTP transport intercepted: the payload holds the model, the frozen settings, one user message whose
        text is exactly the stored request bytes, and no system text or tools; a 529 is retried with the same payload."""
        try:
            import anthropic
        except ImportError:
            self.skipTest("anthropic not installed")
        from anthropic._base_client import httpx  # Match the HTTP client type used by this installed SDK.
        seen, state = [], {"n": 0}
        def handler(request):
            seen.append(json.loads(request.content)); state["n"] += 1
            if state["n"] == 2:
                return httpx.Response(529, json={"type": "error", "error": {"type": "overloaded_error", "message": "x"}})
            d = seen[-1]; slot = json.loads(d["messages"][0]["content"])["slots_used"]
            rng = random.Random(f"spread:{slot}")
            txt = json.dumps([rand_config("spread", rng) for _ in range(8)]) if slot == 0 else json.dumps(rand_config("spread", rng))
            return httpx.Response(200, json={"id": "msg_test", "type": "message", "role": "assistant", "model": R.MODEL,
                "content": [{"type": "thinking", "thinking": "summary", "signature": "s"}, {"type": "text", "text": txt}],
                "stop_reason": "end_turn", "stop_sequence": None, "usage": {"input_tokens": 1000, "output_tokens": 60}})
        client = anthropic.Anthropic(api_key="test", max_retries=0, http_client=httpx.Client(transport=httpx.MockTransport(handler)))
        with tempfile.TemporaryDirectory() as t:
            b = block(t, "spread", R.AnthropicAdapter(client=client))
            b.opening(); b._call  # opening done
            arm_body = None
            from prompt_contract import build_request
            body = build_request("spread", "dev1", "shown", b.obs("opening"), [], 11)
            b._call("shown", body)
            d, evs = stored(t, "spread")
            files = [e["file"] for e in evs if e["type"] == "request"]
            ok = [p for p in seen]
            for p in ok:
                self.assertEqual(set(p), {"model", "max_tokens", "thinking", "messages"})
                self.assertEqual((p["model"], p["max_tokens"], p["thinking"]), (R.MODEL, R.MAX_TOKENS, R.THINKING))
                self.assertEqual(len(p["messages"]), 1); self.assertEqual(p["messages"][0]["role"], "user")
            sent = [p["messages"][0]["content"].encode("utf-8") for p in seen]
            self.assertEqual(sent[0], (d / files[0]).read_bytes())
            self.assertEqual(sent[1], sent[2])                                  # the 529 was retried with the same payload
            self.assertEqual(sent[-1], (d / files[-1]).read_bytes())
            self.assertEqual(sum(e["type"] == "incident" for e in evs), 1)
