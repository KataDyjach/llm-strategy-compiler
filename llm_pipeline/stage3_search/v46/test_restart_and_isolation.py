"""Offline checks: a restart in the middle of a stored batch; the outbound requests with
transmission intercepted, after a retry and after a restart; what can and cannot enter a request. No network.
Run from this folder: python3 -B -m unittest -v test_restart_and_isolation"""
import json, random, tempfile, unittest
from pathlib import Path
import runner as R
import test_runner_offline as T

def obs_view(evs):
    return [(e["owner"], e["slot"], json.dumps(e["proposal"], sort_keys=True), e["score_millionths"], e["error"], e["invalid_reason"])
            for e in evs if e["type"] == "observation"]

def crash_after(block, n):
    """Interrupt the run after n further observations have been written."""
    orig, count = block._log, {"n": 0}
    def log(ev):
        orig(ev)
        if ev["type"] == "observation":
            count["n"] += 1
            if count["n"] == n: raise KeyboardInterrupt("interrupted after a persisted observation")
    block._log = log

class Restart(unittest.TestCase):
    def reference(self, strategy, script):
        with tempfile.TemporaryDirectory() as t:
            m = T.Mock(strategy, script=dict(script)); b = T.block(t, strategy, m); b.continue_arms()
            d, evs = T.stored(t, strategy)
            return obs_view(evs), len(m.bodies), json.loads((Path(t) / "spend.json").read_text())["usd"], m.bodies

    def interrupted(self, strategy, script, after):
        with tempfile.TemporaryDirectory() as t:
            m1 = T.Mock(strategy, script=dict(script)); b1 = T.block(t, strategy, m1); crash_after(b1, after)
            with self.assertRaises(KeyboardInterrupt):
                b1.continue_arms()
            m2 = T.Mock(strategy, script=dict(script)); b2 = T.block(t, strategy, m2); b2.continue_arms()
            d, evs = T.stored(t, strategy)
            return (obs_view(evs), len(m1.bodies), len(m2.bodies), json.loads((Path(t) / "spend.json").read_text())["usd"],
                    evs, m1.bodies + m2.bodies)

    def test_opening_of_eight_interrupted_after_three(self):
        ref_obs, ref_calls, ref_usd, ref_bodies = self.reference("spread", {})
        obs, c1, c2, usd, evs, bodies = self.interrupted("spread", {}, after=3)
        self.assertEqual(c1, 1)                                   # only the opening request had been sent
        self.assertEqual(obs, ref_obs)                            # same search record, slots and outcomes
        self.assertEqual(len({(o[0], o[1]) for o in obs}), len(obs))   # one record per position
        self.assertEqual(c1 + c2, ref_calls); self.assertAlmostEqual(usd, ref_usd)   # zero further calls for the stored reply
        self.assertEqual(bodies, ref_bodies)
        inc = [e for e in evs if e["type"] == "incident"]
        self.assertEqual([(e["what"], e.get("entered_before")) for e in inc], [("batch completed from the stored reply after restart", 3)])

    def test_replacement_batch_interrupted(self):
        rng = random.Random(5); items = [T.rand_config("tangency", rng) for _ in range(5)] + [{"factors": 99}] * 3
        script = {("opening", 0): json.dumps(items)}
        ref_obs, ref_calls, ref_usd, ref_bodies = self.reference("tangency", script)
        obs, c1, c2, usd, evs, bodies = self.interrupted("tangency", script, after=9)      # 8 of the first batch + 1 of the replacement
        self.assertEqual(c1, 2); self.assertEqual(obs, ref_obs); self.assertEqual(c1 + c2, ref_calls)
        self.assertAlmostEqual(usd, ref_usd); self.assertEqual(bodies, ref_bodies)

    def test_continuation_reply_interrupted_before_entry(self):
        ref_obs, ref_calls, ref_usd, ref_bodies = self.reference("spread", {})
        obs, c1, c2, usd, evs, bodies = self.interrupted("spread", {}, after=20)
        self.assertEqual(obs, ref_obs); self.assertEqual(c1 + c2, ref_calls); self.assertEqual(bodies, ref_bodies)

class Isolation(unittest.TestCase):
    SENTINEL = 987654321

    def run_pair(self, evaluate):
        with tempfile.TemporaryDirectory() as t:
            m = T.Mock("spread"); T.block(t, "spread", m, evaluate=evaluate).continue_arms()
            d, evs = T.stored(t, "spread")
            reqs = {}
            for e in evs:
                if e["type"] == "request":
                    reqs.setdefault(e["arm"], []).append((d / e["file"]).read_bytes())
            return reqs, evs

    def test_own_scores_change_only_the_scored_requests(self):
        def ev_shift(s, c):
            sc, e = T.ES.evaluate(s, c); return (None if sc is None else sc + 7), e
        ev_shift.version = T.ES.VERSION
        a, ea = self.run_pair(T.ev); b, eb = self.run_pair(ev_shift)
        self.assertEqual(a["opening"], b["opening"]); self.assertEqual(a["withheld"], b["withheld"])     # byte-identical
        self.assertNotEqual(a["shown"], b["shown"])
        shown_scores = {}
        for body in b["shown"]:
            for h in json.loads(body)["history"]:
                if "score" in h: shown_scores[h["slot"]] = h["score"]
        own = {e["slot"]: e["score_millionths"] for e in eb if e["type"] == "observation" and e["owner"] in ("opening", "shown") and e["score_millionths"] is not None}
        for slot, txt in shown_scores.items():
            self.assertEqual(round(float(txt) * 1e6), own[slot])                                          # the changed visible score

    def test_nothing_else_enters_a_request(self):
        """Unrequested scores (a 'catalogue optimum'), held-out returns and the other continuation's history never appear."""
        def ev_extra(s, c):
            return T.ES.evaluate(s, c)
        ev_extra.version = T.ES.VERSION
        ev_extra.catalogue_optimum = self.SENTINEL; ev_extra.later_returns = [self.SENTINEL] * 80
        reqs, evs = self.run_pair(ev_extra)
        for arm, bodies in reqs.items():
            for body in bodies:
                self.assertNotIn(str(self.SENTINEL), body.decode()); self.assertNotIn("later", body.decode().lower())
        own = {arm: {e["slot"] for e in evs if e["type"] == "observation" and e["owner"] in ("opening", arm)} for arm in ("shown", "withheld")}
        for arm in ("shown", "withheld"):
            for body in reqs[arm]:
                self.assertTrue({h["slot"] for h in json.loads(body)["history"]} <= own[arm])

class WireAfterRestart(unittest.TestCase):
    def test_payloads_after_retry_and_restart(self):
        try:
            import anthropic
        except ImportError:
            self.skipTest("anthropic not installed")
        from anthropic._base_client import httpx  # Match the HTTP client type used by this installed SDK.
        seen = []
        def handler(request):
            seen.append(json.loads(request.content))
            if len(seen) == 3:
                return httpx.Response(529, json={"type": "error", "error": {"type": "overloaded_error", "message": "x"}})
            body = seen[-1]["messages"][0]["content"].encode(); text, _, _ = T.Mock("spread").send(body)
            return httpx.Response(200, json={"id": "m", "type": "message", "role": "assistant", "model": R.MODEL,
                "content": [{"type": "text", "text": text}], "stop_reason": "end_turn", "stop_sequence": None,
                "usage": {"input_tokens": 100, "output_tokens": 10}})
        mk = lambda: R.AnthropicAdapter(client=anthropic.Anthropic(api_key="t", max_retries=0, http_client=httpx.Client(transport=httpx.MockTransport(handler))))
        with tempfile.TemporaryDirectory() as t:
            b1 = T.block(t, "spread", mk()); crash_after(b1, 12)
            with self.assertRaises(KeyboardInterrupt):
                b1.continue_arms()
            T.block(t, "spread", mk()).continue_arms()
            d, evs = T.stored(t, "spread")
            files = [e["file"] for e in evs if e["type"] == "request"]
            sent = [p["messages"][0]["content"].encode() for p in seen]
            stored = [(d / f).read_bytes() for f in files]
            self.assertEqual(sent[2], sent[3])                                    # the overloaded request was resent unchanged
            self.assertEqual([x for i, x in enumerate(sent) if i != 2], stored)   # every other payload is exactly a stored request
            for p in seen:
                self.assertEqual(set(p), {"model", "max_tokens", "thinking", "messages"})

if __name__ == "__main__":
    unittest.main()
