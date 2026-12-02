"""Offline checks of the reply rule (extract one unambiguous JSON answer) on the parser itself and on
the runner path, for both feedback conditions. No network. Run from this folder: python3 -B -m unittest -v test_reply_parser"""
import json, random, tempfile, unittest
from pathlib import Path
from reply_parser import parse_reply
import test_runner_offline as T

C = {"factors": 3, "return_scaling": "duration_spread", "characteristics": "cross_sectional_rank", "fit_history": "expanding",
     "pricing_alpha": "restricted", "factor_mean": "full", "smoothing": 0.3, "entry_fraction": "one_fifth", "leg_weights": "equal",
     "retention_buffer": 5}

class Parser(unittest.TestCase):
    def test_accepted_forms(self):
        for text, how in [(json.dumps(C), "plain"), ("```json\n" + json.dumps(C) + "\n```", "fence"),
                          ("I keep the scaling and change the factor count.\n" + json.dumps(C), "prose"),
                          ("```\n" + json.dumps(C) + "\n```\nSame answer: " + json.dumps(C), "fence")]:
            p = parse_reply(text, "object"); self.assertEqual((p.status, p.extraction, p.value), ("ok", how, C))
    def test_rejected_forms(self):
        other = dict(C, factors=4)
        cases = [("", "empty"), ("no json here", "no_json"), (json.dumps(C)[:-5], "malformed"),
                 ('{"note": "x", "config": ' + json.dumps(C) + ', "more": ', "malformed"),
                 ("Either " + json.dumps(C) + " or " + json.dumps(other), "competing"),
                 (json.dumps([C]), "wrong_shape"), ("```json\n" + json.dumps([C]) + "\n```", "wrong_shape")]
        for text, status in cases:
            self.assertEqual(parse_reply(text, "object").status, status, text[:60])
        self.assertEqual(parse_reply(json.dumps(C), "array").status, "wrong_shape")
    def test_range_in_prose_is_not_an_answer(self):
        p = parse_reply("Factor counts lie in [1, 8]. " + json.dumps(C), "object"); self.assertEqual(p.status, "ok")
    def test_plain_array_keeps_every_position(self):
        p = parse_reply(json.dumps([C] * 7 + [None]), "array"); self.assertEqual((p.status, len(p.value)), ("ok", 8))
    def test_brackets_inside_strings_do_not_count(self):
        self.assertEqual(parse_reply('```json\n{"a": "x]"}\n```', "object").status, "ok")

    def test_duplicate_keys_are_not_resolved_by_key_order(self):
        duplicate = '{"factors":1,"fac\\u0074ors":3}'
        for text in (duplicate, "Candidate: " + duplicate, "```json\n" + duplicate + "\n```",
                     '{"nested":' + duplicate + '}'):
            with self.subTest(text=text):
                self.assertEqual(parse_reply(text, "object").status, "malformed")

    def test_broken_wrappers_and_stray_closers_are_not_answers(self):
        proposal = json.dumps(C)
        invalid = ('{"wrapper":' + proposal + ',"broken":}',
                   "[" + proposal + ",]", proposal + "}", "]" + proposal,
                   "Candidate: " + proposal + "]", '"wrapper": ' + proposal, '{"key": [}' + proposal,
                   '{"unfinished":"' + proposal)
        for text in invalid:
            with self.subTest(text=text):
                self.assertEqual(parse_reply(text, "object").status, "malformed")

    def test_quoted_literals_are_not_reinterpreted_as_submissions(self):
        prose = '[note] The term "factor" refers to this model. ' + json.dumps(C)
        self.assertEqual(parse_reply(prose, "object").value, C)
        quoted = json.dumps(json.dumps(C))
        self.assertEqual(parse_reply(quoted, "object").status, "wrong_shape")
        self.assertEqual(parse_reply("Example string: " + quoted, "object").status, "no_json")

    def test_invalid_numbers_and_nested_duplicate_keys(self):
        for token in ("NaN", "Infinity", "-Infinity", "1e999"):
            with self.subTest(token=token):
                self.assertEqual(parse_reply('{"factors":' + token + '}', "object").status, "malformed")
        items = [json.dumps(C), '{"factors":1,"factors":2}', '{"smoothing":NaN}', json.dumps(C)]
        for text in ("[" + ",".join(items) + "]", "My proposals: [" + ",".join(items) + "]"):
            parsed = parse_reply(text, "array")
            self.assertEqual((parsed.status, parsed.value), ("ok", [C, None, None, C]))

    def test_excessive_json_nesting_is_a_charged_failure(self):
        text = "[" * 1500 + json.dumps(C) + "]" * 1500
        self.assertEqual(parse_reply(text, "array").status, "malformed")

class RunnerPath(unittest.TestCase):
    def run_opening(self, strategy, first_reply):
        with tempfile.TemporaryDirectory() as t:
            m = T.Mock(strategy, script={("opening", 0): first_reply}); b = T.block(t, strategy, m); b.opening()
            d, evs = T.stored(t, strategy)
            return [e for e in evs if e["type"] == "observation" and e["request"] == "requests/opening_001.json"], \
                   [e for e in evs if e["type"] == "parse"], m
    def legal(self, strategy, k, seed=1):
        rng = random.Random(seed); return [T.rand_config(strategy, rng) for _ in range(k)]
    def test_seven_valid_and_null(self):
        obs, parses, _ = self.run_opening("tangency", json.dumps(self.legal("tangency", 7) + [None]))
        self.assertEqual(len(obs), 8); self.assertEqual([o["error"] is None for o in obs], [True] * 7 + [False])
        self.assertEqual(obs[7]["invalid_reason"], "invalid_value"); self.assertEqual(parses[0]["extraction"], "plain")
    def test_partly_invalid_opening_and_out_of_range(self):
        items = self.legal("spread", 5) + [dict(C, factors=9), dict(C, smoothing=1.5), {"factors": 3}]
        obs, _, m = self.run_opening("spread", "Here are eight.\n```json\n" + json.dumps(items) + "\n```")
        self.assertEqual([o["invalid_reason"] for o in obs], [None] * 5 + ["invalid_value"] * 3)
        self.assertTrue(json.loads(m.bodies[1])["request"].startswith("Submit exactly 3"))
    def test_short_array_and_surplus(self):
        obs, parses, _ = self.run_opening("spread", json.dumps(self.legal("spread", 6)))
        self.assertEqual([o["invalid_reason"] for o in obs][-2:], ["missing_position"] * 2)
        obs, parses, _ = self.run_opening("spread", json.dumps(self.legal("spread", 10)))
        self.assertEqual((len(obs), parses[0]["surplus"]), (8, 2))
    def test_truncated_and_competing_openings_cost_all_positions(self):
        for text, status in [(json.dumps(self.legal("spread", 8))[:-40], "malformed"),
                             (json.dumps(self.legal("spread", 8)) + "\nor\n" + json.dumps(self.legal("spread", 8, seed=2)), "competing")]:
            obs, parses, _ = self.run_opening("spread", text)
            self.assertEqual((len(obs), parses[0]["status"]), (8, status))
            self.assertTrue(all(o["invalid_reason"] == status for o in obs))
    def test_same_rule_in_both_continuations(self):
        """A fenced answer is read the same way in the scored and the score-withheld continuation."""
        for arm_reply in ("fence", "prose"):
            class Wrap(T.Mock):
                def send(self, body):
                    text, raw, u = super().send(body)
                    if not json.loads(body)["request"].startswith("Submit"):
                        text = ("```json\n" + text + "\n```") if arm_reply == "fence" else ("My choice:\n" + text)
                    raw["content"] = [{"type": "text", "text": text}]
                    return text, raw, u
            with tempfile.TemporaryDirectory() as t:
                b = T.block(t, "tangency", Wrap("tangency")); b.continue_arms()
                d, evs = T.stored(t, "tangency")
                for arm in ("shown", "withheld"):
                    ps = [e for e in evs if e["type"] == "parse" and e["request"].startswith(f"requests/{arm}")]
                    self.assertTrue(ps and all(p["status"] == "ok" and p["extraction"] == arm_reply for p in ps))
    def test_parse_failure_evaluator_failure_and_transport_are_distinct(self):
        def ev_fail(s, c):
            return (None, "FIT_FAILED") if c.get("factors") == 2 else T.ES.evaluate(s, c)
        ev_fail.version = "synthetic-with-forced-failures"
        with tempfile.TemporaryDirectory() as t:
            m = T.Mock("spread", script={("next", 20): "not json"}, fail_at={3}); b = T.block(t, "spread", m, evaluate=ev_fail); b.continue_arms()
            d, evs = T.stored(t, "spread")
            kinds = {(e.get("invalid_reason"), e["error"]) for e in evs if e["type"] == "observation" and e["error"]}
            self.assertIn(("no_json", "INVALID_CONFIGURATION"), kinds)
            self.assertIn((None, "FIT_FAILED"), kinds)
            self.assertEqual(sum(e["type"] == "incident" and e["what"] == "transport" for e in evs), 1)

    def test_duplicate_key_invalidates_only_its_opening_trial(self):
        legal = json.dumps(C)
        damaged = legal.replace('"factors": 3', '"factors": 3, "factors": 7')
        text = "```json\n[" + ",".join([legal, damaged] + [legal] * 6) + "]\n```"
        obs, parses, _ = self.run_opening("spread", text)
        self.assertEqual([o["invalid_reason"] for o in obs], [None, "invalid_value"] + [None] * 6)
        self.assertEqual(parses[0]["extraction"], "fence")

if __name__ == "__main__":
    unittest.main()
