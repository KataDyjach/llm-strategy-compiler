import json
import unittest
from dataclasses import asdict, replace
from pathlib import Path

from domain import read_proposal
from examples import requests
from fixtures import BLOCK, SEED, config, later, opening, result
from prompt_contract import Observation, build_request, read_reply

STRATEGIES = ("spread", "tangency")


def render(strategy, mode, start, seq=()):
    return build_request(strategy, BLOCK, mode, start, seq, SEED)


class ContractTests(unittest.TestCase):
    def test_single_wording_and_no_tools(self):
        for strategy in STRATEGIES:
            body = json.loads(render(strategy, "opening", []))
            self.assertEqual(body["history"], [])
            self.assertEqual(body["slots_used"], 0)
            self.assertIn("exactly 8", body["request"])
            self.assertIn("each required setting", body["request"])
            self.assertIn("0.00189", body["trading"])
            self.assertIn("re-entries", body["trading"])
            self.assertIn("first book", body["trading"])
            self.assertIn("union", body["trading"])
            self.assertNotIn("tools", body)
            self.assertNotIn(BLOCK, str(body))

    def test_joint_topup_and_charge(self):
        for s in STRATEGIES:
            a = opening(s)
            refill = json.loads(render(s, "opening", a[:8]))
            self.assertEqual(refill["slots_used"], 8)
            self.assertIn("exactly 2", refill["request"])
            self.assertEqual([h["slot"] for h in refill["history"]], [1, 2, 4, 5, 6, 8])
            self.assertEqual([h.get("status", h.get("error")) for h in refill["history"]],
                             ["EVALUATED"] * 6)
            self.assertTrue(all("error" not in h for h in refill["history"]))
            self.assertTrue(all("score" not in h for h in refill["history"]))
            self.assertNotIn("arbitrary unsafe diagnostic", str(refill))
            self.assertIn("before receiving results for this batch", refill["request"])
            self.assertIn("Numerical scores are withheld", refill["request"])
            for m in ("shown", "withheld"):
                msg = json.loads(render(s, m, a))
                self.assertEqual(msg["slots_used"], 10)
                self.assertIn("slot 11", msg["request"])
                self.assertEqual([x["slot"] for x in msg["history"]], list(range(1, 11)))
                self.assertNotIn("arbitrary unsafe diagnostic", str(msg))
                self.assertEqual(msg["history"][2]["error"], "FIT_FAILED")
                self.assertEqual(msg["history"][6],
                                 {"slot": 7, "proposal": {"factors": None}, "error": "INVALID_CONFIGURATION"})
            with self.assertRaises(ValueError):
                render(s, "shown", a[:8])
            with self.assertRaises(ValueError):
                render(s, "opening", a[:9])

    def test_slot_four_fit_failure_becomes_visible_after_slot_nine_replacement(self):
        for strategy in STRATEGIES:
            with self.subTest(strategy=strategy):
                records = [result(strategy, "opening", slot) for slot in range(1, 10)]
                records[3] = replace(records[3], score_millionths=None, error="FIT_FAILED")
                topup = json.loads(render(strategy, "opening", records[:8]))
                self.assertEqual(topup["slots_used"], 8)
                self.assertIn("exactly 1 configuration", topup["request"])
                self.assertEqual([entry["slot"] for entry in topup["history"]], [1, 2, 3, 5, 6, 7, 8])
                for entry in topup["history"]:
                    self.assertEqual(set(entry), {"slot", "proposal", "status"})
                    self.assertEqual(entry["status"], "EVALUATED")

                for mode in ("shown", "withheld"):
                    after = json.loads(render(strategy, mode, records))
                    self.assertEqual(after["slots_used"], 9)
                    self.assertIn("slot 10", after["request"])
                    self.assertEqual([entry["slot"] for entry in after["history"]], list(range(1, 10)))
                    for record, entry in zip(records, after["history"]):
                        proposal, _ = read_proposal(strategy, record.proposal)
                        expected = {"slot": record.slot, "proposal": proposal}
                        if record.slot == 4:
                            expected["error"] = "FIT_FAILED"
                        elif mode == "shown":
                            expected["score"] = f"{record.score_millionths / 1_000_000:.6f}"
                        else:
                            expected["status"] = "EVALUATED"
                        self.assertEqual(entry, expected)

    def test_all_successful_scores_are_masked(self):
        for s in STRATEGIES:
            a = opening(s)
            seq = later(s, "shown", 14)
            a_swap = [replace(x, score_millionths=-10000000 - x.score_millionths) if x.error is None else x for x in a]
            q_swap = [replace(x, score_millionths=-10000000 - x.score_millionths) if x.error is None else x for x in seq]
            for m in ("shown", "withheld"):
                own = lambda seq: [replace(x, owner=m) for x in seq]
                before = render(s, m, a, own(seq))
                after = render(s, m, a_swap, own(q_swap))
                if m == "withheld":
                    self.assertEqual(before, after)
                    for x in json.loads(before)["history"]:
                        self.assertNotIn("score", x)
                        self.assertIn(x.get("status", x.get("error")),
                                      {"EVALUATED", "FIT_FAILED", "INVALID_CONFIGURATION", "PORTFOLIO_FAILED"})
                else:
                    self.assertNotEqual(before, after)
            scored = json.loads(render(s, "shown", a, seq))
            masked = json.loads(render(s, "withheld", a, [replace(x, owner="withheld") for x in seq]))
            for h in scored["history"]:
                if "score" in h:
                    self.assertRegex(h.pop("score"), r"^-?\d+\.\d{6}$")
                    h["status"] = "EVALUATED"
            self.assertEqual(scored, masked)

    def test_retry_resume_at_critical_slots(self):
        for s in STRATEGIES:
            for m in ("shown", "withheld"):
                for total in (10, 11, 63):
                    a, seq = opening(s), later(s, m, total)
                    data = render(s, m, a, seq)
                    unpack = lambda log: [Observation(**row) for row in json.loads(json.dumps([asdict(x) for x in log]))]
                    self.assertEqual(data, render(s, m, a, seq))
                    self.assertEqual(data, render(s, m, unpack(a), unpack(seq)))

    def test_no_colleague_later_or_global_inputs(self):
        for s in STRATEGIES:
            for m in ("shown", "withheld"):
                vault = {"own": (opening(s), later(s, m, 11)), "other_runs": ["unseen"],
                         "winner": "one", "later": 0.791, "unused_scores": [3, 6, 9]}
                def select_own():
                    a, seq = vault["own"]
                    return render(s, m, a, seq)
                before = select_own()
                vault.update(winner="different", later=-8, other_runs=["different"], unused_scores=[10])
                self.assertEqual(before, select_own())
                a, seq = vault["own"]
                for changed in (replace(seq[0], owner="other"), replace(seq[0], strategy="other"), replace(seq[0], block="other"),
                                replace(seq[0], slot=12), replace(seq[0], error="private traceback")):
                    with self.assertRaises(ValueError):
                        render(s, m, a, [changed])
                with self.assertRaises(TypeError):
                    Observation(**{**asdict(seq[0]), "held_out": -2.0})

    def test_item_by_item_and_one_factor(self):
        for s in STRATEGIES:
            good = config(s, 2)
            items = read_reply(s, json.dumps([good, {"factors": 99}, good]), opening_width=4)
            self.assertEqual([e for _, e in items], [None, "INVALID_CONFIGURATION", None, "INVALID_CONFIGURATION"])
            self.assertEqual(len(read_reply(s, json.dumps([good]*9), opening_width=8)), 8)
            self.assertEqual([r[1] for r in read_reply(s, "garbled", opening_width=2)], ["INVALID_CONFIGURATION"]*2)
        q = config("tangency", 1)
        q.pop("covariance_estimator")
        for x in (q, {**q, "covariance_estimator": None}, {**q,"covariance_estimator":"sample"}, {**q, "covariance_estimator":"ledoit_wolf"}):
            self.assertEqual(read_proposal("tangency", x)[0]["covariance_estimator"], "sample")
        for x in ({**q, "factors": 2}, {**q,"covariance_estimator":"unlisted"}, {**q, "factors":True}):
            self.assertEqual(read_proposal("tangency", x)[1], "INVALID_CONFIGURATION")

    def test_duplicate_and_untrusted_content(self):
        for s in STRATEGIES:
            exemplar = result(s, "opening", 1)
            a = [replace(exemplar, slot=i) for i in range(1, 9)]
            self.assertEqual(len(json.loads(render(s, "shown", a))["history"]), 8)
            with self.assertRaises(ValueError):
                render(s, "shown", a[:-1] + [replace(a[-1], score_millionths=123)])
            q = Observation(s, BLOCK, "shown", 9, {"factors": "sensitive", "private": "leak"}, error="INVALID_CONFIGURATION")
            last = json.loads(render(s, "shown", a, [q]))["history"][-1]
            self.assertEqual(last, {"slot": 9, "proposal": {"factors": None}, "error":"INVALID_CONFIGURATION"})

    def test_exhausted_or_capped(self):
        for s in STRATEGIES:
            errors = [Observation(s, BLOCK, "opening", n, {}, error="INVALID_CONFIGURATION") for n in range(1,65)]
            self.assertIn("exactly 8", json.loads(render(s, "opening", errors[:56]))["request"])
            # After 56 failures, five successes in the next batch use all remaining slots.
            errors[56:61] = [result(s, "opening", n) for n in range(57,62)]
            for m in ("opening", "shown", "withheld"):
                with self.assertRaisesRegex(ValueError, "exhausted"):
                    render(s, m, errors)
            a = opening(s)
            with self.assertRaises(ValueError):
                render(s, "shown", a, later(s,"shown",64))


    def test_complete_permutation_across_opening_and_continuation(self):
        for s in STRATEGIES:
            for m in ("shown", "withheld"):
                a, seq = opening(s), later(s, m, 63)
                all_records = a + seq
                scores = [o.score_millionths for o in all_records if o.error is None]
                reverse = iter(reversed(scores))
                permuted = [replace(o, score_millionths=next(reverse)) if o.error is None else o for o in all_records]
                revised = render(s, m, permuted[:len(a)], permuted[len(a):])
                self.assertEqual(revised == render(s, m, a, seq), m == "withheld")
            # A replacement request also has no score-dependent input.
            first = opening(s)[:8]
            revised = [replace(o, score_millionths=345678) if o.error is None else o for o in first]
            self.assertEqual(render(s, "opening", first), render(s, "opening", revised))

    def test_last_topup_is_truncated_to_slots_remaining(self):
        for s in STRATEGIES:
            # Two finite in slots 1-8, then nine complete six-entry top-ups;
            # after 62 slots there are only two positions left for six outstanding finite results.
            a = [Observation(s, BLOCK, "opening", slot, {}, error="INVALID_CONFIGURATION") for slot in range(1,63)]
            a[:2] = [result(s, "opening", slot) for slot in (1,2)]
            msg = json.loads(render(s, "opening", a))
            self.assertEqual(msg["slots_used"], 62)
            self.assertIn("exactly 2", msg["request"])

    def test_checked_in_request_bytes(self):
        for name, body in requests():
            self.assertEqual(Path("examples", name).read_bytes(), body)

if __name__ == "__main__":
    unittest.main()
