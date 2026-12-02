import json
from decimal import Decimal
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from . import calls


class Adapter:
    def __init__(self):
        self.count = 0

    def send(self, body):
        self.count += 1
        usage = dict(input_tokens=123, output_tokens=16, cache_creation_input_tokens=12, cache_read_input_tokens=9)
        return "{}", {"id": "synthetic", "content": [{"type": "text", "text": "{}"}]}, usage


class PilotReceiptTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.adapter = Adapter()

    def test_restart_uses_receipt_and_rejects_different_request(self):
        p = calls.PilotCalls(self.root, self.adapter, 2)
        got = p.call("opening", b"opening body", 1)
        self.assertEqual(got, ("{}", "requests/opening_001.json"))
        self.assertEqual((self.root / got[1]).read_bytes(), b"opening body")
        resumed = calls.PilotCalls(self.root, self.adapter, 2)
        self.assertEqual(resumed.call("opening", b"opening body", 1), got)
        with self.assertRaisesRegex(RuntimeError, "different request bytes"):
            resumed.call("opening", b"new", 1)
        resumed.call("rich", b"another", 9)
        self.assertEqual(self.adapter.count, 2)
        summary = p.summary()
        unit_cost = sum(v * rate for v, rate in zip((123, 16, 12, 9), p.rates)) / Decimal(1_000_000)
        self.assertEqual(Decimal(str(summary["usd"])), 2 * unit_cost)
        self.assertEqual(summary["arms"]["opening"]["calls"], 1)
        self.assertEqual(summary["arms"]["rich"]["usage"]["cache_read_input_tokens"], 9)

    def test_low_budget_creates_no_intent_or_charge(self):
        b = calls.PilotCalls(self.root, self.adapter, 0.01)
        with self.assertRaisesRegex(RuntimeError, "ceiling before dispatch"):
            b.call("rich", b"request", 9)
        self.assertEqual(list((self.root / "intents").iterdir()), [])
        self.assertEqual(b.summary()["calls"], 0)
        self.assertEqual(self.adapter.count, 0)
        with self.assertRaises(ValueError):
            calls.PilotCalls(self.root, self.adapter, float("nan"))

    def test_transport_blocks_resend_and_other_arms(self):
        p = calls.PilotCalls(self.root, self.adapter, 2)
        with patch.object(self.adapter, "send", side_effect=TimeoutError) as send:
            with self.assertRaisesRegex(RuntimeError, "no confirmed receipt"):
                p.call("rich", b"trial", 9)
            for arm in ("rich", "scalar"):
                with self.assertRaisesRegex(RuntimeError, "Unresolved dispatch"):
                    p.call(arm, b"trial", 9)
            self.assertEqual(send.call_count, 1)

    def test_invalid_usage_preserves_receipt_and_prevents_repeat(self):
        p = calls.PilotCalls(self.root, self.adapter, 2)
        with patch.object(self.adapter, "send", return_value=("{}", {"id": "captured", "content": [{"type": "text", "text": "{}"}]}, {})) as send:
            for unused in range(2):
                with self.assertRaisesRegex(RuntimeError, "provider usage"):
                    p.call("rich", b"trial", 9)
            self.assertEqual(send.call_count, 1)
        self.assertEqual(json.loads((self.root / "replies/rich_009.json").read_bytes())["id"], "captured")

    def test_mismatched_saved_answer_stops_even_a_different_dispatch(self):
        p = calls.PilotCalls(self.root, self.adapter, 2)
        p.call("opening", b"data", 1)
        path = self.root / "replies/opening_001.json"
        receipt = json.loads(path.read_bytes())
        receipt["_text"] = "different"
        path.write_text(json.dumps(receipt))
        with self.assertRaisesRegex(RuntimeError, "differs from provider content"):
            p.call("opening", b"data", 1)
        with self.assertRaisesRegex(RuntimeError, "differs from provider content"):
            p.call("scalar", b"another", 9)
        self.assertEqual(self.adapter.count, 1)
