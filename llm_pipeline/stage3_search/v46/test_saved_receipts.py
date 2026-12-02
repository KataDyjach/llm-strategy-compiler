"""Interrupted writes and alterations must not generate another billable call."""
import json
import tempfile
import unittest

import runner
import test_runner_offline as fixtures
from receipt import provider_text


class ReceiptRecovery(unittest.TestCase):
    def test_only_public_text_blocks_are_joined(self):
        receipt = {"content": [{"type": "thinking", "thinking": "private"},
                               {"type": "text", "text": "o"}, {"type": "text", "text": "k"}]}
        self.assertEqual(provider_text(receipt), "ok")
        with self.assertRaisesRegex(RuntimeError, "differs"):
            provider_text({**receipt, "_text": "edited"})

    def test_persisted_response_before_reply_event_charges_once(self):
        with tempfile.TemporaryDirectory() as directory:
            first = fixtures.Mock("spread")
            block = fixtures.block(directory, "spread", first)
            append = block._log
            def interrupt(event):
                if event["type"] == "reply":
                    raise KeyboardInterrupt()
                append(event)
            block._log = interrupt
            with self.assertRaises(KeyboardInterrupt):
                block.opening()
            self.assertEqual(len(first.bodies), 1)
            original_cost = block.spend.total()
            self.assertGreater(original_cost, 0)
            second = fixtures.Mock("spread")
            resumed = fixtures.block(directory, "spread", second)
            self.assertEqual(len(resumed.opening()), 8)
            self.assertFalse(second.bodies)
            self.assertEqual(resumed.spend.total(), original_cost)
            self.assertEqual(sum(e["type"] == "reply" for e in resumed.events), 1)

    def test_modified_text_in_partial_opening_blocks_restart(self):
        with tempfile.TemporaryDirectory() as directory:
            block = fixtures.block(directory, "spread", fixtures.Mock("spread"))
            def interrupt(*args):
                raise KeyboardInterrupt()
            block._enter_reply = interrupt
            with self.assertRaises(KeyboardInterrupt):
                block.opening()
            path = block.dir / "replies/opening_001.json"
            data = json.loads(path.read_bytes())
            data["_text"] = "[]"
            path.write_text(json.dumps(data))
            new_adapter = fixtures.Mock("spread")
            with self.assertRaisesRegex(RuntimeError, "differs"):
                fixtures.block(directory, "spread", new_adapter).opening()
            self.assertFalse(new_adapter.bodies)
