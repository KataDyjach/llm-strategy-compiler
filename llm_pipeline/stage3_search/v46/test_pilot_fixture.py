"""Replays the 188 archived experiment replies saved in fixtures_pilot_replies.json (tools/make_pilot_reply_fixture_2026_11_25.py):
the parser must read each one exactly as recorded. Offline. Run from this folder: python3 -B -m unittest test_pilot_fixture"""
import json, unittest
from pathlib import Path
from reply_parser import parse_reply
ROWS = json.loads((Path(__file__).parent / "fixtures_pilot_replies.json").read_text())
class PilotFixture(unittest.TestCase):
    def test_count(self):
        self.assertEqual(len(ROWS), 188)
    def test_every_reply_read_as_recorded(self):
        for r in ROWS:
            p = parse_reply(r["text"], r["shape"])
            self.assertEqual((p.status, p.extraction, p.value), (r["status"], r["extraction"], r["value"]), r["source"])
if __name__ == "__main__":
    unittest.main()
