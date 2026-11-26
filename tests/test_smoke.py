"""Self-test: the harness against the bundled mock server (no GPU needed)."""
import os
import sys
import threading
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mock_server import serve  # noqa: E402
from sllmok.cases import ALL_CASES  # noqa: E402
from sllmok.runner import run  # noqa: E402


class SmokeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = serve(0)
        cls.port = cls.srv.server_address[1]
        cls.thread = threading.Thread(target=cls.srv.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()

    def test_all_protocols_all_cases(self):
        report = run("http://127.0.0.1:%d" % self.port, "mock-1",
                     ["chat", "responses", "messages"], ALL_CASES, timeout=10)
        self.assertEqual(report["summary"]["fail"], 0, report["results"])
        self.assertEqual(report["summary"]["error"], 0, report["results"])
        self.assertGreaterEqual(report["summary"]["pass"], 60, report["summary"])
        # the mock has no auth, so bad_api_key is the only legitimate SKIP
        skipped = [r["case"] for r in report["results"] if r["status"] == "SKIP"]
        self.assertEqual(set(skipped) - {"bad_api_key"}, set(), skipped)


if __name__ == "__main__":
    unittest.main()