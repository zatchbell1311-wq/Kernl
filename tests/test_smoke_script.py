"""Runs scripts/live_smoke_test.py end to end against a local fake provider (no network, no credits).

The fake provider answers like a well-behaved extraction model, so this checks the
script's wiring (HTTP client, extraction, gold checks, budgets, save/load) rather
than any real model's quality.
"""
import contextlib
import importlib.util
import io
import json
import os
import re
import sys
import unittest
from unittest import mock

from helpers import MockServer, chat_body

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(ROOT, "scripts", "live_smoke_test.py")


def I(type_, payload, entity="", attribute="", value="", polarity="", supersedes=None):
    item = {"type": type_, "payload": payload, "entity": entity, "attribute": attribute, "value": value}
    if polarity:
        item["polarity"] = polarity
    if supersedes:
        item["supersedes"] = supersedes
    return item


# turn text fragment -> what a good extraction model would return
EXTRACTIONS = [
    ("Hard rules: never store raw card numbers", [
        I("constraint", "Never store raw card numbers.", "card numbers", "storage", "raw", "must_not"),
        I("constraint", "All amounts are in EUR.", "amounts", "currency", "EUR"),
        I("constraint", "API rate limit is 100 requests per minute per user.", "API", "rate limit",
          "100 requests per minute per user"),
        I("constraint", "Refunds must be processed within 14 days.", "refund", "processing window", "14 days"),
    ]),
    ("Which database should we use", []),
    ("Use PostgreSQL 16", [
        I("decision", "Use PostgreSQL 16 as the main database.", "main database", "engine", "PostgreSQL 16"),
        I("decision", "Deploy everything in the eu-west-1 region.", "deployment", "region", "eu-west-1"),
    ]),
    ("raise the rate limit to 250", [
        I("decision", "API rate limit raised to 250 requests per minute per user.", "API", "rate limit",
          "250 requests per minute per user", supersedes=["p0_2"]),
    ]),
    ("Do not use MongoDB", [
        I("constraint", "Do not use MongoDB anywhere in this project.", "MongoDB", "usage", "", "must_not"),
    ]),
    ("card processing fee is capped", [
        I("constraint", "Card processing fee is capped at 0.5% per transaction.", "card processing fee", "cap",
          "0.5% per transaction"),
        I("constraint", "Webhook timeouts are 30 seconds.", "webhook", "timeout", "30 seconds"),
    ]),
    ("I suggest Redis", [
        I("entity", "Assistant proposed Redis for caching session data with a 15-minute session TTL.",
          "session cache", "proposal", "Redis, TTL 15 minutes"),
    ]),
    ("Yes, use Redis", [
        I("decision", "Use Redis for session caching with a session TTL of 30 minutes.", "session cache",
          "TTL", "30 minutes", supersedes=["p6_0"]),
    ]),
    ("Cancel the eu-west-1 deployment plan", [
        I("decision", "eu-west-1 deployment plan cancelled; region to be decided later.", "deployment",
          "region", "", "cancel", supersedes=["p2_1"]),
    ]),
    ("refunds now have to be completed within 30 days", [
        I("decision", "Refunds must now be completed within 30 days.", "refund", "processing window",
          "30 days", supersedes=["p0_3"]),
    ]),
    ("audit logs must be retained", [
        I("constraint", "All audit logs must be retained for 7 years.", "audit logs", "retention", "7 years"),
    ]),
    ("launch deadline is March 3", [
        I("decision", "Launch deadline is March 3, 2027.", "launch", "deadline", "March 3, 2027"),
    ]),
    ("deadline has moved to April 14", [
        I("decision", "Launch deadline moved to April 14, 2027.", "launch", "deadline", "April 14, 2027"),
    ]),
]

QA_ANSWER = ("The API rate limit is 250 requests per minute per user, refunds must be completed within "
             "30 days, and the session TTL is 30 minutes.")
MODELS = {"object": "list", "data": [{"id": "whisper-large-v3"}, {"id": "llama-3.3-70b-versatile"}]}


def fake_provider(req):
    if req["path"].endswith("/models"):
        return 200, {}, MODELS
    if not req["path"].endswith("/chat/completions"):
        return 404, {}, {"error": {"message": "not found"}}
    messages = req["json"]["messages"]
    if messages[0]["content"].startswith("Answer only from this memory"):
        return 200, {}, chat_body(QA_ANSWER, model="llama-3.3-70b-versatile")
    current = messages[-1]["content"].split("CURRENT TURN", 1)[-1]
    for fragment, items in EXTRACTIONS:
        if fragment.lower() in current.lower():
            return 200, {}, chat_body(json.dumps({"items": items}), model="llama-3.3-70b-versatile",
                                      usage={"prompt_tokens": 900, "completion_tokens": 120,
                                             "total_tokens": 1020})
    return 200, {}, chat_body('{"items": []}')


def load_script():
    spec = importlib.util.spec_from_file_location("dspm_live_smoke_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class SmokeScriptTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = load_script()

    def setUp(self):
        self.server = MockServer()
        self.server.default = fake_provider
        env = {k: v for k, v in os.environ.items()
               if not re.match(r"(GROQ|OPENROUTER|OPENAI|DSPM)_", k)}
        env.update(GROQ_API_KEY="gsk_local_dummy_value", GROQ_BASE_URL=self.server.base_url)
        self.patches = [mock.patch.dict(os.environ, env, clear=True),
                        mock.patch("urllib.request.getproxies", return_value={}),
                        mock.patch("logging.basicConfig")]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in reversed(self.patches):
            p.stop()
        self.server.close()

    def run_script(self, *args):
        out = io.StringIO()
        with mock.patch.object(sys, "argv", ["live_smoke_test.py", *args]), contextlib.redirect_stdout(out):
            code = self.module.main()
        return code, out.getvalue()

    def assert_clean_run(self, code, out, expect_calls):
        self.assertEqual(code, 0, out)
        self.assertIn("17/17 gold checks passed", out)
        self.assertIn("deterministic checks: PASS", out)
        self.assertNotIn("[FAIL]", out)
        self.assertNotIn("gsk_local_dummy_value", out)
        chat_calls = [r for r in self.server.requests if r["path"].endswith("/chat/completions")]
        self.assertEqual(len(chat_calls), expect_calls)
        for r in self.server.requests:
            self.assertEqual(r["headers"].get("authorization"), "Bearer gsk_local_dummy_value")

    def test_sync_run_with_qa(self):
        code, out = self.run_script("--provider", "groq", "--qa")
        self.assert_clean_run(code, out, expect_calls=14)
        self.assertIn("model: llama-3.3-70b-versatile", out)
        self.assertIn("superseded", out)
        self.assertIn("cancelled", out)

    def test_async_batch_run(self):
        code, out = self.run_script("--provider", "groq", "--async", "--concurrency", "4",
                                    "--model", "llama-3.3-70b-versatile")
        self.assert_clean_run(code, out, expect_calls=13)
        self.assertFalse(any(r["path"].endswith("/models") for r in self.server.requests))

    def test_missing_key_is_a_setup_error(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("GROQ_API_KEY")
            code, out = self.run_script("--provider", "groq")
        self.assertEqual(code, 2)
        self.assertIn("GROQ_API_KEY: NOT SET", out)

    def test_invalid_key_is_a_setup_error(self):
        self.server.default = (401, {}, {"error": {"message": "Invalid API Key", "code": "invalid_api_key"}})
        code, out = self.run_script("--provider", "groq")
        self.assertEqual(code, 2)
        self.assertIn("Invalid API Key", out)

    def test_bad_extraction_fails_gold_checks(self):
        def forgetful(req):
            status, headers, body = fake_provider(req)
            if req["path"].endswith("/chat/completions") and "rate limit to 250" in json.dumps(req["json"]):
                return 200, {}, chat_body('{"items": []}')
            return status, headers, body

        self.server.default = forgetful
        code, out = self.run_script("--provider", "groq", "--model", "llama-3.3-70b-versatile")
        self.assertEqual(code, 1)
        self.assertIn("[FAIL] rate limit revised to 250", out)
        self.assertIn("[FAIL] stale rate limit 100 not shown as current", out)


if __name__ == "__main__":
    unittest.main()
