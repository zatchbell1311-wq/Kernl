import os
import threading
import unittest
from unittest import mock

from helpers import FakeClient, P, items_json, turn_of
from dspm import (BudgetTooSmallError, DSPMMemory, ExtractionError, FatalBackendError, TAG_LEGEND,
                  TransientBackendError)


def con(payload, **kw):
    return dict({"type": "constraint", "payload": payload}, **kw)


SCRIPT = {
    0: [items_json(con("Refunds must be processed within 14 days.", entity="refund", attribute="window", value="14 days"),
                   con("Never store raw card numbers.", polarity="must_not"),
                   {"type": "slot", "payload": "hotel.area = east"})],
    1: [items_json({"type": "decision", "payload": "Refund window changed to 30 days.", "entity": "refund",
                    "attribute": "window", "value": "30 days", "supersedes": ["p0_0"]},
                   {"type": "slot", "payload": "hotel.area = west"})],
}


class BasicFlowTests(unittest.TestCase):
    def test_add_turns_context_and_stats(self):
        mem = DSPMMemory(budget=200, llm_client=FakeClient(SCRIPT))
        stats0 = mem.stats
        self.assertIsNone(stats0["crr"])
        self.assertFalse(stats0["context_built"])
        mem.add_turn("user", "Refunds within 14 days, never store card numbers, hotel east.")
        stored = mem.add_turn("user", "Make it 30 days, and the hotel in the west.")
        self.assertEqual([p.patch_id for p in stored], ["p1_0", "p1_1"])
        ctx = mem.get_context("refund")
        self.assertIn("30 days", ctx)
        self.assertIn("(was 14 days)", ctx)
        self.assertNotIn("east", ctx.replace("(was east)", ""))   # only as the revision marker
        self.assertIn("(was east)", ctx)
        st = mem.stats
        self.assertEqual(st["turns"], 2)
        self.assertEqual(st["active_patches"], 3)
        self.assertEqual(st["superseded_patches"], 2)
        self.assertEqual(st["crr"], 100.0)
        self.assertEqual(st["revisions"], 2)
        self.assertEqual(st["llm_calls"], 2)
        self.assertLessEqual(st["context_tokens"], 200)
        self.assertEqual(len(mem.patch_history), 2)
        self.assertEqual([e["type"] for e in mem.revision_log], ["superseded", "superseded"])
        self.assertEqual(mem.error_log, [])

    def test_recent_turns_and_memory_reach_the_prompt(self):
        client = FakeClient(SCRIPT)
        mem = DSPMMemory(budget=200, llm_client=client)
        mem.add_turn("user", "Refunds within 14 days.")
        mem.add_turn("assistant", "Noted. Anything else?")
        prompt = client.calls[-1]["messages"][1]["content"]
        self.assertIn("p0_0 | constraint | Refunds must be processed within 14 days.", prompt)
        self.assertIn("[turn 0] user: Refunds within 14 days.", prompt)
        self.assertIn("CURRENT TURN (turn 1, speaker: assistant)", prompt)

    def test_legend_and_empty_turns(self):
        mem = DSPMMemory(budget=200, llm_client=FakeClient(SCRIPT))
        self.assertEqual(mem.add_turn("user", "   "), [])
        self.assertEqual(mem.error_log[-1]["type"], "empty_turn_skipped")
        mem.add_turn("user", "x")
        self.assertTrue(mem.get_context(with_legend=True).startswith(TAG_LEGEND))
        self.assertEqual(mem.get_tag_legend(), TAG_LEGEND)

    def test_add_patches_and_add_turns(self):
        mem = DSPMMemory(budget=200, llm_client=FakeClient())
        mem.add_patches([P("x1", 5, "constraint", "Always answer in English.")])
        self.assertEqual(mem.stats["turns"], 6)
        self.assertEqual(mem.add_turns([("user", "a"), {"role": "assistant", "content": "b"}]), [])
        self.assertEqual(mem.stats["turns"], 8)
        with self.assertRaises(ValueError):
            mem.add_turns(["not a pair"])


class FailureTests(unittest.TestCase):
    def test_failed_turn_recorded_and_retried(self):
        client = FakeClient({0: [FatalBackendError("authentication failed (HTTP 401)", 401)]})
        mem = DSPMMemory(budget=200, llm_client=client)
        with self.assertRaises(FatalBackendError):
            mem.add_turn("user", "Never store raw card numbers.")
        self.assertEqual(mem.stats["failed_turns"], 1)
        self.assertEqual(mem.failed_turns[0]["turn_index"], 0)
        self.assertEqual(mem.error_log[-1]["type"], "turn_failed")
        client.script[0] = [items_json(con("Never store raw card numbers."))]
        mem.add_turn("user", "Next turn")                      # turn 1 still gets index 1
        added = mem.retry_failed_turns()
        self.assertEqual([p.patch_id for p in added], ["p0_0"])
        self.assertEqual(mem.failed_turns, [])

    def test_skip_mode_does_not_raise(self):
        client = FakeClient({0: ["garbage"]})
        mem = DSPMMemory(budget=200, llm_client=client, on_extraction_error="skip", parse_retries=1)
        self.assertEqual(mem.add_turn("user", "hello"), [])
        self.assertEqual(mem.failed_turns[0]["error_type"], "ExtractionError")
        kinds = [e["type"] for e in mem.error_log]
        self.assertIn("parse_failed", kinds)
        self.assertIn("turn_failed", kinds)

    def test_retry_counts_attempts(self):
        client = FakeClient({0: [TransientBackendError("down")]})
        mem = DSPMMemory(budget=200, llm_client=client, on_extraction_error="skip")
        mem.add_turn("user", "x")
        mem.retry_failed_turns()
        self.assertEqual(mem.failed_turns[0]["attempts"], 2)

    def test_lazy_client_without_keys(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            mem = DSPMMemory(budget=200)
            with self.assertRaises(FatalBackendError):
                mem.add_turn("user", "hello")


class BudgetTests(unittest.TestCase):
    def setUp(self):
        many = [con(f"Rule {i}: requests from region {i} must use endpoint number {i} only.") for i in range(12)]
        self.client = FakeClient({0: [items_json(*many)]})

    def test_raise_policy_and_required_budget(self):
        mem = DSPMMemory(budget=20, llm_client=self.client)
        mem.add_turn("user", "many rules")
        with self.assertRaises(BudgetTooSmallError):
            mem.get_context()
        need = mem.required_budget()
        mem.set_budget(need)
        mem.get_context()
        self.assertEqual(mem.stats["crr"], 100.0)

    def test_expand_policy_counts_and_keeps_configured_budget(self):
        mem = DSPMMemory(budget=20, llm_client=self.client, on_budget_too_small="expand")
        mem.add_turn("user", "many rules")
        mem.get_context()
        st = mem.stats
        self.assertEqual(st["budget_expansions"], 1)
        self.assertEqual(st["budget"], 20)
        self.assertGreater(st["effective_budget"], 20)
        self.assertEqual(st["crr"], 100.0)

    def test_prioritize_policy_reports_coverage(self):
        mem = DSPMMemory(budget=60, llm_client=self.client, on_budget_too_small="prioritize")
        mem.add_turn("user", "many rules")
        ctx = mem.get_context("region 3")
        self.assertIn("region 3", ctx)
        self.assertLess(mem.stats["crr"], 100.0)
        self.assertGreater(mem.stats["critical_omitted"], 0)

    def test_auto_budget_fits_criticals(self):
        mem = DSPMMemory(budget="auto", llm_client=self.client)
        mem.add_turn("user", "many rules")
        mem.get_context()
        st = mem.stats
        self.assertGreaterEqual(st["effective_budget"], st["required_budget"])
        self.assertEqual(st["crr"], 100.0)

    def test_budget_validation(self):
        for bad in (0, -1, 2.5, "big", True, None):
            with self.assertRaises(ValueError):
                DSPMMemory(budget=bad)
        mem = DSPMMemory(budget=100)
        with self.assertRaises(ValueError):
            mem.budget = 0
        mem.budget = "auto"
        self.assertEqual(mem.budget, "auto")
        with self.assertRaises(ValueError):
            DSPMMemory(on_budget_too_small="truncate")
        with self.assertRaises(ValueError):
            DSPMMemory(ctx_window=1000, response_reserve=2000)


class ConcurrencyTests(unittest.TestCase):
    def test_threads_share_memory_safely(self):
        def reply(messages, kwargs):
            t = turn_of(messages)
            return items_json({"type": "slot", "payload": f"item{t}.value = {t}"},
                              {"type": "constraint", "payload": f"Rule for turn {t} must hold."})

        client = FakeClient(default=reply, delay=0.002)
        mem = DSPMMemory(budget=5000, llm_client=client)
        errors = []

        def worker(k):
            try:
                for j in range(10):
                    mem.add_turn("user", f"thread {k} message {j}")
                    mem.get_context("rule")
            except Exception as exc:     # pragma: no cover - reported below
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(k,)) for k in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errors, [])
        self.assertEqual(mem.stats["turns"], 80)
        self.assertEqual(sorted(t["turn_index"] for t in mem.turn_history), list(range(80)))
        self.assertEqual(len(mem.all_patches), 160)
        self.assertGreater(client.max_in_flight, 1)      # extraction really ran in parallel


if __name__ == "__main__":
    unittest.main()
