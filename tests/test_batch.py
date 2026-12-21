"""Batched extraction: several turns per LLM call (cost), with per-turn ids, speakers and revisions."""
import asyncio
import json
import unittest

from helpers import FakeClient, P, items_json
from dspm import AsyncDSPMMemory, DSPMMemory, ExtractionError
from dspm.extractor import BATCH_SYSTEM_PROMPT, extract_turns
from dspm.memory import plan_batches

TURNS = [(10, "user", "We deploy on Fly.io. Budget is at most $50 a month."),
         (11, "assistant", "Noted: Fly.io, at most $50 a month."),
         (12, "user", "Actually make the budget $80 a month.")]


def batch_reply(items):
    def reply(messages, kwargs):
        assert messages[0]["content"] == BATCH_SYSTEM_PROMPT
        return items_json(*items)
    return reply


class ExtractTurnsTests(unittest.TestCase):
    def test_items_get_turn_index_and_speaker_of_their_turn(self):
        client = FakeClient(default=batch_reply([
            {"turn": 10, "type": "decision", "payload": "Deploy on Fly.io.", "speaker": "someone else"},
            {"turn": "12", "type": "constraint", "payload": "Budget is at most $80 a month.",
             "entity": "budget", "attribute": "monthly limit", "value": "$80"},
            {"turn": "turn 11", "type": "entity", "payload": "The assistant confirmed Fly.io."}]))
        res = extract_turns(TURNS, client)
        got = [(p.turn_index, p.speaker, p.patch_id) for p in res.patches]
        self.assertEqual(got, [(10, "user", "p10_0"), (11, "assistant", "p11_0"), (12, "user", "p12_0")])
        msg = client.calls[0]["messages"][1]["content"]
        self.assertIn("NEW TURNS (turns 10 to 12; extract from these):", msg)
        self.assertIn("[turn 12] user: Actually make the budget $80 a month.", msg)
        self.assertGreaterEqual(client.calls[0]["max_tokens"], 2500)       # room for several turns

    def test_missing_or_unknown_turn_goes_to_the_last_turn_and_earlier_turns_are_skipped(self):
        log = []
        client = FakeClient(default=batch_reply([
            {"type": "entity", "payload": "Fly.io is the host."},
            {"turn": 99, "type": "entity", "payload": "Budget is tracked monthly."},
            {"turn": 3, "type": "entity", "payload": "Old fact from an earlier turn."}]))
        res = extract_turns(TURNS, client, error_log=log)
        self.assertEqual([p.turn_index for p in res.patches], [12, 12])
        kinds = [e["type"] for e in log]
        self.assertEqual(kinds.count("item_turn_missing"), 2)
        self.assertIn("item_from_earlier_turn_skipped", kinds)

    def test_empty_batch_is_an_error(self):
        with self.assertRaises(ValueError):
            extract_turns([(1, "user", "  ")], FakeClient())


class BatchedMemoryTests(unittest.TestCase):
    def test_one_call_for_several_turns_and_revision_inside_the_batch(self):
        client = FakeClient(default=batch_reply([
            {"turn": 0, "type": "constraint", "payload": "Budget is at most $50 a month.",
             "entity": "budget", "attribute": "monthly limit", "value": "$50"},
            {"turn": 2, "type": "constraint", "payload": "Budget is at most $80 a month.",
             "entity": "budget", "attribute": "monthly limit", "value": "$80"}]))
        mem = DSPMMemory(budget=400, llm_client=client)
        mem.add_turns([(r, t) for _, r, t in TURNS], batch_turns=8)
        self.assertEqual(len(client.calls), 1)
        self.assertEqual(mem.stats["llm_calls"], 1)
        self.assertEqual([t["turn_index"] for t in mem.turn_history], [0, 1, 2])
        ctx = mem.get_context()
        self.assertIn("$80", ctx)
        self.assertIn("(was $50)", ctx)
        self.assertNotIn("at most $50", ctx)

    def test_batches_see_memory_of_earlier_batches(self):
        seen = []

        def reply(messages, kwargs):
            seen.append(messages[1]["content"])
            return items_json({"turn": int(messages[1]["content"].split("NEW TURNS (turns ")[1].split()[0]),
                               "type": "decision", "payload": f"Decision number {len(seen)}."})
        mem = DSPMMemory(budget=400, llm_client=FakeClient(default=reply))
        mem.add_turns([("user", f"turn text {i}") for i in range(5)], batch_turns=2)
        self.assertEqual(len(seen), 3)                       # 2 + 2 + 1
        self.assertIn("(empty)", seen[0])
        self.assertIn("Decision number 1.", seen[1])         # the 2nd batch sees the 1st batch's item
        self.assertIn("EARLIER TURNS", seen[1])

    def test_failed_batch_marks_its_turns_failed_and_counts_one_call(self):
        client = FakeClient(default="not json at all")
        mem = DSPMMemory(budget=400, llm_client=client, on_extraction_error="skip", parse_retries=0)
        mem.add_turns([("user", "a fact"), ("assistant", "another fact")], batch_turns=4)
        self.assertEqual([f["turn_index"] for f in mem.failed_turns], [0, 1])
        self.assertEqual(mem.stats["llm_errors"], 1)
        with self.assertRaises(ExtractionError):
            DSPMMemory(budget=400, llm_client=FakeClient(default="nope"), parse_retries=0).add_turns(
                [("user", "x"), ("user", "y")], batch_turns=2)
        # the per-turn retry path still works for those turns
        mem.set_llm_client(FakeClient(default=items_json({"type": "entity", "payload": "Recovered fact."})))
        mem.retry_failed_turns()
        self.assertEqual(mem.failed_turns, [])

    def test_plan_batches_limits_turns_and_characters(self):
        turns = [("user", "x" * 1000)] * 5
        self.assertEqual([len(b) for b in plan_batches(turns, batch_turns=3, batch_chars=10_000)], [3, 2])
        self.assertEqual([len(b) for b in plan_batches(turns, batch_turns=8, batch_chars=2500)], [2, 2, 1])
        self.assertEqual([len(b) for b in plan_batches([("user", "y" * 9000)], 8, 2500)], [1])

    def test_async_batched(self):
        client = FakeClient(default=batch_reply([{"turn": 1, "type": "entity", "payload": "Kuba is the physio."}]))
        mem = AsyncDSPMMemory(budget=400, llm_client=client)
        asyncio.run(mem.add_turns_async([("user", "hi"), ("user", "Kuba is the physio.")], batch_turns=8))
        self.assertEqual(len(client.calls), 1)
        self.assertIn("Kuba", mem.get_context())

    def test_restating_the_same_value_is_not_shown_as_a_change(self):
        mem = DSPMMemory(budget=400, llm_client=FakeClient())
        mem.add_patches([P("a", 1, "slot", "hotel.area = east"), P("b", 5, "slot", "hotel.area = east")])
        mem.add_patches([P("c", 7, "slot", "hotel.area = west")])
        self.assertEqual(mem.get_context(), "[SLOT] hotel.area = west (was east)")


if __name__ == "__main__":
    unittest.main()
