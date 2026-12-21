import asyncio
import unittest
from types import SimpleNamespace

from helpers import FakeClient, items_json, turn_of
from dspm import AsyncDSPMMemory, BatchExtractionError, DSPMMemory, FatalBackendError, TransientBackendError

TURNS = [
    ("user", "The API rate limit is 100 requests per minute."),
    ("assistant", "Understood, 100 requests per minute."),
    ("user", "Never expose internal error messages to clients."),
    ("user", "Change the rate limit to 250 requests per minute."),
    ("user", "Book the hotel in the east."),
]


def scripted_reply(messages, kwargs):
    t = turn_of(messages)
    table = {
        0: [{"type": "constraint", "payload": "API rate limit is 100 requests per minute.",
             "entity": "API rate limit", "attribute": "requests per minute", "value": "100"}],
        1: [],
        2: [{"type": "constraint", "payload": "Never expose internal error messages to clients.",
             "polarity": "must_not"}],
        3: [{"type": "decision", "payload": "API rate limit changed to 250 requests per minute.",
             "entity": "API rate limit", "attribute": "requests per minute", "value": "250"}],
        4: [{"type": "slot", "payload": "hotel.area = east"}],
    }
    return items_json(*table.get(t, []))


def active(mem):
    return sorted(p.payload for p in mem.all_patches)


class ParityTests(unittest.TestCase):
    def test_sync_and_async_paths_agree(self):
        sync = DSPMMemory(budget=300, llm_client=FakeClient(default=scripted_reply))
        sync.add_turns(TURNS)
        for conc in (1, 4):
            amem = AsyncDSPMMemory(budget=300, llm_client=FakeClient(default=scripted_reply), max_concurrency=conc)
            asyncio.run(amem.async_add_turns_batch(TURNS))
            self.assertEqual(active(amem), active(sync), conc)
            self.assertEqual(amem.get_context("rate limit"), sync.get_context("rate limit"))
            self.assertIn("250", amem.get_context())
            self.assertNotIn("100 requests", amem.get_context())

    def test_add_turn_async(self):
        amem = AsyncDSPMMemory(budget=300, llm_client=FakeClient(default=scripted_reply))

        async def run():
            for role, text in TURNS:
                await amem.add_turn_async(role, text)

        asyncio.run(run())
        self.assertEqual(amem.stats["turns"], 5)
        self.assertEqual(amem.stats["superseded_patches"], 1)


class IndexingTests(unittest.TestCase):
    def test_turn_indices_continue_across_batches(self):
        client = FakeClient(default=scripted_reply)
        amem = AsyncDSPMMemory(budget=300, llm_client=client, max_concurrency=3)
        asyncio.run(amem.async_add_turns_batch(TURNS[:3]))
        asyncio.run(amem.async_add_turns_batch(TURNS[3:]))
        self.assertEqual(sorted(c["turn"] for c in client.calls), [0, 1, 2, 3, 4])
        self.assertEqual([t["turn_index"] for t in amem.turn_history], [0, 1, 2, 3, 4])
        ids = sorted(p.patch_id for p in amem.patches(include_history=True))
        self.assertEqual(ids, ["p0_0", "p2_0", "p3_0", "p4_0"])

    def test_batch_turn_sees_previous_turn_text(self):
        client = FakeClient(default=scripted_reply)
        amem = AsyncDSPMMemory(budget=300, llm_client=client, max_concurrency=5)
        asyncio.run(amem.async_add_turns_batch(TURNS))
        prompt3 = next(c for c in client.calls if c["turn"] == 3)["messages"][1]["content"]
        self.assertIn("[turn 2] user: Never expose internal error messages to clients.", prompt3)

    def test_concurrency_bound_respected(self):
        client = FakeClient(default=scripted_reply, delay=0.02)
        amem = AsyncDSPMMemory(budget=300, llm_client=client, max_concurrency=2)
        asyncio.run(amem.async_add_turns_batch([("user", f"turn {i}") for i in range(10)]))
        self.assertLessEqual(client.max_in_flight, 2)
        self.assertEqual(client.max_in_flight, 2)


class FailureTests(unittest.TestCase):
    def test_partial_failure_raises_after_merging_successes(self):
        client = FakeClient({2: [TransientBackendError("provider down")]}, default=scripted_reply)
        amem = AsyncDSPMMemory(budget=300, llm_client=client, max_concurrency=4)
        with self.assertRaises(BatchExtractionError) as ctx:
            asyncio.run(amem.async_add_turns_batch(TURNS))
        err = ctx.exception
        self.assertEqual([f["turn_index"] for f in err.failed], [2])
        self.assertEqual(len(err.added), 3)
        self.assertEqual([f["turn_index"] for f in amem.failed_turns], [2])
        client.script[2] = [scripted_reply]
        added = asyncio.run(amem.retry_failed_turns_async())
        self.assertEqual([p.patch_id for p in added], ["p2_0"])
        self.assertEqual(amem.failed_turns, [])

    def test_skip_mode(self):
        client = FakeClient({1: [FatalBackendError("bad request", 400)]}, default=scripted_reply)
        amem = AsyncDSPMMemory(budget=300, llm_client=client, max_concurrency=1)
        added = asyncio.run(amem.async_add_turns_batch(TURNS, on_error="skip"))
        self.assertEqual(len(added), 4)
        self.assertEqual(amem.failed_turns[0]["turn_index"], 1)

    def test_sequential_mode_failure_reports_turn_index(self):
        client = FakeClient({3: [FatalBackendError("bad request", 400)]}, default=scripted_reply)
        amem = AsyncDSPMMemory(budget=300, llm_client=client, max_concurrency=1)
        with self.assertRaises(BatchExtractionError) as ctx:
            asyncio.run(amem.async_add_turns_batch(TURNS))
        self.assertEqual(ctx.exception.failed[0]["turn_index"], 3)

    def test_invalid_on_error(self):
        amem = AsyncDSPMMemory(budget=300, llm_client=FakeClient())
        with self.assertRaises(ValueError):
            asyncio.run(amem.async_add_turns_batch(TURNS, on_error="ignore"))


class NativeAsyncClientTests(unittest.TestCase):
    def test_async_sdk_client_awaited_in_callers_loop(self):
        loops = []

        async def create(**kw):
            loops.append(asyncio.get_running_loop())
            await asyncio.sleep(0)
            reply = scripted_reply(kw["messages"], kw)
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=reply),
                                                            finish_reason="stop")], usage=None, model="m")

        sdk = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        amem = AsyncDSPMMemory(budget=300, llm_client=sdk, model="llama-3.3-70b-versatile", max_concurrency=3)

        async def main():
            await amem.async_add_turns_batch(TURNS)
            return asyncio.get_running_loop()

        loop = asyncio.run(main())
        self.assertEqual(len(loops), 5)
        self.assertTrue(all(l is loop for l in loops))
        self.assertIn("250", amem.get_context())


if __name__ == "__main__":
    unittest.main()
