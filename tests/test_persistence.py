import json
import os
import shutil
import tempfile
import unittest
from unittest import mock

from helpers import FakeClient, items_json
from dspm import CorruptMemoryError, CorruptNotebookError, DSPMMemory
from dspm import persistence

SCRIPT = {
    0: [items_json({"type": "constraint", "payload": "Refunds within 14 days.", "entity": "refund",
                    "attribute": "window", "value": "14 days"},
                   {"type": "slot", "payload": "hotel.area = east"})],
    1: [items_json({"type": "decision", "payload": "Refund window is now 30 days.", "entity": "refund",
                    "attribute": "window", "value": "30 days"},
                   {"type": "entity", "payload": "Alice is the account manager."})],
    2: ["garbage that never parses"],
}


def read_text(path):
    with open(path, encoding="utf-8") as fh:
        return fh.read()


def build_memory():
    mem = DSPMMemory(budget=300, llm_client=FakeClient(SCRIPT), on_extraction_error="skip", parse_retries=0)
    mem.add_turn("user", "Refunds within 14 days, hotel in the east.")
    mem.add_turn("user", "Make it 30 days. Alice manages the account.")
    mem.add_turn("user", "This turn fails to extract.")
    return mem


class PersistenceTestCase(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="dspm-test-")
        self.path = os.path.join(self.dir, "memory.json")

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def write(self, data):
        with open(self.path, "w", encoding="utf-8") as fh:
            fh.write(data if isinstance(data, str) else json.dumps(data))


class RoundTripTests(PersistenceTestCase):
    def test_replace_restores_everything(self):
        mem = build_memory()
        before = mem.get_context("refund")
        mem.save(self.path)
        data = json.loads(read_text(self.path))
        self.assertEqual((data["format"], data["schema_version"]), ("dspm-memory", 2))

        fresh = DSPMMemory(budget=300, llm_client=FakeClient(SCRIPT))
        fresh.add_turn("user", "something that will be replaced")
        warnings = fresh.load(self.path)
        self.assertEqual(warnings, [])
        self.assertEqual(fresh.get_context("refund"), before)
        self.assertEqual([p.to_dict() for p in fresh.patches(include_history=True)],
                         [p.to_dict() for p in mem.patches(include_history=True)])
        self.assertEqual(fresh.stats["turns"], 3)
        self.assertEqual(fresh.failed_turns[0]["turn_index"], 2)
        self.assertEqual(fresh.stats["conversation_tokens"], mem.stats["conversation_tokens"])
        self.assertEqual(len(fresh.turn_history), 3)

    def test_restore_budget_option(self):
        build_memory().save(self.path)
        kept = DSPMMemory(budget=123)
        kept.load(self.path)
        self.assertEqual(kept.budget, 123)
        restored = DSPMMemory(budget=123)
        restored.load(self.path, restore_budget=True)
        self.assertEqual(restored.budget, 300)

    def test_continue_after_load(self):
        mem = build_memory()
        mem.save(self.path)
        client = FakeClient({3: [items_json({"type": "slot", "payload": "hotel.area = west"})]})
        resumed = DSPMMemory(budget=300, llm_client=client)
        resumed.load(self.path)
        resumed.add_turn("user", "Actually the west.")
        self.assertEqual(client.calls[0]["turn"], 3)
        self.assertIn("hotel.area = west", resumed.get_context())
        self.assertNotIn("east", resumed.get_context().replace("(was east)", ""))   # only as the marker

    def test_merge_mode_current_memory_wins(self):
        saved = build_memory()
        saved.save(self.path)
        client = FakeClient({0: [items_json({"type": "slot", "payload": "hotel.area = north"})]})
        current = DSPMMemory(budget=300, llm_client=client)
        current.add_turn("user", "Hotel in the north.")
        current.load(self.path, mode="merge")
        ctx = current.get_context()
        self.assertIn("hotel.area = north", ctx)
        self.assertNotIn("hotel.area = east", ctx)
        self.assertIn("Alice", ctx)
        self.assertIn("30 days", ctx)
        ids = [p.patch_id for p in current.patches(include_history=True)]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertTrue(any(i.startswith("m1_") for i in ids))
        self.assertEqual(current.stats["turns"], 3)

    def test_invalid_mode(self):
        build_memory().save(self.path)
        with self.assertRaises(ValueError):
            DSPMMemory().load(self.path, mode="append")


class CorruptionTests(PersistenceTestCase):
    def test_unreadable_file_always_raises(self):
        self.write("{not json")
        for strict in (True, False):
            with self.assertRaises(CorruptMemoryError):
                DSPMMemory().load(self.path, strict=strict)
        self.assertIs(CorruptNotebookError, CorruptMemoryError)

    def test_missing_file(self):
        with self.assertRaises(FileNotFoundError):
            DSPMMemory().load(os.path.join(self.dir, "nope.json"))

    def test_wrong_format_and_newer_schema(self):
        self.write({"format": "something-else", "schema_version": 2, "patches": []})
        with self.assertRaises(CorruptMemoryError):
            DSPMMemory().load(self.path)
        self.write({"format": "dspm-memory", "schema_version": 99, "patches": [], "next_turn": 0})
        with self.assertRaises(CorruptMemoryError):
            DSPMMemory().load(self.path)
        warnings = DSPMMemory().load(self.path, strict=False)
        self.assertTrue(any("schema_version 99" in w for w in warnings))

    def test_bad_patch_strict_vs_lenient(self):
        good = {"patch_id": "a", "turn_index": 0, "patch_type": "constraint", "payload": "Keep me."}
        bad = {"patch_id": "b", "turn_index": "zero", "patch_type": "constraint", "payload": "x"}
        dup = dict(good, payload="Duplicate id.")
        self.write({"format": "dspm-memory", "schema_version": 2, "next_turn": 1, "patches": [good, bad, dup]})
        with self.assertRaises(CorruptMemoryError):
            DSPMMemory().load(self.path)
        mem = DSPMMemory()
        warnings = mem.load(self.path, strict=False)
        self.assertEqual(len(warnings), 2)
        self.assertEqual(sorted(p.payload for p in mem.all_patches), ["Duplicate id.", "Keep me."])
        self.assertTrue(any(e["type"] == "load_warning" for e in mem.error_log))

    def test_history_patch_without_link_rejected_in_strict(self):
        p = {"patch_id": "a", "turn_index": 0, "patch_type": "slot", "payload": "x.y = 1", "status": "superseded"}
        self.write({"format": "dspm-memory", "schema_version": 2, "next_turn": 1, "patches": [p]})
        with self.assertRaises(CorruptMemoryError):
            DSPMMemory().load(self.path)


class AtomicWriteTests(PersistenceTestCase):
    def test_failed_replace_keeps_old_file_and_cleans_up(self):
        mem = build_memory()
        mem.save(self.path)
        original = read_text(self.path)
        mem.add_patches([])
        with mock.patch("dspm.persistence.os.replace", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                mem.save(self.path)
        self.assertEqual(read_text(self.path), original)
        self.assertEqual(sorted(os.listdir(self.dir)), ["memory.json"])

    def test_unserialisable_state_writes_nothing(self):
        mem = build_memory()
        mem.all_patches[0].meta["bad"] = object()
        with self.assertRaises(TypeError):
            mem.save(self.path)
        self.assertEqual(os.listdir(self.dir), [])

    def test_atomic_write_text(self):
        persistence.atomic_write_text(self.path, "hello")
        persistence.atomic_write_text(self.path, "world")
        self.assertEqual(read_text(self.path), "world")
        self.assertEqual(os.listdir(self.dir), ["memory.json"])

    def test_windows_sharing_violation_is_retried(self):
        persistence.atomic_write_text(self.path, "old")
        real_replace = os.replace
        calls = []

        def flaky(src, dst):
            calls.append(src)
            if len(calls) <= 2:
                raise PermissionError(13, "The process cannot access the file")
            real_replace(src, dst)

        with mock.patch("dspm.persistence.os.name", "nt"), \
                mock.patch("dspm.persistence.os.replace", side_effect=flaky), \
                mock.patch("dspm.persistence.time.sleep") as slept:
            persistence.atomic_write_text(self.path, "new")
        self.assertEqual(read_text(self.path), "new")
        self.assertEqual(len(calls), 3)
        self.assertEqual(slept.call_count, 2)
        self.assertEqual(os.listdir(self.dir), ["memory.json"])

    def test_persistent_lock_gives_up_and_cleans_up(self):
        persistence.atomic_write_text(self.path, "old")
        with mock.patch("dspm.persistence.os.name", "nt"), \
                mock.patch("dspm.persistence.os.replace", side_effect=PermissionError(13, "locked")), \
                mock.patch("dspm.persistence.time.sleep"):
            with self.assertRaises(PermissionError):
                persistence.atomic_write_text(self.path, "new")
        self.assertEqual(read_text(self.path), "old")
        self.assertEqual(os.listdir(self.dir), ["memory.json"])

    def test_withdrawal_record_round_trips_strictly(self):
        from helpers import P
        mem = DSPMMemory(budget=200)
        mem.add_patches([P("a", 0, "slot", "hotel.type = guesthouse")])
        mem.add_patches([P("c", 3, "slot", "hotel.type = guesthouse", polarity="cancel")])
        self.assertEqual(mem.get_context(), "")
        mem.save(self.path)
        clone = DSPMMemory(budget=200)
        self.assertEqual(clone.load(self.path, strict=True), [])
        self.assertEqual(clone.get_context(), "")
        self.assertEqual(len(clone.patch_history), 2)


class LegacyTests(PersistenceTestCase):
    def test_v06_file_loads_and_is_remerged(self):
        legacy = {
            "version": "0.6.3", "budget": 400, "turn_index": 7, "ema_query": {"constraint": 0.4},
            "patches": [
                {"patch_id": "p0_0", "turn_index": 0, "patch_type": "constraint",
                 "payload": "Access tokens expire after 15 minutes.", "dependencies": [], "utility": 0.0,
                 "is_delta": False, "delta_base": "", "causal_depth": 0},
                {"patch_id": "p5_0", "turn_index": 5, "patch_type": "constraint",
                 "payload": "Access tokens now expire after 30 minutes.", "dependencies": [], "utility": 0.0,
                 "is_delta": False, "delta_base": "", "causal_depth": 0},
                {"patch_id": "p6_0", "turn_index": 6, "patch_type": "entity",
                 "payload": "Stripe handles card payments.", "dependencies": ["p5_0"], "utility": 0.0,
                 "is_delta": False, "delta_base": "", "causal_depth": 0},
            ],
        }
        self.write(legacy)
        mem = DSPMMemory(budget=300)
        self.assertEqual(mem.load(self.path), [])
        self.assertEqual(mem.stats["turns"], 7)
        self.assertEqual(sorted(p.patch_id for p in mem.all_patches), ["p5_0", "p6_0"])
        self.assertEqual(mem.patch_history[0].superseded_by, "p5_0")


if __name__ == "__main__":
    unittest.main()
