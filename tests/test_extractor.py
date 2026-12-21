import asyncio
import json
import unittest
from types import SimpleNamespace

from helpers import FakeClient, P, items_json
from dspm import (ChatResult, ExtractionError, FatalBackendError, JSONGenerationError,
                  RequestTooLargeError, ResponseFormatUnsupported)
from dspm.extractor import (SYSTEM_PROMPT, aextract_turn, build_user_message, extract_patches, extract_turn,
                            items_to_patches, parse_items, select_memory_snapshot)

ITEM = {"type": "constraint", "payload": "Never store raw card numbers.", "polarity": "must_not"}


class ParseTests(unittest.TestCase):
    def check(self, raw, n=1, salvaged=False):
        items, info = parse_items(raw)
        self.assertEqual(len(items), n, raw)
        self.assertEqual(info["salvaged"], salvaged)
        return items

    def test_plain_object(self):
        self.check(items_json(ITEM, ITEM), 2)

    def test_empty_items(self):
        self.check('{"items": []}', 0)

    def test_bare_array_and_single_object(self):
        self.check(json.dumps([ITEM]), 1)
        self.check(json.dumps(ITEM), 1)
        self.check(json.dumps({"patches": [ITEM]}), 1)
        self.check(json.dumps({"items": ITEM}), 1)

    def test_code_fence_and_prose(self):
        self.check("Sure! Here you go:\n```json\n" + items_json(ITEM) + "\n```\nLet me know.", 1)
        self.check("Result: " + items_json(ITEM) + " -- done", 1)

    def test_think_block_before_json(self):
        raw = "<think>The user said {braces} and [brackets]...</think>\n" + items_json(ITEM)
        self.check(raw, 1)

    def test_literal_reasoning_tag_inside_payload_is_preserved(self):
        item = dict(ITEM, payload="Escape the literal <reasoning> tag in HTML templates.")
        items = self.check(items_json(item), 1)
        self.assertIn("<reasoning>", items[0]["payload"])

    def test_trailing_commas_and_python_literals(self):
        self.check('{"items": [{"type": "slot", "payload": "a.b = c",},],}', 1)
        self.check("{'items': [{'type': 'slot', 'payload': 'a.b = c', 'x': None, 'y': True}]}", 1)
        self.check('{"items": [{"type": "slot", "payload": "a.b = c", "ok": true, "n": null}]}', 1)

    def test_backticks_inside_payload(self):
        item = dict(ITEM, type="code", payload="Run ```make deploy``` then `kubectl rollout status`.")
        items = self.check("```json\n" + items_json(item) + "\n```", 1)
        self.assertIn("```make deploy```", items[0]["payload"])
        self.check(items_json(item), 1)

    def test_prose_brackets_are_not_items(self):
        self.check("I found [2] items: " + items_json(ITEM, ITEM), 2)

    def test_truncated_output_salvaged(self):
        raw = items_json(ITEM, ITEM)[:-2] + ', {"type": "constraint", "payl'
        self.check(raw, 2, salvaged=True)

    def test_failures(self):
        for raw in ("", "   ", None, "no json here", "<think>still thinking about {it",
                    '{"error": "cannot comply"}', "[1, 2, 3]"):
            with self.assertRaises(ValueError, msg=repr(raw)):
                parse_items(raw)


class ItemConversionTests(unittest.TestCase):
    def test_ids_types_and_logs(self):
        log = []
        items = [
            {"type": "constraint", "payload": "A"},
            {"type": "Requirements", "payload": "B"},
            {"type": "banana", "payload": "C"},
            {"payload": "D"},
            "not an object",
            {"type": "slot"},
        ]
        ps = items_to_patches(items, 7, "user", error_log=log)
        self.assertEqual([p.patch_id for p in ps], ["p7_0", "p7_1", "p7_2", "p7_3"])
        self.assertEqual([p.patch_type for p in ps], ["constraint", "constraint", "entity", "entity"])
        kinds = [e["type"] for e in log]
        self.assertEqual(kinds.count("unknown_type_mapped"), 2)
        self.assertIn("item_not_object", kinds)
        self.assertIn("empty_payload", kinds)

    def test_no_item_cap_and_no_silent_cut(self):
        log = []
        items = [{"type": "entity", "payload": f"Item number {i}"} for i in range(60)]
        items.append({"type": "entity", "payload": "word " * 1000})
        ps = items_to_patches(items, 0, error_log=log, max_payload_chars=2000)
        self.assertEqual(len(ps), 61)
        self.assertLessEqual(len(ps[-1].payload), 2000)
        self.assertTrue(ps[-1].payload.endswith("…"))
        self.assertEqual([e["type"] for e in log], ["payload_truncated"])

    def test_references_and_local_ids(self):
        items = [
            {"id": "n1", "type": "entity", "payload": "Config service"},
            {"id": "n2", "type": "decision", "payload": "Use it", "dependencies": ["n1", "p3_0"],
             "supersedes": ["p3_1"]},
            {"type": "decision", "payload": "Drop the cron job", "polarity": "cancel", "supersedes": "p2_0"},
            {"id": "p3_0", "type": "entity", "payload": "Reuses a memory id"},
        ]
        items.append({"id": "n5", "type": "entity", "payload": "Self reference", "dependencies": ["n5", "n1", "n1"]})
        ps = items_to_patches(items, 9, known_ids={"p3_0", "p3_1", "p2_0"})
        self.assertEqual(ps[4].dependencies, ["p9_0"])               # no self-dependency, no duplicates
        self.assertEqual(ps[1].dependencies, ["p9_0", "p3_0"])      # memory id not remapped
        self.assertEqual(ps[1].meta["refs_supersede"], ["p3_1"])
        self.assertEqual(ps[2].meta["refs_cancel"], ["p2_0"])
        self.assertEqual(ps[2].meta["refs_supersede"], [])

    def test_slot_canonicalised_and_fields_kept(self):
        ps = items_to_patches([{"type": "slot", "payload": "User wants the east side",
                                "entity": "Hotel", "attribute": "Area", "value": "east"},
                               {"type": "constraint", "text": "Budget max 500 USD", "speaker": "assistant",
                                "polarity": "must not"}], 1)
        self.assertEqual(ps[0].payload, "hotel.area = east")
        self.assertEqual(ps[0].slot_key, "slot::hotel.area")
        self.assertEqual(ps[1].speaker, "assistant")
        self.assertEqual(ps[1].polarity, "must_not")

    def test_non_string_values_coerced(self):
        ps = items_to_patches([{"type": "equation", "payload": {"formula": "a=b*c"}, "value": 42}], 0)
        self.assertIn("formula", ps[0].payload)
        self.assertEqual(ps[0].value, "42")


class PromptTests(unittest.TestCase):
    def test_user_message_contains_memory_ids_recent_turns_and_turn(self):
        mem = [P("p0_0", 0, "constraint", "Refunds within 14 days.", entity="refund", attribute="window")]
        msg = build_user_message("Make it 30 days.", 3, "user", mem, [(2, "assistant", "Anything else?")])
        self.assertIn("p0_0 | constraint | Refunds within 14 days. | entity=refund; attribute=window", msg)
        self.assertIn("[turn 2] assistant: Anything else?", msg)
        self.assertIn("CURRENT TURN (turn 3, speaker: user):\nMake it 30 days.", msg)
        self.assertIn("(empty)", build_user_message("x", 0, "user"))
        self.assertIn("JSON", SYSTEM_PROMPT)

    def test_snapshot_prefers_relevant_and_recent(self):
        mem = [P(f"p{i}", i, "entity", f"Unrelated fact number {i} about gardening") for i in range(100)]
        mem.append(P("target", 0, "constraint", "The invoice currency must be EUR."))
        mem.append(P("gone", 1, "constraint", "Old invoice rule", status="superseded", superseded_by="target"))
        snap = select_memory_snapshot(mem, "change the invoice currency to USD", 100, limit=10)
        ids = [p.patch_id for p in snap]
        self.assertEqual(len(snap), 10)
        self.assertIn("target", ids)
        self.assertNotIn("gone", ids)
        self.assertIn("p99", ids)


class ExtractTurnTests(unittest.TestCase):
    def test_basic_and_json_mode_requested(self):
        client = FakeClient({0: [items_json(ITEM)]})
        res = extract_turn("Never store card numbers.", 0, client)
        self.assertEqual(len(res.patches), 1)
        self.assertTrue(client.calls[0]["json_mode"])
        self.assertEqual(res.attempts, 1)
        self.assertEqual(res.usage["prompt_tokens"], 50)

    def test_json_mode_fallback_is_remembered(self):
        client = FakeClient({0: [ResponseFormatUnsupported("no json mode", 400), items_json(ITEM)],
                             1: [items_json(ITEM)]})
        log = []
        res = extract_turn("x", 0, client, error_log=log)
        self.assertEqual(len(res.patches), 1)
        self.assertEqual([c["json_mode"] for c in client.calls], [True, False])
        self.assertIs(client.supports_json_mode, False)
        self.assertEqual(log[0]["type"], "json_mode_disabled")
        extract_turn("y", 1, client)
        self.assertFalse(client.calls[-1]["json_mode"])

    def test_parse_retry_adds_reminder(self):
        client = FakeClient({0: ["I cannot output JSON, sorry", items_json(ITEM)]})
        res = extract_turn("x", 0, client)
        self.assertEqual(len(res.patches), 1)
        self.assertNotIn("IMPORTANT", client.calls[0]["messages"][0]["content"])
        self.assertIn("IMPORTANT", client.calls[1]["messages"][0]["content"])

    def test_truncation_doubles_max_tokens(self):
        cut = ChatResult(content=items_json(ITEM, ITEM)[:-3], finish_reason="length")
        client = FakeClient({0: [cut, items_json(ITEM, ITEM, ITEM)]})
        log = []
        res = extract_turn("x", 0, client, max_tokens=1000, error_log=log)
        self.assertEqual(len(res.patches), 3)
        self.assertEqual([c["max_tokens"] for c in client.calls], [1000, 2000])
        self.assertFalse(res.salvaged)

    def test_truncated_salvage_accepted_when_out_of_retries(self):
        cut = ChatResult(content=items_json(ITEM, ITEM)[:-2] + ', {"type": "con', finish_reason="length")
        client = FakeClient({0: [cut]})
        log = []
        res = extract_turn("x", 0, client, parse_retries=0, error_log=log)
        self.assertEqual(len(res.patches), 2)
        self.assertTrue(res.salvaged)
        self.assertIn("truncated_output_salvaged", [e["type"] for e in log])

    def test_groq_failed_generation_is_used(self):
        err = JSONGenerationError("bad json", 400, failed_generation="```json\n" + items_json(ITEM) + "\n```")
        client = FakeClient({0: [err]})
        res = extract_turn("x", 0, client)
        self.assertEqual(len(res.patches), 1)
        self.assertEqual(len(client.calls), 1)

    def test_groq_failed_generation_unusable_retries_without_json_mode(self):
        client = FakeClient({0: [JSONGenerationError("bad", 400, failed_generation="garbage"), items_json(ITEM)]})
        res = extract_turn("x", 0, client)
        self.assertEqual(len(res.patches), 1)
        self.assertEqual([c["json_mode"] for c in client.calls], [True, False])

    def test_request_too_large_shrinks_request(self):
        mem = [P(f"m{i}", i, "entity", f"Fact {i} about the project") for i in range(60)]
        client = FakeClient({5: [RequestTooLargeError("413", 413), items_json(ITEM)]})
        log = []
        res = extract_turn("x", 5, client, memory=mem, max_tokens=2000, error_log=log)
        self.assertEqual(len(res.patches), 1)
        first, second = client.calls[0], client.calls[1]
        self.assertLess(len(second["messages"][1]["content"]), len(first["messages"][1]["content"]))
        self.assertEqual(second["max_tokens"], 1000)
        self.assertIn("request_shrunk", [e["type"] for e in log])

    def test_fatal_error_propagates_without_retry(self):
        client = FakeClient({0: [FatalBackendError("bad key", 401)]})
        log = []
        with self.assertRaises(FatalBackendError):
            extract_turn("x", 0, client, error_log=log)
        self.assertEqual(len(client.calls), 1)
        self.assertEqual(log[-1]["type"], "backend_error")

    def test_gives_up_with_extraction_error(self):
        client = FakeClient({4: ["nope"]})
        log = []
        with self.assertRaises(ExtractionError) as ctx:
            extract_turn("x", 4, client, parse_retries=2, error_log=log)
        self.assertEqual(len(client.calls), 3)
        self.assertEqual(ctx.exception.turn_index, 4)
        self.assertEqual(ctx.exception.raw_output, "nope")
        self.assertEqual(log[-1]["type"], "extraction_failed")

    def test_empty_turn_rejected(self):
        with self.assertRaises(ValueError):
            extract_turn("  ", 0, FakeClient())

    def test_legacy_extract_patches_with_chat_object(self):
        class OldStyle:
            model = "old"

            def chat(self, **kw):
                content = items_json(ITEM)
                return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content),
                                                                finish_reason="stop")], usage=None)

        ps = extract_patches("Never store card numbers.", 3, OldStyle(), recent_context="earlier text")
        self.assertEqual([p.patch_id for p in ps], ["p3_0"])

    def test_async_extract(self):
        client = FakeClient({2: [items_json(ITEM)]})
        res = asyncio.run(aextract_turn("x", 2, client, role="assistant"))
        self.assertEqual(res.patches[0].speaker, "assistant")
        self.assertEqual(len(client.loops), 1)


if __name__ == "__main__":
    unittest.main()


class TurnClippingTests(unittest.TestCase):
    ITEM = {"type": "constraint", "payload": "Never log card numbers.", "entity": "logging",
            "attribute": "card numbers", "value": "never"}

    def test_clip_keeps_head_and_tail(self):
        from dspm.extractor import clip_turn
        text = "START rule one. " + ("filler words here " * 2000) + "END final decision."
        out, omitted = clip_turn(text, 3000)
        self.assertLessEqual(len(out), 3000)
        self.assertTrue(out.startswith("START rule one."))
        self.assertTrue(out.endswith("END final decision."))
        self.assertIn(f"[... {omitted} characters omitted ...]", out)
        self.assertEqual(clip_turn("short", 3000), ("short", 0))
        self.assertEqual(clip_turn(text, 0), (text, 0))           # 0 disables clipping

    def test_long_turn_is_clipped_and_logged(self):
        client = FakeClient({0: [items_json(self.ITEM)]})
        log = []
        text = "Never log card numbers. " + "x " * 20000
        res = extract_turn(text, 0, client, error_log=log, max_turn_chars=4000)
        self.assertEqual(len(res.patches), 1)
        sent = client.calls[0]["messages"][-1]["content"]
        self.assertLess(len(sent), 4000 + 400)
        self.assertIn("characters omitted", sent)
        self.assertEqual([e["type"] for e in log], ["turn_truncated"])

    def test_request_too_large_also_shrinks_the_turn(self):
        client = FakeClient({0: [RequestTooLargeError("413", 413), items_json(self.ITEM)]})
        log = []
        text = "Never log card numbers. " + "y " * 10000
        extract_turn(text, 0, client, error_log=log)
        first = client.calls[0]["messages"][-1]["content"]
        second = client.calls[1]["messages"][-1]["content"]
        self.assertLess(len(second), len(first) * 0.75)
        shrunk = [e for e in log if e["type"] == "request_shrunk"]
        self.assertEqual(len(shrunk), 1)
        self.assertLess(shrunk[0]["max_turn_chars"], 12000)

    def test_memory_passes_max_turn_chars(self):
        from dspm import DSPMMemory
        client = FakeClient({0: [items_json(self.ITEM)]})
        mem = DSPMMemory(llm_client=client, max_turn_chars=2500)
        mem.add_turn("assistant", "Never log card numbers. " + "z " * 5000)
        self.assertLess(len(client.calls[0]["messages"][-1]["content"]), 2500 + 400)
        self.assertTrue(any(e["type"] == "turn_truncated" for e in mem.error_log))
