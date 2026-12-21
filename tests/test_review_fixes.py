"""Fixes from the external review (DialogKit / vLLM tests): multi-party transcripts, the "stable"
line order for prompt caches, safe compact negations, query case, small context windows."""
import asyncio
import unittest

from helpers import FakeClient, P, items_json
from dspm import (AsyncDSPMMemory, DSPMEngine, DSPMMemory, SemanticPatch, TAG_LEGEND, parse_transcript)
from dspm.client import classify_http_error
from dspm.errors import RequestTooLargeError
from dspm.extractor import extract_turn
from dspm.relevance import RelevanceScorer

DIALOGUE = """Agent:  Hello, this is Marta from the Home Care Support Program. Am I speaking with Edward?
Caregiver:  Hi Marta, no, it's Julia, his daughter.
He is in the other room.

Agent:  The echo is next Wednesday at 10:30.
Patient:  Fine. Note: I hate the cold gel.
"""


class TranscriptTests(unittest.TestCase):
    def test_speakers_keep_their_names_and_lines_join(self):
        turns = parse_transcript(DIALOGUE)
        self.assertEqual([s for s, _ in turns], ["Agent", "Caregiver", "Agent", "Patient"])
        self.assertEqual(turns[1][1], "Hi Marta, no, it's Julia, his daughter.\nHe is in the other room.")
        self.assertIn("10:30", turns[2][1])                 # a time is not a speaker label
        self.assertEqual(turns[3][1], "Fine. Note: I hate the cold gel.")

    def test_colon_inside_a_line_and_urls_are_not_labels(self):
        turns = parse_transcript("user: see https://example.com: it works\nassistant: ok")
        self.assertEqual(turns, [("user", "see https://example.com: it works"), ("assistant", "ok")])

    def test_speakers_filter_and_roles(self):
        text = "Agent: hi\nNote: not a speaker\nPatient: hello"
        self.assertEqual([s for s, _ in parse_transcript(text)], ["Agent", "Note", "Patient"])
        turns = parse_transcript(text, speakers=["agent", "PATIENT"], roles={"Agent": "assistant"})
        self.assertEqual(turns, [("assistant", "hi\nNote: not a speaker"), ("PATIENT", "hello")])

    def test_text_before_first_label_and_errors(self):
        self.assertEqual(parse_transcript("intro line\nBob: hi")[0], ("user", "intro line"))
        with self.assertRaises(ValueError):
            parse_transcript("  \n \n")
        with self.assertRaises(ValueError):
            parse_transcript("Bob: hi", speakers=[" "])

    def test_add_transcript_passes_each_speaker_to_the_extractor(self):
        client = FakeClient(default=items_json({"type": "decision", "payload": "Echo next Wednesday at 10:30."}))
        mem = DSPMMemory(budget=400, llm_client=client)
        mem.add_transcript(DIALOGUE, batch_turns=1)
        headers = [c["messages"][-1]["content"].split("CURRENT TURN")[1].split("\n")[0] for c in client.calls]
        self.assertEqual([h.split("speaker: ")[1].rstrip("):") for h in headers],
                         ["Agent", "Caregiver", "Agent", "Patient"])
        self.assertEqual([t["role"] for t in mem.turn_history], ["Agent", "Caregiver", "Agent", "Patient"])
        self.assertIn("(Agent) Echo next Wednesday", mem.get_context())   # named speakers are shown
        self.assertIn('"(name) ..."', TAG_LEGEND)

    def test_named_speakers_are_guaranteed_like_the_user(self):
        mem = DSPMMemory(budget=400, llm_client=FakeClient())
        mem.add_patches([P("c1", 1, "constraint", "Max fee is 0.5% per transaction.", speaker="Agent"),
                         P("c2", 2, "constraint", "Never call after 8 pm.", speaker="assistant")])
        self.assertTrue(mem._engine.is_guaranteed(mem.all_patches[0]))
        self.assertFalse(mem._engine.is_guaranteed(mem.all_patches[1]))

    def test_async_add_transcript(self):
        client = FakeClient(default=items_json({"type": "entity", "payload": "Julia is Edward's daughter."}))
        mem = AsyncDSPMMemory(budget=400, llm_client=client, max_concurrency=1)
        asyncio.run(mem.async_add_transcript(DIALOGUE, batch_turns=1))
        self.assertEqual(len(mem.turn_history), 4)


class StableOrderTests(unittest.TestCase):
    def patches(self):
        return [P("s1", 1, "slot", "hotel.area = east"),
                P("c1", 2, "constraint", "Never store raw card numbers."),
                P("e1", 3, "entity", "Kuba is the physiotherapist."),
                P("d1", 4, "decision", "Deploy on Fly.io.")]

    def test_guaranteed_first_then_oldest_first(self):
        res = DSPMEngine(400, order="stable").select(self.patches())
        self.assertEqual([it.patch.patch_id for it in res.items], ["c1", "d1", "s1", "e1"])
        res = DSPMEngine(400).select(self.patches())          # default "type" order is unchanged
        self.assertEqual([it.patch.patch_id for it in res.items], ["c1", "d1", "s1", "e1"][:2] + ["s1", "e1"])

    def test_new_critical_keeps_the_previous_prefix(self):
        eng = DSPMEngine(400, order="stable")
        before = eng.select(self.patches()).text
        crit_block = "\n".join(before.splitlines()[:2])
        after = eng.select(self.patches() + [P("c2", 5, "constraint", "Webhook timeout is 10 seconds.")]).text
        self.assertTrue(after.startswith(crit_block + "\n[CON] Webhook timeout"))

    def test_type_order_inserts_new_constraint_before_decisions(self):
        eng = DSPMEngine(400)
        after = eng.select(self.patches() + [P("c2", 5, "constraint", "Webhook timeout is 10 seconds.")]).text
        self.assertEqual(after.splitlines()[1], "[CON] Webhook timeout is 10 seconds.")

    def test_memory_option_and_validation(self):
        mem = DSPMMemory(budget=400, llm_client=FakeClient(), order="stable")
        self.assertEqual(mem._engine.order, "stable")
        with self.assertRaises(ValueError):
            DSPMEngine(400, order="random")


class CompactNegationTests(unittest.TestCase):
    def test_already_negative_value_is_not_negated_again(self):
        p = SemanticPatch("x", 1, "constraint",
                          "Julia cannot take him to the echocardiogram because she works that morning.",
                          entity="Julia availability for echocardiogram transport", attribute="status",
                          value="unavailable due to work", polarity="must_not")
        self.assertIsNone(p.compact_form())
        self.assertEqual(p.render("compact"), p.render("full"))

    def test_plain_value_of_a_prohibition_still_compacts(self):
        p = SemanticPatch("y", 1, "constraint", "Never store raw card numbers in any database.",
                          entity="card data", attribute="storage", value="raw card numbers", polarity="must_not")
        self.assertEqual(p.compact_form(), "card data storage: NOT raw card numbers")

    def test_must_not_without_negation_in_the_sentence_is_not_compacted(self):
        p = SemanticPatch("z", 1, "constraint", "The driver should talk about the weather only.",
                          entity="driver", attribute="topics", value="politics", polarity="must_not")
        self.assertIsNone(p.compact_form())


class QueryCaseTests(unittest.TestCase):
    def test_query_case_and_punctuation_do_not_change_ranking(self):
        docs = ["Max fee is 0.5% per transaction.", "Webhook timeout is 10 seconds.", "Kuba is the physio."]
        s = RelevanceScorer()
        self.assertEqual(s.scores("What are the rules?", docs), s.scores("what are the RULES", docs))
        self.assertEqual(s.scores("Webhook timeout?", docs), s.scores("webhook TIMEOUT", docs))


class SmallContextWindowTests(unittest.TestCase):
    MSG = ("This model's maximum context length is 2048 tokens. However, you requested 2000 output tokens "
           "and your prompt contains 1835 characters (more than 1488 characters).")

    def test_vllm_context_error_is_request_too_large(self):
        self.assertIsInstance(classify_http_error(400, self.MSG), RequestTooLargeError)

    def test_extraction_recovers_by_asking_for_fewer_output_tokens(self):
        client = FakeClient({3: [classify_http_error(400, self.MSG), items_json(
            {"type": "constraint", "payload": "Webhook timeout is at most 30 seconds."})]})
        res = extract_turn("Webhook timeout is at most 30 seconds.", 3, client, max_tokens=2000)
        self.assertEqual(len(res.patches), 1)
        self.assertEqual([c["max_tokens"] for c in client.calls], [2000, 1000])


if __name__ == "__main__":
    unittest.main()
