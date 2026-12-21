"""HybridMemory (full history while it fits, frozen memory + recent turns after) and compression."""
import asyncio
import os
import re
import tempfile
import unittest

from helpers import FakeClient, items_json, word_counter
from dspm import ChatResult, ExtractionError, HybridMemory, compress_transcript, consolidate, DSPMMemory
from dspm.compress import anchors
from dspm.hybrid import RECALL_HEADER, RECALL_MODES, _pieces, chat_message

_TURN_LINE = re.compile(r"^\[turn (\d+)\] [^:]+: (.*)$", re.MULTILINE)


def echo(messages, kwargs):
    """Fake extractor: one fact per turn, the turn's first words."""
    msg = messages[-1]["content"]
    if "NEW TURNS" in msg:
        new = msg.split("NEW TURNS", 1)[1]
        return items_json(*({"turn": int(m.group(1)), "type": "entity", "entity": "topic",
                             "payload": " ".join(m.group(2).split()[:6])} for m in _TURN_LINE.finditer(new)))
    current = msg.split("CURRENT TURN", 1)[1].split("\n", 1)[1]
    return items_json({"type": "entity", "entity": "topic", "payload": " ".join(current.split()[:6])})


def chat(i):
    role = "user" if i % 2 == 0 else "assistant"
    return role, f"Message {i} talks about item{i} and keeps going for a while with filler words here."


def hybrid(client, **kw):
    kw.setdefault("window_tokens", 200)
    kw.setdefault("keep_tokens", 80)
    kw.setdefault("memory_budget", 60)
    return HybridMemory(client, token_counter=word_counter, batch_turns=4, **kw)


class PassThroughTests(unittest.TestCase):
    def test_below_the_window_the_prompt_is_the_full_history(self):
        client = FakeClient(default=echo)
        h = HybridMemory(client, window_tokens=100000)
        turns = [chat(i) for i in range(30)]
        for role, text in turns:
            h.add_turn(role, text)
        self.assertEqual(h.messages(), [{"role": r, "content": t} for r, t in turns])
        self.assertEqual(h.messages(system="S", new_message="Q"),
                         [{"role": "system", "content": "S"}] + [{"role": r, "content": t} for r, t in turns]
                         + [{"role": "user", "content": "Q"}])
        self.assertEqual(h.as_text(), "\n".join(f"{r}: {t}" for r, t in turns))
        self.assertEqual(client.calls, [])
        self.assertEqual(h.stats["checkpoints"], 0)

    def test_other_speakers_become_named_user_messages(self):
        self.assertEqual(chat_message("Caregiver", "He slept well."),
                         {"role": "user", "content": "Caregiver: He slept well."})
        self.assertEqual(chat_message("Assistant", "Ok"), {"role": "assistant", "content": "Ok"})


class CheckpointTests(unittest.TestCase):
    def test_checkpoint_moves_old_turns_in_batches_and_keeps_the_window(self):
        client = FakeClient(default=echo)
        h = hybrid(client)
        for i in range(40):
            h.add_turn(*chat(i))
            self.assertLessEqual(h.history_tokens(), 200)
        st = h.stats
        self.assertGreater(st["checkpoints"], 0)
        self.assertEqual(st["turns"], 40)
        msgs = h.messages()
        self.assertEqual(msgs[0]["role"], "system")
        self.assertIn("Memory of the earlier part of this conversation (turns 1 to", msgs[0]["content"])
        self.assertIn("- topic: ", msgs[0]["content"])                        # grouped layout
        self.assertEqual([m["content"] for m in msgs[1:]], [t for _, t in h.recent_turns])
        self.assertEqual(st["turns_in_memory"] + st["verbatim_turns"], 40)
        self.assertLess(st["llm_calls"], st["turns_in_memory"])                # batched: fewer calls than turns
        self.assertTrue(all("NEW TURNS" in c["messages"][-1]["content"] for c in client.calls))

    def test_prompt_only_grows_at_the_end_between_checkpoints(self):
        h = hybrid(FakeClient(default=echo))
        prev, same_prefix, checkpoints = None, 0, 0
        for i in range(60):
            before = h.stats["checkpoints"]
            h.add_turn(*chat(i))
            cur = h.messages()
            if prev is not None and h.stats["checkpoints"] == before:
                self.assertEqual(cur[:len(prev)], prev)                       # earlier messages unchanged
                same_prefix += 1
            else:
                checkpoints += 1
            prev = cur
        self.assertGreater(same_prefix, 3 * checkpoints)

    def test_huge_turns_stay_verbatim(self):
        h = hybrid(FakeClient(default=echo), min_recent_turns=2)
        h.add_turn("user", "word " * 500)
        h.add_turn("assistant", "word " * 500)
        self.assertEqual(h.stats["turns_in_memory"], 0)                       # nothing may move
        h.add_turn("user", "short")
        self.assertEqual(h.stats["turns_in_memory"], 1)

    def test_settings_are_validated(self):
        with self.assertRaises(ValueError):
            HybridMemory(FakeClient(), window_tokens=100, keep_tokens=60, memory_budget=40)
        with self.assertRaises(ValueError):
            HybridMemory(FakeClient(), window_tokens=0)
        with self.assertRaises(ValueError):
            HybridMemory(FakeClient(), on_extraction_error="ignore")


class FailureTests(unittest.TestCase):
    def test_failed_batch_stays_verbatim_and_is_retried(self):
        failing = {"on": True}

        def reply(messages, kwargs):
            if failing["on"]:
                return ChatResult(content="not json at all", usage={})
            return echo(messages, kwargs)

        h = hybrid(FakeClient(default=reply))
        with self.assertRaises(ExtractionError):
            for i in range(40):
                h.add_turn(*chat(i))
        self.assertEqual(h.stats["turns_in_memory"], 0)
        self.assertEqual(h.memory.failed_turns, [])
        failing["on"] = False
        moved = h.checkpoint()
        self.assertGreater(moved, 0)
        self.assertGreater(h.stats["active_patches"], 0)

    def test_keep_mode_does_not_raise(self):
        h = hybrid(FakeClient(default=ChatResult(content="nope", usage={})), on_extraction_error="keep")
        for i in range(30):
            h.add_turn(*chat(i))
        self.assertEqual(h.stats["turns_in_memory"], 0)
        self.assertGreater(h.stats["failed_checkpoints"], 0)


class PersistenceAndAsyncTests(unittest.TestCase):
    def test_save_and_load(self):
        h = hybrid(FakeClient(default=echo))
        for i in range(40):
            h.add_turn(*chat(i))
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "h.json")
            h.save(path)
            g = hybrid(FakeClient(default=echo))
            g.load(path)
        self.assertEqual(g.messages(), h.messages())
        self.assertEqual(g.stats["turns_in_memory"], h.stats["turns_in_memory"])
        self.assertEqual(len(g.memory.patches()), len(h.memory.patches()))

    def test_async_add_turn(self):
        h = hybrid(FakeClient(default=echo))

        async def run():
            for i in range(40):
                await h.add_turn_async(*chat(i))
        asyncio.run(run())
        self.assertGreater(h.stats["checkpoints"], 0)
        self.assertLessEqual(h.history_tokens(), 200)


DIALOGUE = "\n".join(f"{'Agent' if i % 2 else 'Patient'}: Line {i} says the value is {i * 3} units today."
                     for i in range(24))


class CompressTests(unittest.TestCase):
    def test_fitting_dialogue_is_returned_unchanged(self):
        client = FakeClient(default=echo)
        self.assertEqual(compress_transcript("A: hi\nB: hello", 100, client), "A: hi\nB: hello")
        self.assertEqual(client.calls, [])

    def test_long_dialogue_is_batched_and_fits(self):
        client = FakeClient(default=echo)
        out = compress_transcript(DIALOGUE, 120, client, token_counter=word_counter)
        self.assertLessEqual(word_counter(out), 120)
        self.assertEqual(len(client.calls), 3)                               # 24 turns, 8 per call
        self.assertTrue(out.startswith("Facts:"))

    def memory(self):
        mem = DSPMMemory(budget=400, llm_client=FakeClient(), token_counter=word_counter)
        from helpers import P
        mem.add_patches([P("c1", 0, "constraint", "Edward must not eat more than 2 pickles a week.",
                           entity="Edward"),
                         P("c2", 1, "decision", "Julia drives Edward to the clinic on Friday.", entity="Julia")]
                        + [P(f"e{i}", 2 + i, "entity", f"Kuba noted detail number {i} about the exercises today.",
                             entity="Kuba") for i in range(12)])
        return mem

    def test_prose_that_lost_a_number_gets_the_item_back(self):
        mem = self.memory()
        client = FakeClient(default="Edward must avoid pickles. Julia drives Edward to the clinic on Friday.")
        res = consolidate(mem, 60, client)
        self.assertEqual(res.style, "prose")
        self.assertEqual(len(res.appended), 1)
        self.assertIn("Also: Edward: must not eat more than 2 pickles a week", res.text)
        self.assertLessEqual(res.tokens, 60)

    def test_a_possessive_name_counts_as_kept(self):
        from helpers import P
        p = P("d1", 0, "decision", "Julia books Edward's van to the clinic for 9:30.", entity="Julia")
        self.assertEqual(anchors(p), ["9:30", "Julia", "Edward"])
        mem = self.memory()
        mem.add_patches([p])
        prose = ("Edward must not eat more than 2 pickles a week. Julia drives Edward to the clinic on Friday "
                 "and books a van for Mr. Edward at 9:30.")
        res = consolidate(mem, 60, FakeClient(default=prose))
        self.assertEqual((res.style, res.appended), ("prose", []))

    def test_prose_that_does_not_fit_falls_back_to_the_memory(self):
        mem = self.memory()
        res = consolidate(mem, 60, FakeClient(default="word " * 200))
        self.assertEqual((res.style, res.reason), ("memory", "rewrite too long"))
        self.assertLessEqual(res.tokens, 60)

    SHORT = "Edward must not eat more than 2 pickles a week. Julia drives Edward to the clinic on Friday."
    LONGER = SHORT + " Kuba noted a detail." * 9          # 54 words: fits a budget of 60 and fills it

    def run_replies(self, replies, budget=60):
        replies, seen = iter(replies), []

        def reply(messages, kwargs):
            seen.append(messages[-1]["content"])
            return next(replies)
        return consolidate(self.memory(), budget, FakeClient(default=reply)), seen

    def test_overlong_prose_is_retried_with_less_input(self):
        res, seen = self.run_replies(["word " * 400, self.LONGER])
        self.assertEqual((res.style, len(seen)), ("prose", 2))
        self.assertLess(len(seen[1].split()), len(seen[0].split()))        # the model gets less to say
        self.assertEqual((res.text, res.appended), (self.LONGER, []))
        self.assertLessEqual(res.tokens, 60)

    def test_short_prose_is_retried_with_more_input(self):
        res, seen = self.run_replies([self.SHORT, self.LONGER])
        self.assertEqual((res.style, len(seen)), ("prose", 2))
        self.assertGreater(len(seen[1].split()), len(seen[0].split()))     # the model gets more to say
        self.assertEqual(res.text, self.LONGER)

    def test_a_retry_that_overshoots_keeps_the_earlier_rewrite_that_fits(self):
        res, seen = self.run_replies([self.SHORT, "word " * 400, "word " * 400])
        self.assertEqual((res.style, res.text), ("prose", self.SHORT))     # SHORT fits, the retries do not
        self.assertLessEqual(len(seen), 3)

    def test_passes_are_capped(self):
        client = FakeClient(default="word " * 400)
        res = consolidate(self.memory(), 60, client, max_passes=2)
        self.assertEqual((res.style, res.reason, len(client.calls)), ("memory", "rewrite too long", 2))

    def test_small_memory_needs_no_rewrite(self):
        client = FakeClient(default="unused")
        res = consolidate(self.memory(), 5000, client)
        self.assertEqual(res.style, "memory")
        self.assertEqual(client.calls, [])


class RecallTests(unittest.TestCase):
    """recall: a question-aware section after the cache-friendly prefix, in the room the window has left."""

    def filled(self, **kw):
        h = hybrid(FakeClient(default=echo), **kw)
        for i in range(40):
            h.add_turn(*chat(i))
        return h

    def test_off_by_default(self):
        h = self.filled()
        self.assertIsNone(h.recall_mode)
        self.assertEqual(h.recall("What about item2?"), "")
        msgs = h.messages(new_message="What about item2?")
        self.assertEqual(msgs[-1], {"role": "user", "content": "What about item2?"})
        self.assertNotEqual(msgs[-2]["role"], "system")

    def test_memory_mode_brings_back_an_item_the_block_left_out(self):
        h = self.filled(recall="memory")
        self.assertNotRegex(h.memory_block, r"\bitem2\b")                 # the frozen block dropped it
        text = h.recall("What did we say about item2?")
        self.assertTrue(text.startswith(RECALL_HEADER))
        self.assertRegex(text, r"Message 2 talks about item2\b")
        self.assertNotIn("[turn", text)                                     # items only, no excerpts
        self.assertEqual(h.recall("zebra crossing"), "")                    # nothing matches

    def test_turns_mode_brings_back_an_excerpt_of_a_moved_turn(self):
        h = self.filled(recall="turns")
        text = h.recall("What did we say about item2?")
        self.assertRegex(text, r"\[turn 3, user\] Message 2 talks about item2 and keeps going")
        self.assertEqual(h.recall("zebra crossing"), "")

    def test_both_puts_items_first_then_excerpts(self):
        for mode in ("both", True):
            h = self.filled(recall=mode)
            self.assertEqual(h.recall_mode, "both")
            text = h.recall("What did we say about item2?")
            self.assertRegex(text, r"Message 2 talks about item2\b")
            self.assertIn("[turn 3, user]", text)
            self.assertLess(text.index("Message 2 talks"), text.index("[turn 3, user]"))

    def test_best_match_first_and_only_current_items(self):
        from helpers import P
        h = self.filled(recall="memory")
        free = h.window_tokens - h.history_tokens()
        n = max(4, int(free * 0.5))                                         # room for one of the two only
        rule = P("c9", 50, "constraint", "Backend rule: " + "always " * n + "log requests.", entity="backend")
        fact = P("f9", 51, "entity", "Backend database is PostgreSQL 16 " + "really " * n, entity="backend")
        old = P("f8", 49, "entity", "Backend database was MySQL 5 earlier", entity="backend")
        old.status = "superseded"
        h.memory.add_patches([rule, fact, old])
        text = h.recall("Which database does the backend use?")
        self.assertIn("PostgreSQL 16", text)                                # shares two words: it wins
        self.assertNotIn("log requests", text)                              # a constraint sharing one word
        self.assertNotIn("MySQL", text)                                     # replaced: never recalled

    def test_it_fits_in_the_window(self):
        for mode in RECALL_MODES:
            h = hybrid(FakeClient(default=echo), recall=mode)
            for i in range(40):
                h.add_turn(*chat(i))
                for q in ("item2 item4 item6 item8", "Message talks keeps going filler words"):
                    extra = h.recall(q)
                    if extra:
                        self.assertLessEqual(h.history_tokens() + word_counter(extra) + 4, 200)

    def test_recall_tokens_keep_room_free(self):
        h = hybrid(FakeClient(default=echo), recall="memory", recall_tokens=40)
        for i in range(40):
            h.add_turn(*chat(i))
            self.assertLessEqual(h.history_tokens(), 200 - 40)
        self.assertGreater(word_counter(h.recall("item2 item4")), 0)

    def test_goes_last_so_the_prefix_stays_the_same(self):
        h = self.filled(recall="both")
        plain = h.messages(system="S")
        msgs = h.messages(system="S", new_message="Tell me about item2")
        self.assertEqual(msgs[:len(plain)], plain)
        self.assertEqual(msgs[-2]["role"], "system")
        self.assertTrue(msgs[-2]["content"].startswith(RECALL_HEADER))
        self.assertEqual(msgs[-1], {"role": "user", "content": "Tell me about item2"})
        text = h.as_text(query="Tell me about item2")
        self.assertTrue(text.startswith(h.as_text() + "\n" + RECALL_HEADER))

    def test_settings_are_checked(self):
        with self.assertRaises(ValueError):
            hybrid(FakeClient(), recall="everything")
        with self.assertRaises(ValueError):
            hybrid(FakeClient(), recall="memory", recall_tokens=60)         # 80 + 60 + 60 is not < 200
        with self.assertRaises(ValueError):
            hybrid(FakeClient(), recall="memory", recall_tokens=-1)
        with self.assertRaises(ValueError):
            hybrid(FakeClient(), recall_tokens=10)                          # room for a recall that is off
        self.assertIsNone(hybrid(FakeClient(), recall="off").recall_mode)

    def test_survives_save_and_load(self):
        h = self.filled(recall="both")
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "h.json")
            h.save(path)
            again = hybrid(FakeClient(), recall="both")
            again.load(path)
        self.assertEqual(again.recall("item2"), h.recall("item2"))
        self.assertEqual(again.messages(new_message="item2"), h.messages(new_message="item2"))

    def test_excerpts_are_cut_between_sentences(self):
        text = "One two three four. " * 12 + "word " * 60
        pieces = _pieces(text, word_counter, 20)
        self.assertTrue(all(word_counter(x) <= 20 for x in pieces))
        self.assertEqual(" ".join(pieces).split(), text.split())            # nothing lost or added
        self.assertTrue(pieces[0].endswith("four."))


if __name__ == "__main__":
    unittest.main()
