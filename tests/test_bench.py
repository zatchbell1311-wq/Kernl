"""Offline tests for the memory comparison benchmark (bench/compare.py): no network."""
import json
import os
import re
import sys
import tempfile
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "bench"))
sys.path.insert(0, os.path.join(ROOT, "tests"))
import helpers  # noqa: E402,F401  (keeps real keys files out of the tests)

import compare  # noqa: E402
from long_chats import SCENARIOS  # noqa: E402
from long_chats_heldout import SCENARIOS as HELDOUT  # noqa: E402

from dspm import (ChatResult, JSONGenerationError, RateLimitError, RequestTooLargeError,  # noqa: E402
                  count_tokens)


class FakeLLM:
    """Extraction: one item per user turn (its first sentence).  Summary: keeps the newest turn.
    Answers: 'unknown' for questions, '{}' for MultiWOZ slot JSON."""

    provider, model = "fake", "fake-1"
    supports_json_mode = True

    def __init__(self):
        self.calls = 0

    def complete(self, messages, **kw):
        self.calls += 1
        system, user = messages[0]["content"], messages[-1]["content"]
        if system.startswith("You extract durable memory") and "NEW TURNS" in user:      # batched prompt
            items = []
            for m in re.finditer(r"^\[turn (\d+)\] ([^:]+): (.*)$", user.split("NEW TURNS", 1)[1], re.M):
                if m.group(2) == "user":
                    first = re.split(r"(?<=[.!?])\s", m.group(3).strip())[0][:200]
                    items.append({"turn": int(m.group(1)), "type": "constraint", "payload": first, "entity": "topic",
                                  "attribute": first[:30], "value": first[:30], "polarity": "must"})
            body = json.dumps({"items": items})
        elif system.startswith("You extract durable memory"):
            header, turn = user.split("CURRENT TURN", 1)[1].split("\n", 1)
            items = []
            if "speaker: user" in header:
                first = re.split(r"(?<=[.!?])\s", turn.strip())[0][:200]
                items.append({"type": "constraint", "payload": first, "entity": "topic", "attribute": first[:30],
                              "value": first[:30], "polarity": "must", "supersedes": [], "dependencies": []})
            body = json.dumps({"items": items})
        elif system.startswith("You maintain the long-term memory") and "NEXT TURNS" in user:
            body = user.split("NEXT TURNS:", 1)[1][:240]
        elif system.startswith("You maintain the long-term memory"):
            body = user.split("NEWEST TURN", 1)[1].split("\n", 1)[1][:300]
        elif "JSON" in user:
            body = "{}"
        else:
            body = "unknown"
        return ChatResult(content=body, usage={"prompt_tokens": 10, "completion_tokens": 5}, finish_reason="stop")

    async def acomplete(self, messages, **kw):
        return self.complete(messages, **kw)


class JudgeTests(unittest.TestCase):
    probe = {"accept": [["postgresql", "postgres"], ["16"]], "reject": ["15"]}

    def test_verdicts(self):
        self.assertEqual(compare.judge_probe("PostgreSQL 16", self.probe), "correct")
        self.assertEqual(compare.judge_probe("PostgreSQL 16 (previously 15)", self.probe), "correct")
        self.assertEqual(compare.judge_probe("PostgreSQL 15", self.probe), "stale")
        self.assertEqual(compare.judge_probe("unknown", self.probe), "unknown")
        self.assertEqual(compare.judge_probe("Not mentioned in memory.", self.probe), "unknown")
        self.assertEqual(compare.judge_probe("MySQL", self.probe), "wrong")

    def test_whole_words_and_yes_no(self):
        yn = {"accept": [["no"]], "reject": ["yes"]}
        self.assertEqual(compare.judge_probe("No.", yn), "correct")
        self.assertEqual(compare.judge_probe("Yes", yn), "stale")
        self.assertEqual(compare.judge_probe("unknown", yn), "unknown")
        self.assertEqual(compare.judge_probe("Not specified", yn), "unknown")
        self.assertEqual(compare.judge_probe("161", {"accept": [["16"]]}), "wrong")
        self.assertEqual(compare.judge_probe("May 12–19", {"accept": [["12"], ["19"]]}), "correct")

    def test_every_answer_key_occurs_in_its_conversation(self):
        for sc in SCENARIOS + HELDOUT:
            text = compare._norm_answer(" ".join(t for _, t in sc["turns"]))
            for p in sc["probes"]:
                for group in p["accept"]:
                    self.assertTrue(any(compare.mentions(text, a) for a in group), (sc["id"], p["q"], group))


class MultiwozScoringTests(unittest.TestCase):
    def test_value_normalisation(self):
        self.assertTrue(compare.values_match("7pm", ["19:00"]))
        self.assertTrue(compare.values_match("19:15", ["19:15"]))
        self.assertTrue(compare.values_match("moderately priced", ["moderate"]))
        self.assertTrue(compare.values_match("The Gonville Hotel", ["gonville hotel"]))
        self.assertTrue(compare.values_match("4 stars", ["4"]))
        self.assertTrue(compare.values_match("three", ["3"]))
        self.assertTrue(compare.values_match("city centre", ["centre"]))
        self.assertTrue(compare.values_match("free", ["yes"]))
        self.assertFalse(compare.values_match("north", ["east"]))
        self.assertFalse(compare.values_match("", ["east"]))

    def test_score(self):
        final = {"hotel-area": ["east"], "hotel-stars": ["4"]}
        stale = {"hotel-area": ["north"]}
        s = compare.score_mwoz({"hotel-area": "east", "hotel.stars": "4"}, final, stale)
        self.assertTrue(s["joint"])
        self.assertEqual((s["correct"], s["stale_given"]), (2, 0))
        s = compare.score_mwoz({"hotel-area": "north", "hotel-stars": "4", "hotel-parking": "yes"}, final, stale)
        self.assertFalse(s["joint"])
        self.assertEqual((s["correct"], s["stale_given"], s["extra"]), (1, 1, 1))
        s = compare.score_mwoz({"hotel-area": "east", "hotel-stars": "4", "hotel-parking": "dontcare"},
                               final, stale)
        self.assertTrue(s["joint"])

    def test_parse_json_object(self):
        self.assertEqual(compare.parse_json_object('```json\n{"a": "b"}\n```'), {"a": "b"})
        self.assertEqual(compare.parse_json_object('Here: {"a": 1} done'), {"a": 1})
        self.assertEqual(compare.parse_json_object("nope"), {})


class SystemTests(unittest.TestCase):
    def test_clip_tokens(self):
        text = " ".join(f"word{i}" for i in range(500))
        self.assertLessEqual(count_tokens(compare.clip_tokens(text, 50)), 50)
        self.assertTrue(compare.clip_tokens(text, 50, keep="tail").endswith("word499"))
        self.assertEqual(compare.clip_tokens("short", 50), "short")

    def test_topk_retrieves_and_respects_budget(self):
        sc = SCENARIOS[0]
        s = compare.TopKSystem(300)
        s.ingest(sc["turns"])
        ctx = s.context("What is the staging URL?")
        self.assertIn("staging.ledgerly.dev", ctx)
        self.assertLessEqual(count_tokens(ctx), 300)
        self.assertGreater(s.last_k, 1)
        turns = [int(m) for m in re.findall(r"\[turn (\d+),", ctx)]
        self.assertEqual(turns, sorted(turns))            # shown in conversation order

    def test_recent_window_budget(self):
        s = compare.RecentSystem(200)
        s.ingest(SCENARIOS[1]["turns"])
        ctx = s.context("")
        self.assertLessEqual(count_tokens(ctx), 200)
        self.assertIn("draft a rough day-by-day outline", ctx.lower() + s.lines[-2].lower())

    def test_llm_systems_respect_budget(self):
        llm = FakeLLM()
        with mock.patch.object(compare, "DSPM_BATCH", 1):
            for name in ("dspm", "summary"):
                s = compare.build_system(name, 120, llm)
                s.ingest(SCENARIOS[0]["turns"][:30])
                self.assertLessEqual(count_tokens(s.context("database")), 120, name)
                self.assertEqual(s.cost()["llm_calls"], 30, name)
                self.assertEqual(s.cost()["failed_turns"], 0, name)

    def test_batched_dspm_uses_fewer_calls(self):
        s = compare.build_system("dspm", 300, FakeLLM())
        s.ingest(SCENARIOS[0]["turns"][:30])
        self.assertEqual(s.cost()["llm_calls"], 4)                    # 30 turns, 8 per call
        self.assertEqual(s.cost()["failed_turns"], 0)
        self.assertLessEqual(count_tokens(s.context("database")), 300)

    def test_window_systems_stay_within_the_window_and_keep_recent_turns(self):
        turns = SCENARIOS[0]["turns"]
        for name in compare.WINDOW_SYSTEMS:
            s = compare.build_system(name, 400, FakeLLM())
            s.ingest(turns)
            ctx = s.context("What is the staging URL?")
            self.assertLessEqual(count_tokens(ctx), 400 + 40, name)    # the window, header included
            self.assertIn(f"{turns[-1][0]}: {turns[-1][1]}", ctx, name)  # newest turn word for word
            self.assertGreater(s.cost().get("checkpoints", 1), 0, name)

    def test_topk_fill_uses_the_room_topk_tail_leaves(self):
        turns, q = SCENARIOS[0]["turns"], "What is the staging URL?"
        tail, fill = (compare.build_system(n, 400, FakeLLM()) for n in ("topk_tail", "topk_fill"))
        tail.ingest(turns)
        fill.ingest(turns)
        self.assertGreater(count_tokens(fill.context(q)), count_tokens(tail.context(q)))
        self.assertLessEqual(count_tokens(fill.context(q)), 400)

    def test_hybrid_recall_stays_within_the_window(self):
        saved = compare.HYBRID_RECALL
        compare.HYBRID_RECALL = "both"
        try:
            s = compare.build_system("hybrid", 400, FakeLLM())
            s.ingest(SCENARIOS[0]["turns"])
            self.assertEqual(s.hist.recall_mode, "both")
            for probe in SCENARIOS[0]["probes"]:
                self.assertLessEqual(count_tokens(s.context(probe["q"])), 400, probe["q"])
        finally:
            compare.HYBRID_RECALL = saved

    def test_compact_hook_adds_the_hook_block_to_the_compacted_context(self):
        llm = FakeLLM()
        s = compare.build_system("compact_hook", 400, llm)
        plain = compare.build_system("compact", 400, FakeLLM())
        turns = SCENARIOS[0]["turns"]
        s.ingest(turns)
        plain.ingest(turns)
        q = "Which database does the project use?"
        ctx = s.context(q)
        self.assertTrue(ctx.startswith(plain.context(q)))                  # Claude Code's own context first
        block = ctx[len(plain.context(q)):]
        self.assertIn("<dspm-memory>", block)
        self.assertLessEqual(count_tokens(block), 600 + 150)               # the hook's budget + its header
        self.assertLess(len(s.pending), s.hook.min_pending + 2)            # extracted along the way
        self.assertGreater(s.mem.stats["llm_calls"], 0)
        self.assertGreater(s.cost()["llm_calls"], s.mem.stats["llm_calls"])   # summary calls counted too

    def test_compact_hook_recall_quotes_only_compacted_turns(self):
        s = compare.build_system("compact_hook_recall", 400, FakeLLM())
        hook_only = compare.build_system("compact_hook", 400, FakeLLM())
        turns = SCENARIOS[0]["turns"]
        s.ingest(turns)
        hook_only.ingest(turns)
        self.assertGreater(s.cut, 0)
        early = turns[0][1]
        q = "What did I say at the start about " + " ".join(early.split()[:12]) + "?"
        ctx = s.context(q)
        self.assertTrue(ctx.startswith(hook_only.context(q)))                # the hook block first
        self.assertIn(compare.EXCERPT_HEADER, ctx)
        quoted = ctx.split(compare.EXCERPT_HEADER, 1)[1]
        recent = {t for _, t in turns[s.cut:]}
        self.assertFalse(any(t[:60] in quoted for t in recent if len(t) > 60))   # still in the window: not quoted
        self.assertLessEqual(count_tokens(quoted), s.hook.deep_budget + 50)

    def test_compact_hook_extracts_waiting_turns_before_a_compaction(self):
        s = compare.build_system("compact_hook", 400, FakeLLM())
        seen = []
        original = s._extract

        def spy():
            seen.append(len(s.pending))
            original()
        s._extract = spy
        s.ingest(SCENARIOS[0]["turns"][:40])
        self.assertGreater(s.checkpoints, 0)
        self.assertTrue(any(0 < n < s.hook.min_pending for n in seen))     # a PreCompact flush of a few turns

    def test_heldout_set_is_selected_by_flag(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(compare, "make_client", return_value=FakeLLM()):
            code = compare.main(["--keys-file", os.devnull, "--dataset", "long", "--long-set", "heldout", "--systems", "recent",
                                 "--no-cache", "--out-dir", tmp, "--name", "h"])
            self.assertEqual(code, 0)
            with open(os.path.join(tmp, "h.json"), encoding="utf-8") as fh:
                rep = json.load(fh)
        self.assertEqual(rep["long_set"], "heldout")
        self.assertEqual([r["id"] for r in rep["long"]["results"]], [HELDOUT[0]["id"]])

    def test_window_systems_are_the_full_history_while_it_fits(self):
        turns = SCENARIOS[0]["turns"][:6]
        full = compare.build_system("full", 100000, FakeLLM())
        full.ingest(turns)
        for name in compare.WINDOW_SYSTEMS:
            llm = FakeLLM()
            s = compare.build_system(name, 100000, llm)
            s.ingest(turns)
            self.assertEqual(s.context("anything"), full.context("anything"), name)
            self.assertEqual(llm.calls, 0, name)


class CacheTests(unittest.TestCase):
    def test_cache_and_abort(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "c.jsonl")
            llm = FakeLLM()
            c = compare.CachedClient(llm, path)
            msgs = [{"role": "system", "content": "x"}, {"role": "user", "content": "q"}]
            c.complete(msgs, temperature=0.0, max_tokens=10)
            c2 = compare.CachedClient(llm, path)
            r = c2.complete(msgs, temperature=0.0, max_tokens=10)
            self.assertEqual((llm.calls, c2.hits, r.content), (1, 1, "unknown"))
            self.assertEqual(r.usage["prompt_tokens"], 10)

            class Quota(FakeLLM):
                def complete(self, messages, **kw):
                    raise RateLimitError("daily quota")
            c3 = compare.CachedClient(Quota(), path)
            with self.assertRaises(compare.Abort):
                c3.complete([{"role": "user", "content": "new"}])
            self.assertIsNotNone(c3.aborted)
            self.assertEqual(c3.complete(msgs, temperature=0.0, max_tokens=10).content, "unknown")  # cache still ok


class RecordedErrorTests(unittest.TestCase):
    MSGS = [{"role": "system", "content": "x"}, {"role": "user", "content": "q"}]

    def test_recoverable_errors_are_cached_and_replayed(self):
        class Validator(FakeLLM):
            def complete(self, messages, **kw):
                self.calls += 1
                raise JSONGenerationError("json_validate_failed", 400, "bad json",
                                          failed_generation='{"items": [')
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "c.jsonl")
            llm = Validator()
            with self.assertRaises(JSONGenerationError):
                compare.CachedClient(llm, path).complete(self.MSGS, json_mode=True)
            replay = compare.CachedClient(llm, path)
            with self.assertRaises(JSONGenerationError) as ctx:
                replay.complete(self.MSGS, json_mode=True)
            self.assertEqual(ctx.exception.failed_generation, '{"items": [')
            self.assertEqual((llm.calls, replay.hits), (1, 1))

    def test_request_too_large_does_not_stop_the_run(self):
        class TooLarge(FakeLLM):
            def complete(self, messages, **kw):
                raise RequestTooLargeError("request too large (HTTP 413)", 413, "")
        c = compare.CachedClient(TooLarge(), None)
        with self.assertRaises(RequestTooLargeError):
            c.complete(self.MSGS)
        self.assertIsNone(c.aborted)

    def test_dspm_replays_exactly_after_a_json_validation_error(self):
        class FlakyJSON(FakeLLM):
            """The 3rd extraction request fails JSON validation; DSPM retries without JSON mode."""
            def complete(self, messages, **kw):
                if messages[0]["content"].startswith("You extract") and kw.get("json_mode"):
                    self.calls += 1
                    if self.calls == 3:
                        raise JSONGenerationError("json_validate_failed", 400, "", failed_generation="oops")
                return super().complete(messages, **kw)
        turns = SCENARIOS[0]["turns"][:8]
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "c.jsonl")
            live = compare.DSPMSystem(500, compare.CachedClient(FlakyJSON(), path))
            live.ingest(turns)

            class Offline(FakeLLM):
                def complete(self, messages, **kw):
                    raise AssertionError("cache miss during replay")
            replay = compare.DSPMSystem(500, compare.CachedClient(Offline(), path))
            replay.ingest(turns)
            self.assertEqual(replay.context("database"), live.context("database"))


class PartialResultTests(unittest.TestCase):
    def test_finished_chat_is_kept_when_the_quota_runs_out(self):
        class Quota(FakeLLM):
            def complete(self, messages, **kw):
                if self.calls >= 300:            # enough for the first chat (280 calls), not the second
                    raise RateLimitError("daily quota", daily=True)
                return super().complete(messages, **kw)
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(compare, "make_client", return_value=Quota()):
            code = compare.main(["--keys-file", os.devnull, "--dataset", "long", "--out-dir", tmp, "--name", "p",
                                 "--no-cache"])
            with open(os.path.join(tmp, "p.json"), encoding="utf-8") as fh:
                rep = json.load(fh)
            with open(os.path.join(tmp, "p.md"), encoding="utf-8") as fh:
                md = fh.read()
        self.assertEqual(code, 2)
        self.assertTrue(rep["long"]["partial"])
        self.assertEqual([r["id"] for r in rep["long"]["results"]], [SCENARIOS[0]["id"]])
        self.assertIn("PARTIAL: 1 of 2 chats finished", md)
        self.assertIn("daily quota", rep["stopped"])


class AnswerQualityTests(unittest.TestCase):
    """bench/answer_quality.py end to end with a scripted model (no network)."""

    def test_runs_scores_and_quotes_only_compacted_turns(self):
        import answer_quality as aq
        d = tempfile.mkdtemp(prefix="dspm-aq-")
        tr = os.path.join(d, "sess1.jsonl")
        rows = [{"type": "user", "message": {"role": "user", "content": "Marta tested DSPM on Qwen 3 14B with Ollama."}},
                {"type": "assistant", "message": {"role": "assistant", "content": [{"type": "text", "text": "Noted."}]}},
                {"type": "user", "isCompactSummary": True, "message": {"role": "user", "content": "We built DSPM."}},
                {"type": "user", "message": {"role": "user", "content": "Qwen is a later topic."}}]
        with open(tr, "w", encoding="utf-8") as fh:
            fh.write("\n".join(json.dumps(r) for r in rows) + "\n")
        qs = os.path.join(d, "q.json")
        with open(qs, "w", encoding="utf-8") as fh:
            json.dump([{"id": "q1", "kind": "detail", "q": "Which model did Marta use, what did we discuss?",
                        "points": ["Qwen 3 14B", "Ollama"]}], fh)
        seen = []

        def reply(messages, **kw):
            text = messages[-1]["content"]
            if "Key points:" in text:
                ok = "Qwen 3 14B" in text.split("Answer to grade:")[-1]
                return ChatResult(content=json.dumps({"points": [{"n": 1, "verdict": "yes" if ok else "no"},
                                                                {"n": 2, "verdict": "no"}], "wrong_claims": 0}))
            if "User's question" in text:
                seen.append(text)
                return ChatResult(content="Qwen 3 14B" if "Qwen 3 14B" in text else "I don't know.")
            return ChatResult(content='{"items": []}')

        fake = mock.Mock()
        fake.complete.side_effect = reply
        fake.provider, fake.model, fake.supports_json_mode = "fake", "fake", True
        with mock.patch.object(aq, "make_client", return_value=fake), \
                mock.patch("sys.stdout", new_callable=lambda: __import__("io").StringIO()):
            code = aq.main(["--transcript", tr, "--questions", qs, "--out", os.path.join(d, "out"),
                            "--provider", "fake", "--keys-file", os.devnull])
        self.assertEqual(code, 0)
        with open(os.path.join(d, "out", "answer-quality.json"), encoding="utf-8") as fh:
            res = json.load(fh)
        scores = {k: v["score"] for k, v in res["systems"].items()}
        self.assertEqual(scores["summary"], 0.0)          # the summary does not have the model
        self.assertEqual(scores["hook_recall"], 0.5)      # the quoted, compacted turn does
        recall_prompt = [t for t in seen if "Excerpts of earlier conversation" in t][0]
        self.assertIn("Qwen 3 14B with Ollama", recall_prompt)
        self.assertNotIn("Qwen is a later topic", recall_prompt)   # still in context: not quoted


class KeysFileTests(unittest.TestCase):
    def test_keys_file_feeds_rotation_and_replaces_old_env(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {"GROQ_API_KEY_9": "old"}):
            path = os.path.join(tmp, "keys.txt")
            with open(path, "w", encoding="utf-8") as fh:
                fh.write("# comment line\nkey-a\n\n  key-b  \nkey-c\n")
            self.assertEqual(compare.load_keys_file(path), 3)
            self.assertEqual([os.environ.get(n) for n in ("GROQ_API_KEY", "GROQ_API_KEY_2", "GROQ_API_KEY_3")],
                             ["key-a", "key-b", "key-c"])
            self.assertNotIn("GROQ_API_KEY_9", os.environ)

    def test_missing_or_empty_file_changes_nothing(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {"GROQ_API_KEY": "keep"}):
            self.assertEqual(compare.load_keys_file(os.path.join(tmp, "none.txt")), 0)
            empty = os.path.join(tmp, "empty.txt")
            open(empty, "w").close()
            self.assertEqual(compare.load_keys_file(empty), 0)
            self.assertEqual(os.environ["GROQ_API_KEY"], "keep")

    def test_at_most_ten_keys(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {}):
            path = os.path.join(tmp, "keys.txt")
            with open(path, "w", encoding="utf-8") as fh:
                fh.write("\n".join(f"key-{i}" for i in range(12)))
            self.assertEqual(compare.load_keys_file(path), 10)
            self.assertNotIn("GROQ_API_KEY_11", os.environ)


class EndToEndTests(unittest.TestCase):
    def test_run_both_datasets(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(compare, "make_client",
                                                                     return_value=FakeLLM()):
            code = compare.main(["--keys-file", os.devnull, "--dataset", "all", "-n", "2", "--out-dir", tmp, "--name", "t",
                                 "--systems", "dspm,summary,topk,recent,full", "--workers", "2",
                                 "--dspm-batch", "1"])
            self.assertEqual(code, 0)
            with open(os.path.join(tmp, "t.json"), encoding="utf-8") as fh:
                rep = json.load(fh)
            with open(os.path.join(tmp, "t.md"), encoding="utf-8") as fh:
                md = fh.read()
        self.assertEqual(len(rep["long"]["results"]), len(SCENARIOS))
        self.assertEqual(len(rep["multiwoz"]["results"]), 2)
        for label in ("DSPM", "LLM summary", "Top-K (BM25)", "Recent window", "Full history"):
            self.assertIn(label, md)
        dspm_cost = rep["long"]["summary"]["dspm"]
        self.assertEqual(dspm_cost["ingest_calls"], sum(len(s["turns"]) for s in SCENARIOS))
        self.assertEqual(rep["long"]["summary"]["topk"]["ingest_calls"], 0)

    def test_max_new_calls_stops_cleanly(self):
        llm = FakeLLM()
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(compare, "make_client", return_value=llm):
            code = compare.main(["--keys-file", os.devnull, "--dataset", "multiwoz", "-n", "3", "--out-dir", tmp, "--name", "m",
                                 "--max-new-calls", "20", "--workers", "1"])
            self.assertEqual(code, 2)
            self.assertLessEqual(llm.calls, 20)
            # a second run with a higher limit reuses the cached replies
            before = llm.calls
            code = compare.main(["--keys-file", os.devnull, "--dataset", "multiwoz", "-n", "1", "--out-dir", tmp, "--name", "m2"])
            self.assertEqual(code, 0)
            self.assertLess(llm.calls - before, 40)

    def test_empty_summary_reply_counts_as_failure(self):
        class Empty(FakeLLM):
            def complete(self, messages, **kw):
                return ChatResult(content="", usage={}, finish_reason="length")
        s = compare.SummarySystem(100, Empty())
        s.ingest([("user", "budget is 100 euros"), ("assistant", "noted")])
        self.assertEqual((s.failed_turns, s.summary), (2, ""))

    def test_abort_keeps_partial_results(self):
        class Quota(FakeLLM):
            def complete(self, messages, **kw):
                raise RateLimitError("daily quota")
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(compare, "make_client", return_value=Quota()):
            code = compare.main(["--keys-file", os.devnull, "--dataset", "long", "--out-dir", tmp, "--name", "q", "--no-cache"])
            self.assertEqual(code, 2)
            self.assertTrue(os.path.exists(os.path.join(tmp, "q.md")))


if __name__ == "__main__":
    unittest.main()
