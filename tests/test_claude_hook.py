"""The Claude Code hook (dspm/claude_hook.py): transcript parsing, injection, extraction worker."""
import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

import helpers  # noqa: F401  (sys.path, quiet logs)
from helpers import FakeClient, MockServer, chat_body, items_json
from dspm import claude_hook as hook

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def user(text, **kw):
    return {"type": "user", "uuid": kw.pop("uuid", "u"), "isSidechain": False,
            "message": {"role": "user", "content": [{"type": "text", "text": text}]}, **kw}


def tool_result(text="ok"):
    return {"type": "user", "message": {"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "t1", "content": text}]}}


def asst(*blocks, **kw):
    content = []
    for b in blocks:
        content.append(b if isinstance(b, dict) else {"type": "text", "text": b})
    return {"type": "assistant", "isSidechain": False, "message": {"role": "assistant", "content": content}, **kw}


FAKE_KEY = "gsk_" + "Ab3dEf6hIj9kLm2nOp5qRs8tUv1wXy4zAb7cDe0fGh3iJk6lMn9oPq"   # made up, key-shaped
THINK = {"type": "thinking", "thinking": "secret plan"}
TOOL = {"type": "tool_use", "id": "t1", "name": "Bash", "input": {"command": "ls"}}

REFUND = {"type": "constraint", "payload": "Refunds must be processed within 14 days.",
          "entity": "refund", "attribute": "deadline", "value": "14 days"}
REFUND30 = {"type": "constraint", "payload": "Refunds must be processed within 30 days.",
            "entity": "refund", "attribute": "deadline", "value": "30 days", "supersedes": ["p0_0"]}
DB = {"type": "decision", "payload": "The project uses PostgreSQL 16.", "entity": "database",
      "attribute": "engine", "value": "PostgreSQL 16"}


class HookTestCase(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="dspm-hook-")
        self.home = os.path.join(self.dir, "home")
        self.cwd = os.path.join(self.dir, "project")
        os.makedirs(self.cwd)
        self.transcript = os.path.join(self.dir, "session.jsonl")
        # one extraction call per turn and per Stop, as these tests script replies by turn
        self.cfg = hook.Config(home=self.home, background=False, min_pending=1, batch_turns=1)

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def write(self, *entries, mode="a"):
        with open(self.transcript, mode, encoding="utf-8", newline="\n") as fh:
            for e in entries:
                fh.write(json.dumps(e) + "\n")

    def paths(self):
        return hook.Paths.of(self.cfg, hook.scope_id(self.cfg, self.cwd, "s1"))

    def log_rows(self):
        with open(self.paths().log, encoding="utf-8") as fh:
            return [json.loads(line) for line in fh]


class TranscriptTests(HookTestCase):
    def test_turns_are_grouped_and_noise_skipped(self):
        self.write(
            {"type": "file-history-snapshot"},
            user("Refunds within 14 days.\n<system-reminder>ignore me</system-reminder>"),
            asst(THINK), asst(TOOL), tool_result("file list"),
            asst("I checked the files."), asst(TOOL), tool_result(), asst("Done: refunds are 14 days."),
            {"type": "attachment", "attachment": {"type": "hook_additional_context",
                                                  "content": "<dspm-memory>[CON] x</dspm-memory>"}},
            user("<command-name>/model</command-name>"),
            user("meta stuff", isMeta=True),
            user("summary of everything", isCompactSummary=True),
            user("subagent prompt", isSidechain=True),
            user("<dspm-memory>[CON] old</dspm-memory>Use PostgreSQL 16."),
        )
        turns, end = hook.read_turns(self.transcript)
        self.assertEqual([(r, t) for r, t, _ in turns], [
            ("user", "Refunds within 14 days."),
            ("assistant", "I checked the files.\n\nDone: refunds are 14 days."),
            ("user", "Use PostgreSQL 16."),
        ])
        self.assertEqual(end, os.path.getsize(self.transcript))

    def test_string_content_and_partial_last_line(self):
        self.write({"type": "user", "message": {"role": "user", "content": "plain string prompt"}})
        with open(self.transcript, "a", encoding="utf-8") as fh:
            fh.write('{"type": "user", "message": {"role": "user", "content": "half wri')
        turns, end = hook.read_turns(self.transcript)
        self.assertEqual([t[1] for t in turns], ["plain string prompt"])
        self.assertLess(end, os.path.getsize(self.transcript))     # the partial line is read next time

    def test_byte_range(self):
        self.write(user("first"), asst("reply one"))
        mid = os.path.getsize(self.transcript)
        self.write(user("second"), asst("reply two"))
        turns, end = hook.read_turns(self.transcript, 0, mid)
        self.assertEqual([t[1] for t in turns], ["first", "reply one"])
        self.assertEqual(end, mid)
        turns, _ = hook.read_turns(self.transcript, mid)
        self.assertEqual([t[1] for t in turns], ["second", "reply two"])

    def test_api_keys_in_prompts_and_replies_are_redacted(self):
        self.write(user(f"My Groq key is {FAKE_KEY}. The database is PostgreSQL 16."),
                   asst(f"I put GROQ_API_KEY={FAKE_KEY} in .env and kept PostgreSQL 16."))
        turns, _ = hook.read_turns(self.transcript)
        self.assertEqual([(r, t) for r, t, _ in turns], [
            ("user", "My Groq key is [redacted secret]. The database is PostgreSQL 16."),
            ("assistant", "I put GROQ_API_KEY=[redacted secret] in .env and kept PostgreSQL 16."),
        ])


class WorkerTests(HookTestCase):
    def test_extracts_once_and_only_new_turns(self):
        self.write(user("Refunds must be processed within 14 days."), asst("Noted."))
        client = FakeClient({0: [items_json(REFUND)]})
        info = hook.run_worker(self.cfg, self.transcript, "s1", self.cwd, None, llm_client=client)
        self.assertNotIn("error", info)
        self.assertEqual(info["turns"], 2)
        self.assertEqual(info["new_patches"], 1)
        self.assertEqual(len(client.calls), 2)

        info = hook.run_worker(self.cfg, self.transcript, "s1", self.cwd, None, llm_client=client)
        self.assertEqual(info["turns"], 0)
        self.assertEqual(len(client.calls), 2)                   # nothing new: no LLM call

        self.write(user("Change of policy: refunds within 30 days."), asst("Updated."))
        client.script[2] = [items_json(REFUND30)]
        info = hook.run_worker(self.cfg, self.transcript, "s1", self.cwd, None, llm_client=client)
        self.assertEqual(info["turns"], 2)
        self.assertEqual(info["revisions"], 1)
        self.assertEqual(info["revision_events"][0]["type"], "superseded")
        ctx = hook.load_memory(self.cfg, self.paths()).get_context()
        self.assertIn("30 days", ctx)
        self.assertIn("(was 14 days)", ctx)

    def test_a_pasted_key_never_reaches_the_model_or_the_memory(self):
        key_item = {"type": "fact", "payload": "The user's Groq key is [redacted secret].",
                    "entity": "groq key", "attribute": "value", "value": "[redacted secret]"}
        self.write(user(f"Here is my key: {FAKE_KEY}"), asst("Thanks, I saved it."))
        client = FakeClient({0: [items_json(key_item)]})
        hook.run_worker(self.cfg, self.transcript, "s1", self.cwd, None, llm_client=client)
        sent = json.dumps([c["messages"] for c in client.calls])
        self.assertIn("[redacted secret]", sent)
        self.assertNotIn(FAKE_KEY[4:20], sent)
        with open(self.paths().memory, encoding="utf-8") as fh:
            self.assertNotIn(FAKE_KEY[4:20], fh.read())

    def test_recent_turns_survive_between_processes(self):
        self.write(user("Use PostgreSQL 16."), asst("Okay."))
        client = FakeClient()
        hook.run_worker(self.cfg, self.transcript, "s1", self.cwd, None, llm_client=client)
        self.write(user("Make it version 17 instead."))
        hook.run_worker(self.cfg, self.transcript, "s1", self.cwd, None, llm_client=client)
        prompt = client.calls[-1]["messages"][-1]["content"]
        self.assertIn("Use PostgreSQL 16.", prompt)              # "it" can be resolved

    def test_until_limits_the_run(self):
        self.write(user("first"), asst("one"))
        until = os.path.getsize(self.transcript)
        self.write(user("second"))
        client = FakeClient()
        info = hook.run_worker(self.cfg, self.transcript, "s1", self.cwd, until, llm_client=client)
        self.assertEqual(info["turns"], 2)
        info = hook.run_worker(self.cfg, self.transcript, "s1", self.cwd, None, llm_client=client)
        self.assertEqual(info["turns"], 1)

    def test_max_turns_defers_the_rest(self):
        self.write(*[user(f"fact number {i}") for i in range(5)])
        self.cfg.max_turns = 2
        client = FakeClient()
        info = hook.run_worker(self.cfg, self.transcript, "s1", self.cwd, None, llm_client=client)
        self.assertEqual((info["turns"], info.get("deferred")), (2, True))
        hook.run_worker(self.cfg, self.transcript, "s1", self.cwd, None, llm_client=client)
        hook.run_worker(self.cfg, self.transcript, "s1", self.cwd, None, llm_client=client)
        self.assertEqual(len(client.calls), 5)
        self.assertEqual(hook.load_memory(self.cfg, self.paths()).stats["turns"], 5)

    def test_user_only_mode(self):
        self.write(user("Use PostgreSQL 16."), asst("A long assistant reply."))
        self.cfg.extract_assistant = False
        client = FakeClient()
        info = hook.run_worker(self.cfg, self.transcript, "s1", self.cwd, None, llm_client=client)
        self.assertEqual(info["turns"], 1)

    def test_failed_turn_is_retried_next_run(self):
        from dspm import TransientBackendError
        self.write(user("Use PostgreSQL 16."))
        client = FakeClient({0: [TransientBackendError("down"), items_json(DB)]})
        info = hook.run_worker(self.cfg, self.transcript, "s1", self.cwd, None, llm_client=client)
        self.assertEqual(info["failed_turns"], 1)
        info = hook.run_worker(self.cfg, self.transcript, "s1", self.cwd, None, llm_client=client)
        self.assertEqual((info["retried"], info["failed_turns"], info["new_patches"]), (1, 0, 1))

    def test_missing_key_is_logged_not_raised_and_cursor_kept(self):
        self.write(user("Use PostgreSQL 16."))
        env = {k: v for k, v in os.environ.items()
               if k not in ("GROQ_API_KEY", "OPENROUTER_API_KEY", "OPENAI_API_KEY", "DSPM_PROVIDER")}
        with mock.patch.dict(os.environ, env, clear=True):
            info = hook.run_worker(self.cfg, self.transcript, "s1", self.cwd, None)
        self.assertIn("No API key", info["error"])
        cursors = hook._read_json(self.paths().cursor, {})
        key = os.path.normcase(os.path.abspath(self.transcript))
        self.assertNotIn(key, cursors)                             # turns are extracted once a key is set
        self.assertIn("archive|" + key, cursors)                   # but already searchable (no LLM needed)

    def test_corrupt_memory_is_moved_aside(self):
        os.makedirs(os.path.dirname(self.paths().memory), exist_ok=True)
        with open(self.paths().memory, "w") as fh:
            fh.write("{broken")
        self.write(user("Use PostgreSQL 16."))
        info = hook.run_worker(self.cfg, self.transcript, "s1", self.cwd, None,
                               llm_client=FakeClient({0: [items_json(DB)]}))
        self.assertNotIn("error", info)
        self.assertTrue(os.path.exists(info["corrupt_memory_moved_to"]))
        self.assertEqual(info["new_patches"], 1)


class InjectionTests(HookTestCase):
    def setUp(self):
        super().setUp()
        self.write(user("Refunds must be processed within 14 days."), user("Use PostgreSQL 16."))
        hook.run_worker(self.cfg, self.transcript, "s1", self.cwd, None,
                        llm_client=FakeClient({0: [items_json(REFUND)], 1: [items_json(DB)]}))
        self.payload = {"session_id": "s1", "cwd": self.cwd, "prompt": "what is the refund policy?"}

    def test_session_start_then_dedupe(self):
        block = hook.inject(self.cfg, self.payload, "session-start")
        self.assertTrue(block.startswith(hook.OPEN_TAG) and block.endswith(hook.CLOSE_TAG))
        self.assertIn("[CON] Refunds must be processed within 14 days.", block)
        self.assertIn("[DEC] The project uses PostgreSQL 16.", block)
        self.assertIsNone(hook.inject(self.cfg, self.payload, "prompt"))   # already in the chat

        hook.run_worker(self.cfg, self.transcript, "s1", self.cwd, None, llm_client=FakeClient())
        self.write(user("Change of policy: refunds within 30 days."))
        hook.run_worker(self.cfg, self.transcript, "s1", self.cwd, None,
                        llm_client=FakeClient({2: [items_json(REFUND30)]}))
        block = hook.inject(self.cfg, self.payload, "prompt")
        self.assertIn("30 days", block)
        self.assertNotIn("PostgreSQL", block)                     # unchanged line not repeated
        self.assertIn("1 line(s) shown earlier", block)

        block = hook.inject(self.cfg, self.payload, "session-start")     # new session / after compaction
        self.assertIn("PostgreSQL", block)

    def test_dedupe_off_and_inject_modes(self):
        self.cfg.dedupe = False
        self.assertIsNotNone(hook.inject(self.cfg, self.payload, "prompt"))
        self.assertIsNotNone(hook.inject(self.cfg, self.payload, "prompt"))
        self.cfg.inject = "session"
        self.assertIsNone(hook.inject(self.cfg, self.payload, "prompt"))
        self.assertIsNotNone(hook.inject(self.cfg, self.payload, "session-start"))
        self.cfg.inject = "off"
        self.assertIsNone(hook.inject(self.cfg, self.payload, "session-start"))

    def test_budget_is_respected(self):
        self.cfg.budget = 50
        self.cfg.dedupe = False
        block = hook.inject(self.cfg, self.payload, "prompt")
        body = block.split("\n", 2)[2].rsplit("\n", 1)[0]          # the memory lines only
        from dspm import count_tokens
        self.assertLessEqual(count_tokens(body), 50)

    def test_no_memory_means_no_output(self):
        other = dict(self.payload, cwd=os.path.join(self.dir, "elsewhere"))
        self.assertIsNone(hook.inject(self.cfg, other, "prompt"))

    def test_events_are_logged(self):
        hook.inject(self.cfg, self.payload, "session-start")
        rows = [r for r in self.log_rows() if r["event"] == "session-start"]
        self.assertEqual(rows[-1]["sent_lines"], 2)
        self.assertGreater(rows[-1]["sent_tokens"], 0)
        out = io.StringIO()
        text = hook.report(self.cfg, self.cwd, "s1", out=out)
        self.assertIn("active items        2", text)
        self.assertIn("Injection", text)
        self.assertIn("Extraction", text)


class EntryPointTests(HookTestCase):
    def run_main(self, args, payload, env=None):
        stdin = io.TextIOWrapper(io.BytesIO(json.dumps(payload).encode("utf-8")), encoding="utf-8")
        stdout = io.StringIO()
        base = {"DSPM_HOOK_HOME": self.home, "DSPM_HOOK_BACKGROUND": "0"}
        with mock.patch.dict(os.environ, {**base, **(env or {})}), \
                mock.patch.object(sys, "stdin", stdin), mock.patch.object(sys, "stdout", stdout):
            code = hook.main(args)
        return code, stdout.getvalue()

    def test_prompt_emits_hook_json(self):
        self.write(user("Use PostgreSQL 16."))
        hook.run_worker(self.cfg, self.transcript, "s1", self.cwd, None,
                        llm_client=FakeClient({0: [items_json(DB)]}))
        code, out = self.run_main(["prompt"], {"session_id": "s1", "cwd": self.cwd, "prompt": "which db?",
                                               "hook_event_name": "UserPromptSubmit"})
        self.assertEqual(code, 0)
        data = json.loads(out)
        self.assertEqual(data["hookSpecificOutput"]["hookEventName"], "UserPromptSubmit")
        self.assertIn("PostgreSQL 16", data["hookSpecificOutput"]["additionalContext"])

    def test_bad_input_never_fails(self):
        for args in (["prompt"], ["session-start"], ["stop"]):
            stdin = io.TextIOWrapper(io.BytesIO(b"not json"), encoding="utf-8")
            with mock.patch.dict(os.environ, {"DSPM_HOOK_HOME": self.home}), \
                    mock.patch.object(sys, "stdin", stdin), mock.patch.object(sys, "stdout", io.StringIO()):
                self.assertEqual(hook.main(args), 0)

    def test_internal_error_is_logged_and_swallowed(self):
        with mock.patch.object(hook, "inject", side_effect=RuntimeError("boom")):
            code, out = self.run_main(["prompt"], {"session_id": "s1", "cwd": self.cwd, "prompt": "x"})
        self.assertEqual((code, out), (0, ""))
        self.assertIn("boom", self.log_rows()[-1]["error"])

    def test_config_file_and_env(self):
        os.makedirs(self.home, exist_ok=True)
        with open(os.path.join(self.home, "config.json"), "w") as fh:
            json.dump({"budget": 900, "scope": "global", "dedupe": False, "model": "m1"}, fh)
        cfg = hook.Config.load({"DSPM_HOOK_HOME": self.home, "DSPM_HOOK_BUDGET": "300"})
        self.assertEqual((cfg.budget, cfg.scope, cfg.dedupe, cfg.model), (300, "global", False, "m1"))
        self.assertEqual(hook.scope_id(cfg, self.cwd, "s1"), "global")

    def test_settings_snippet(self):
        snippet = hook.settings_snippet()
        for event in ("SessionStart", "UserPromptSubmit", "Stop", "PreCompact", "SessionEnd"):
            command = snippet["hooks"][event][0]["hooks"][0]["command"]
            self.assertTrue(any(m in command for m in hook.HOOK_MARKERS), command)
        self.assertIn("-m dspm.claude_hook session-start",
                      hook.settings_snippet('"py" -m dspm.claude_hook')["hooks"]["SessionStart"][0]["hooks"][0]["command"])


class LongTurnTests(HookTestCase):
    def test_a_long_message_is_split_into_parts_and_nothing_is_lost(self):
        paras = [f"Paragraph {i}: the code word for this part is MARK{i:03d}." + " filler" * 40 for i in range(120)]
        text = "\n\n".join(paras)
        parts = hook.split_long_turns([("user", text, 99), ("assistant", "short", 120)], 2000)
        self.assertEqual(parts[-1], ("assistant", "short", 120))
        long_parts = parts[:-1]
        self.assertGreater(len(long_parts), 10)
        self.assertTrue(all(len(t) <= 2000 and off == 99 for _, t, off in long_parts))
        self.assertTrue(long_parts[0][1].startswith(f"(part 1 of {len(long_parts)}) "))
        joined = " ".join(t for _, t, _ in long_parts)
        self.assertTrue(all(f"MARK{i:03d}" in joined for i in range(120)))

    def test_one_giant_paragraph_is_cut_between_words(self):
        parts = hook.split_long_turns([("user", "word " * 3000, 1)], 1000)
        self.assertTrue(all(len(t) <= 1000 for _, t, _ in parts))
        self.assertEqual(sum(t.count("word") for _, t, _ in parts), 3000)

    def test_the_worker_extracts_the_middle_of_a_pasted_chat(self):
        middle = "Marta said the extractor hard-codes max_tokens=2000 and fails on a 2k model."
        text = "\n\n".join(["Start of the paste." + " x" * 300] + ["filler " * 150] * 20 + [middle] +
                           ["filler " * 150] * 20 + ["End of the paste."])
        self.write(user(text), asst("Got it."))
        cfg = hook.Config(home=self.home, background=False, min_pending=1, batch_turns=8, max_turn_chars=4000)
        client = FakeClient()
        info = hook.run_worker(cfg, self.transcript, "s1", self.cwd, None, llm_client=client)
        self.assertGreater(info["split_parts"], 5)
        sent = json.dumps([c["messages"] for c in client.calls])
        self.assertIn("hard-codes max_tokens=2000", sent)

    def test_split_long_can_be_turned_off(self):
        cfg = hook.Config.load({"DSPM_HOOK_HOME": self.home, "DSPM_HOOK_SPLIT_LONG": "0",
                                "DSPM_HOOK_RECALL_BUDGET": "300", "DSPM_HOOK_DEEP_BUDGET": "1500",
                                "DSPM_HOOK_ARCHIVE_MAX": "-5"})
        self.assertFalse(cfg.split_long)
        self.assertEqual(cfg.archive_max, 0)
        self.assertEqual((cfg.recall_budget, cfg.deep_budget, cfg.recall), (300, 1500, True))


class RecallTests(HookTestCase):
    MARTA = ("Marta Kowalska tested DSPM on Qwen 3 14B with Ollama and found that the extractor "
             "reserved 2000 output tokens, so a 2048-token model failed. He asked for async extraction "
             "and an automatic budget.")

    def setUp(self):
        super().setUp()
        self.cfg = hook.Config(home=self.home, background=False, min_pending=1, batch_turns=8)
        self.write(user("Here is my call notes. " + self.MARTA), asst("Thanks, noted."),
                   user("Use PostgreSQL 16 for the project database."), asst("Okay, PostgreSQL 16."))
        hook.run_worker(self.cfg, self.transcript, "s1", self.cwd, None, llm_client=FakeClient())
        self.payload = {"session_id": "s1", "cwd": self.cwd, "transcript_path": self.transcript}

    def ask(self, prompt, session="s1"):
        return hook.inject(self.cfg, dict(self.payload, session_id=session, prompt=prompt), "prompt")

    def test_the_archive_holds_every_turn_with_its_time(self):
        arch = hook.TurnArchive(self.paths().archive)
        self.assertEqual({e["r"] for e in arch.entries}, {"user", "assistant"})
        self.assertTrue(any("Qwen 3 14B" in e["x"] for e in arch.entries))

    def test_nothing_is_quoted_while_the_turns_are_still_in_context(self):
        block = self.ask("Can you summarize the chat with Marta?")
        self.assertNotIn(hook.EXCERPT_HEADER, block or "")

    def test_after_a_compaction_the_original_words_are_quoted(self):
        hook.mark_compacted(self.cfg, self.payload)
        block = self.ask("Can you summarize the chat with Marta?")
        self.assertIn(hook.EXCERPT_HEADER, block)
        self.assertIn("reserved 2000 output tokens", block)
        self.assertRegex(block, r"\[you(, \d{4}-\d\d-\d\d)?\] Here is my call notes")
        self.assertNotIn("Here is my call notes", self.ask("Summarize the chat with Marta again") or "")  # dedupe

    def test_a_new_session_quotes_earlier_sessions_without_a_compaction(self):
        block = self.ask("What did Marta find when he tested DSPM?", session="s2")
        self.assertIn("earlier session", block)
        self.assertIn("Qwen 3 14B", block)

    def test_an_ordinary_prompt_needs_two_matching_words_and_gets_the_small_budget(self):
        hook.mark_compacted(self.cfg, self.payload)
        self.assertNotIn(hook.EXCERPT_HEADER, self.ask("Marta lunch menu") or "x")   # one word of three: no quote
        rows = self.log_rows()
        self.assertFalse(rows[-1]["deep"])
        block = self.ask("fix the Qwen extractor tokens")
        self.assertIn(hook.EXCERPT_HEADER, block)
        self.assertLessEqual(self.log_rows()[-1]["excerpt_tokens"], self.cfg.recall_budget)

    def test_session_start_after_a_compaction_keeps_the_mark(self):
        hook.mark_compacted(self.cfg, self.payload)
        hook.inject(self.cfg, self.payload, "session-start")
        self.assertIn("Qwen 3 14B", self.ask("summarize what Marta found"))

    def test_background_task_notices_are_not_prompts(self):
        notice = ("<task-notification> <task-id>b1</task-id> <status>completed</status> <summary>Background "
                  "command \"Test Marta Qwen\" completed</summary> </task-notification>")
        self.write(user(notice), asst("The run finished."))
        hook.run_worker(self.cfg, self.transcript, "s1", self.cwd, None, llm_client=FakeClient())
        arch = hook.TurnArchive(self.paths().archive)
        self.assertFalse(any("task-notification" in e["x"] for e in arch.entries))
        hook.mark_compacted(self.cfg, self.payload)
        self.assertIsNone(self.ask(notice))                       # no memory for a notice
        self.assertEqual(self.log_rows()[-1].get("skipped"), "not a prompt")
        self.assertEqual(hook.prompt_text(notice + "\nsummarize Marta's chat"), "summarize Marta's chat")

    def test_a_question_gets_the_large_budget_but_needs_two_words(self):
        hook.mark_compacted(self.cfg, self.payload)
        self.assertEqual(hook.recall_kind("What bug did Marta find on his server?"), "question")
        self.assertEqual(hook.recall_kind("Which model did he use"), "question")
        self.assertEqual(hook.recall_kind("summarize the chat with Marta"), "past")
        self.assertEqual(hook.recall_kind("fix the failing test"), "other")
        block = self.ask("Which tokens did the Qwen extractor reserve?")
        self.assertIn("reserved 2000 output tokens", block)
        row = self.log_rows()[-1]
        self.assertTrue(row["deep"])
        self.assertEqual(row["kind"], "question")
        self.assertNotIn(hook.EXCERPT_HEADER, self.ask("Is lunch ready for Marta?") or "")   # one word of three

    def test_show_prints_the_excerpts_a_new_chat_would_get(self):
        out = io.StringIO()
        with mock.patch.dict(os.environ, {"DSPM_HOOK_HOME": self.home}), mock.patch("sys.stdout", out):
            code = hook.main(["show", "What did Marta find with the Qwen extractor?", "--cwd", self.cwd])
        self.assertEqual(code, 0)
        text = out.getvalue()
        self.assertIn(hook.EXCERPT_HEADER, text)
        self.assertIn("earlier session", text)
        self.assertIn("prompt kind past", text)          # "What did ..." asks about the past

    def test_recall_can_be_turned_off(self):
        hook.mark_compacted(self.cfg, self.payload)
        self.cfg.recall = False
        self.assertNotIn(hook.EXCERPT_HEADER, self.ask("summarize the chat with Marta") or "")

    def test_questions_about_the_past_are_recognised(self):
        for p in ["Summarize the Marta conversation", "what did we decide about Redis?", "remind me of the plan",
                  "Why did we drop the old design?", "go back to what we discussed earlier"]:
            self.assertTrue(hook.asks_about_the_past(p), p)
        for p in ["fix the failing test", "add a README section", "run the benchmark"]:
            self.assertFalse(hook.asks_about_the_past(p), p)

    def test_reset_deletes_the_archive(self):
        self.assertTrue(os.path.exists(self.paths().archive))
        with contextlib.redirect_stdout(io.StringIO()), mock.patch.dict(os.environ, {"DSPM_HOOK_HOME": self.home}):
            hook.main(["reset", "--yes", "--cwd", self.cwd])
        self.assertFalse(os.path.exists(self.paths().archive))


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="dspm-archive-")
        self.path = os.path.join(self.dir, "a.turns.jsonl")

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def test_search_ranks_fits_the_budget_and_keeps_conversation_order(self):
        arch = hook.TurnArchive(self.path)
        arch.add("s", "user", "We picked Redis for the cache layer.", 10, "2026-12-01T10:00:00Z")
        arch.add("s", "assistant", "Redis it is; eviction policy allkeys-lru.", 20)
        arch.add("s", "user", "Lunch was pasta today.", 30)
        hits = hook.TurnArchive(self.path).search("which cache did we pick, Redis?", 200)
        self.assertEqual([h["o"] for h in hits], [10, 20])
        self.assertEqual(hook.TurnArchive(self.path).search("Redis cache", 15), [])   # nothing fits
        only_late = hook.TurnArchive(self.path).search("Redis", 200, eligible=lambda e: e["o"] > 15)
        self.assertEqual([h["o"] for h in only_late], [20])

    def test_an_instruction_needs_a_distinctive_word_and_echoes_are_dropped(self):
        arch = hook.TurnArchive(self.path)
        for i in range(40):
            arch.add("s", "assistant", f"Run {i} finished; the results are in the table, shown once more.", i)
        arch.add("s", "user", "Ship the Kafka consumer results to staging.", 100)
        arch.add("s", "user", "show me the results once done", 101)
        a = hook.TurnArchive(self.path)
        self.assertEqual(a.search("show me the results once done", 400, min_terms=2, need_rare=True), [])
        hits = a.search("move the Kafka results", 400, min_terms=2, need_rare=True)
        self.assertEqual([h["o"] for h in hits], [100])
        self.assertNotIn(101, [h["o"] for h in a.search("show me the results once done", 400)])  # an echo

    def test_trim_keeps_the_newest_excerpts(self):
        arch = hook.TurnArchive(self.path)
        for i in range(10):
            arch.add("s", "user", f"Fact number {i} about topic{i}.", i)
        self.assertEqual(arch.trim(4), 6)
        again = hook.TurnArchive(self.path)
        self.assertEqual([e["o"] for e in again.entries], [6, 7, 8, 9])
        self.assertEqual(again.trim(10), 0)

    def test_a_torn_last_line_is_skipped(self):
        arch = hook.TurnArchive(self.path)
        arch.add("s", "user", "Deadline is March 3.", 10)
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write('{"id": "half')
        self.assertEqual(len(hook.TurnArchive(self.path)), 1)


class BatchedWorkerTests(HookTestCase):
    """Default settings: Stop waits for min_pending turns; batches of batch_turns turns per call."""

    def setUp(self):
        super().setUp()
        self.cfg = hook.Config(home=self.home, background=False)        # min_pending 6, batch_turns 8

    @staticmethod
    def batch_reply(messages, kwargs):
        msg = messages[-1]["content"]
        turns = [int(t) for t in __import__("re").findall(r"^\[turn (\d+)\]", msg.split("NEW TURNS", 1)[1],
                                                           __import__("re").M)]
        return items_json(*({"turn": t, "type": "entity", "payload": f"Fact from turn {t}."} for t in turns))

    def test_stop_waits_for_enough_turns_then_extracts_them_in_one_call(self):
        client = FakeClient(default=self.batch_reply)
        for i in range(5):
            self.write(user(f"Message {i} about the project."))
            info = hook.run_worker(self.cfg, self.transcript, "s1", self.cwd, None, llm_client=client)
            self.assertEqual(info.get("waiting"), i + 1)
        self.assertEqual(client.calls, [])
        self.write(user("Message 5 about the project."))
        info = hook.run_worker(self.cfg, self.transcript, "s1", self.cwd, None, llm_client=client)
        self.assertEqual((info["turns"], info["llm_calls"], info["new_patches"]), (6, 1, 6))
        self.assertIn("NEW TURNS", client.calls[0]["messages"][-1]["content"])

    def test_force_extracts_even_one_turn(self):
        client = FakeClient(default=self.batch_reply)
        self.write(user("Use PostgreSQL 16."))
        info = hook.run_worker(self.cfg, self.transcript, "s1", self.cwd, None, llm_client=client, force=True)
        self.assertEqual((info["turns"], info["llm_calls"], info["forced"]), (1, 1, True))

    def test_pre_compact_and_session_end_force_extraction(self):
        self.write(user("Use PostgreSQL 16."))
        payload = {"session_id": "s1", "cwd": self.cwd, "transcript_path": self.transcript}
        with mock.patch.object(hook, "run_worker") as rw, mock.patch.object(hook, "spawn_worker") as sw:
            hook.on_stop(hook.Config(home=self.home), payload)
            hook.on_stop(hook.Config(home=self.home), payload, force=True, foreground=True, event="pre-compact")
            hook.on_stop(hook.Config(home=self.home), payload, force=True, event="session-end")
        self.assertEqual([c.kwargs.get("force") for c in sw.call_args_list], [False, True])
        self.assertEqual([c.kwargs.get("force") for c in rw.call_args_list], [True])   # PreCompact waits

    def test_config_reads_batch_settings(self):
        cfg = hook.Config.load({"DSPM_HOOK_HOME": self.home, "DSPM_HOOK_BATCH_TURNS": "4",
                                "DSPM_HOOK_MIN_PENDING": "0"})
        self.assertEqual((cfg.batch_turns, cfg.min_pending), (4, 1))


class BackgroundWorkerTests(HookTestCase):
    """Stop spawns a real detached process that extracts through a mock provider."""

    def test_stop_spawns_detached_worker(self):
        server = MockServer()
        try:
            server.default = (200, {}, chat_body(items_json(DB)))
            os.makedirs(self.home, exist_ok=True)
            with open(os.path.join(self.home, "config.json"), "w") as fh:
                json.dump({"provider": "custom", "base_url": server.base_url, "model": "test-model",
                           "min_pending": 1}, fh)
            self.write(user("Use PostgreSQL 16."))
            cfg = hook.Config.load({"DSPM_HOOK_HOME": self.home})
            self.assertTrue(cfg.background)
            hook.on_stop(cfg, {"session_id": "s1", "cwd": self.cwd, "transcript_path": self.transcript})
            deadline = time.time() + 30
            rows = []
            while time.time() < deadline:
                if os.path.exists(self.paths().log):
                    rows = [r for r in self.log_rows() if r["event"] == "extract"]
                    if rows:
                        break
                time.sleep(0.2)
            self.assertTrue(rows, "background worker did not log an extract event")
            self.assertNotIn("error", rows[-1])
            self.assertEqual(rows[-1]["new_patches"], 1)
            self.assertEqual(rows[-1]["model"], "custom/test-model")
        finally:
            server.close()


if __name__ == "__main__":
    unittest.main()
