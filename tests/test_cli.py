"""The keys file, the ``dspm`` command (keys, doctor) and the Claude Code hook installer."""
import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import helpers  # noqa: F401  (sys.path, quiet logs, no real keys file)
from helpers import MockServer, chat_body, items_json
from dspm import cli, claude_hook, make_client
from dspm.client import key_sources, parse_keys_text, read_keys_file
from dspm.errors import FatalBackendError

GROQ1, GROQ2 = "gsk_" + "a" * 40, "gsk_" + "b" * 40
OR1, OAI1 = "sk-or-v1-" + "c" * 40, "sk-" + "d" * 40


def run_cli(*argv, stdin=None):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err), \
            mock.patch("sys.stdin", io.StringIO(stdin or "")):
        code = cli.main(list(argv))
    return code, out.getvalue(), err.getvalue()


class TempHome(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.keys = os.path.join(self.tmp, "dspm", "keys")
        self.hook_home = os.path.join(self.tmp, "hook-home")
        self.env = mock.patch.dict(os.environ, {"DSPM_KEYS_FILE": self.keys, "DSPM_HOOK_HOME": self.hook_home},
                                   clear=True)
        self.env.start()

    def tearDown(self):
        self.env.stop()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def write_keys(self, text):
        os.makedirs(os.path.dirname(self.keys), exist_ok=True)
        with open(self.keys, "w", encoding="utf-8") as fh:
            fh.write(text)


class ConsoleTests(unittest.TestCase):
    def test_a_console_without_the_character_prints_a_question_mark_instead_of_crashing(self):
        raw = io.BytesIO()
        out = io.TextIOWrapper(raw, encoding="cp1252")
        with mock.patch.object(sys, "stdout", out), mock.patch.object(sys, "stderr", out):
            claude_hook.safe_console()
            print("[CON] rotate keys 1 \u2192 2")
        out.flush()
        self.assertEqual(raw.getvalue().decode("cp1252").strip(), "[CON] rotate keys 1 ? 2")


class KeysFileTests(TempHome):
    def test_parse_bare_named_export_quoted_and_comments(self):
        text = (f"# my keys\n{GROQ1}\n\nGROQ_API_KEY_2={GROQ2}\nexport OPENROUTER_API_KEY=\"{OR1}\"\n"
                f"OPENAI_API_KEY='{OAI1}'\n{GROQ1}\nnot a key\nFOO=bar\n")
        self.assertEqual(parse_keys_text(text), {"groq": [GROQ1, GROQ2], "openrouter": [OR1], "openai": [OAI1]})

    def test_missing_or_unreadable_file_is_empty(self):
        self.assertEqual(read_keys_file(os.path.join(self.tmp, "nope")), {})
        self.assertEqual(read_keys_file(self.tmp), {})          # a folder

    def test_make_client_uses_the_file_when_the_environment_has_no_key(self):
        self.write_keys(f"{GROQ1}\n{GROQ2}\n")
        client = make_client(model="m")
        self.assertEqual((client.provider, client.key_count), ("groq", 2))
        self.assertEqual(key_sources(), {"groq": (self.keys, 2)})

    def test_environment_wins_over_the_file(self):
        self.write_keys(f"{GROQ1}\n{GROQ2}\n")
        with mock.patch.dict(os.environ, {"GROQ_API_KEY": "gsk_env"}):
            client = make_client("groq", "m")
            self.assertEqual(client.key_count, 1)
            self.assertEqual(key_sources()["groq"], ("environment", 1))

    def test_auto_provider_order_applies_to_file_keys(self):
        self.write_keys(f"{GROQ1}\n{OR1}\n")
        self.assertEqual(make_client(model="m").provider, "openrouter")

    def test_no_key_anywhere_points_to_dspm_keys_add(self):
        with self.assertRaises(FatalBackendError) as ctx:
            make_client()
        self.assertIn("dspm keys add", str(ctx.exception))
        with self.assertRaises(FatalBackendError) as ctx:
            make_client("groq", "m")
        self.assertIn("dspm keys add", str(ctx.exception))

    def test_keys_never_appear_in_repr(self):
        self.write_keys(GROQ1)
        self.assertNotIn(GROQ1, repr(make_client("groq", "m")))


class KeysCommandTests(TempHome):
    def test_add_from_stdin_detects_provider_and_dedupes(self):
        code, out, _ = run_cli("keys", "add", "--stdin", stdin=GROQ1 + "\n")
        self.assertEqual(code, 0)
        self.assertIn("Added groq key", out)
        self.assertNotIn(GROQ1, out)
        code, out, _ = run_cli("keys", "add", "--stdin", stdin=GROQ1 + "\n")
        self.assertIn("Already present", out)
        self.assertEqual(read_keys_file(self.keys), {"groq": [GROQ1]})
        if os.name != "nt":
            self.assertEqual(os.stat(self.keys).st_mode & 0o777, 0o600)

    def test_add_unknown_prefix_needs_provider(self):
        code, _, err = run_cli("keys", "add", "--stdin", stdin="xyz123\n")
        self.assertEqual(code, 2)
        self.assertIn("--provider", err)
        code, _, _ = run_cli("keys", "add", "--stdin", "--provider", "openai", stdin="xyz123\n")
        self.assertEqual(code, 0)
        self.assertEqual(read_keys_file(self.keys), {"openai": ["xyz123"]})

    def test_import_and_list_are_masked(self):
        src = os.path.join(self.tmp, "old_keys")
        with open(src, "w", encoding="utf-8") as fh:
            fh.write(f"{GROQ1}\n{GROQ2}\n")
        code, out, _ = run_cli("keys", "import", src)
        self.assertEqual(code, 0)
        self.assertIn("Imported 2", out)
        code, out, _ = run_cli("keys", "list")
        self.assertEqual(code, 0)
        self.assertNotIn(GROQ1, out)
        self.assertIn("gsk_...aaaa", out)

    def test_list_without_keys_fails(self):
        code, out, _ = run_cli("keys", "list")
        self.assertEqual(code, 1)
        self.assertIn("dspm keys add", out)


class DoctorTests(TempHome):
    def test_doctor_runs_one_extraction_against_the_provider(self):
        server = MockServer()
        server.default = (200, {}, chat_body(items_json(
            {"type": "constraint", "payload": "Refund window is 14 days.", "entity": "refund",
             "attribute": "window"})))
        try:
            code, out, _ = run_cli("doctor", "--base-url", server.base_url, "--model", "m")
        finally:
            server.close()
        self.assertEqual(code, 0, out)
        self.assertIn("Refund window is 14 days", out)
        self.assertIn("OK: DSPM is ready", out)

    def test_doctor_reports_a_bad_key(self):
        server = MockServer()
        server.default = (401, {}, {"error": {"message": "Invalid API Key"}})
        try:
            code, out, _ = run_cli("doctor", "--base-url", server.base_url, "--model", "m")
        finally:
            server.close()
        self.assertEqual(code, 1)
        self.assertIn("FAILED", out)

    def test_doctor_without_keys(self):
        code, out, _ = run_cli("doctor")
        self.assertEqual(code, 1)
        self.assertIn("dspm keys add", out)


class CompressTests(TempHome):
    DIALOGUE = "\n".join(f"{'Agent' if i % 2 else 'Patient'}: Fact number {i} is that the value is {i * 3} units."
                         for i in range(30))

    def test_compress_a_dialogue_file(self):
        server = MockServer()
        server.default = (200, {}, chat_body(items_json(
            {"turn": 29, "type": "entity", "payload": "The value is 87 units.", "entity": "value"})))
        path = os.path.join(self.tmp, "dialogue.txt")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(self.DIALOGUE)
        try:
            code, out, _ = run_cli("compress", path, "--budget", "60", "--base-url", server.base_url, "--model", "m")
        finally:
            server.close()
        self.assertEqual(code, 0, out)
        self.assertIn("- value: (Agent) is 87 units", out)

    def test_short_dialogue_is_returned_unchanged_without_a_call(self):
        code, out, _ = run_cli("compress", "-", "--budget", "500", "--base-url", "http://127.0.0.1:9", "--model", "m",
                               stdin="A: hello\nB: hi there\n")
        self.assertEqual(code, 0)
        self.assertEqual(out.strip(), "A: hello\nB: hi there")

    def test_missing_file_and_empty_dialogue(self):
        self.assertEqual(run_cli("compress", os.path.join(self.tmp, "nope.txt"))[0], 1)
        self.assertEqual(run_cli("compress", "-", stdin="   ")[0], 1)


class HookInstallTests(TempHome):
    LAUNCHER = '"py" -m dspm.claude_hook'

    def setUp(self):
        super().setUp()
        self.project = os.path.join(self.tmp, "proj")
        self.settings = os.path.join(self.project, ".claude", "settings.local.json")

    def install(self, *extra):
        return run_cli("hook", "install", "--scope", "project", "--cwd", self.project,
                       "--launcher", self.LAUNCHER, *extra)

    def load(self):
        with open(self.settings, encoding="utf-8") as fh:
            return json.load(fh)

    def ours(self, settings):
        return [h["command"] for groups in settings.get("hooks", {}).values() for g in groups
                for h in g["hooks"] if "dspm.claude_hook" in h["command"]]

    def test_install_into_new_file(self):
        code, out, _ = self.install()
        self.assertEqual(code, 0, out)
        self.assertEqual(sorted(self.ours(self.load())), sorted(
            [self.LAUNCHER + " session-start", self.LAUNCHER + " prompt", self.LAUNCHER + " stop",
             self.LAUNCHER + " pre-compact", self.LAUNCHER + " session-end"]))

    def test_install_keeps_other_settings_and_hooks_and_is_idempotent(self):
        os.makedirs(os.path.dirname(self.settings))
        other = {"permissions": {"allow": ["Bash(ls)"]},
                 "hooks": {"Stop": [{"hooks": [{"type": "command", "command": "echo done"}]}],
                           "PreToolUse": [{"matcher": "Bash", "hooks": [{"type": "command", "command": "guard"}]}]}}
        with open(self.settings, "w", encoding="utf-8") as fh:
            json.dump(other, fh)
        self.install()
        code, out, _ = self.install()
        self.assertIn("Updated", out)
        data = self.load()
        self.assertEqual(data["permissions"], other["permissions"])
        self.assertEqual(len(self.ours(data)), 5)                       # not duplicated
        self.assertIn({"hooks": [{"type": "command", "command": "echo done"}]}, data["hooks"]["Stop"])
        self.assertEqual(data["hooks"]["PreToolUse"], other["hooks"]["PreToolUse"])
        backups = [f for f in os.listdir(os.path.dirname(self.settings)) if "dspm-backup" in f]
        self.assertTrue(backups)

    def test_uninstall_removes_only_ours(self):
        os.makedirs(os.path.dirname(self.settings))
        with open(self.settings, "w", encoding="utf-8") as fh:
            json.dump({"hooks": {"Stop": [{"hooks": [{"type": "command", "command": "echo done"}]}]}}, fh)
        self.install()
        code, out, _ = run_cli("hook", "uninstall", "--scope", "project", "--cwd", self.project)
        self.assertEqual(code, 0)
        self.assertIn("Removed 5", out)
        self.assertEqual(self.load(), {"hooks": {"Stop": [{"hooks": [{"type": "command", "command": "echo done"}]}]}})
        code, out, _ = run_cli("hook", "uninstall", "--scope", "project", "--cwd", self.project)
        self.assertIn("nothing to do", out)

    def test_invalid_settings_are_never_overwritten(self):
        os.makedirs(os.path.dirname(self.settings))
        with open(self.settings, "w", encoding="utf-8") as fh:
            fh.write("{ not json")
        code, _, err = self.install()
        self.assertEqual(code, 2)
        self.assertIn("nothing was changed", err)
        with open(self.settings, encoding="utf-8") as fh:
            self.assertEqual(fh.read(), "{ not json")

    def test_dry_run_writes_nothing(self):
        code, out, _ = self.install("--dry-run", "--shadow")
        self.assertEqual(code, 0)
        self.assertIn("Would write", out)
        self.assertFalse(os.path.exists(self.settings))
        self.assertFalse(os.path.exists(os.path.join(self.hook_home, "config.json")))

    def test_shadow_and_model_go_to_the_hook_config(self):
        self.write_keys(GROQ1)
        code, out, _ = self.install("--shadow", "--model", "openai/gpt-oss-20b", "--budget", "400")
        self.assertEqual(code, 0)
        self.assertIn("shadow mode", out)
        self.assertNotIn("WARNING", out)
        cfg = claude_hook.Config.load()
        self.assertEqual((cfg.inject, cfg.model, cfg.budget), ("off", "openai/gpt-oss-20b", 400))
        code, out, _ = self.install("--live")
        self.assertEqual(claude_hook.Config.load().inject, "prompt")

    def test_install_without_keys_warns(self):
        _, out, _ = self.install()
        self.assertIn("WARNING: no API key", out)

    def test_status(self):
        code, out, _ = run_cli("hook", "status", "--cwd", self.project)
        self.assertIn("project", out)
        self.install()
        code, out, _ = run_cli("hook", "status", "--cwd", self.project)
        self.assertEqual(code, 0)
        self.assertIn("installed (5 events)", out)

    def test_passthrough_to_the_hook_module(self):
        code, out, _ = run_cli("hook", "show", "--cwd", self.project)
        self.assertEqual(code, 0)
        self.assertIn("no memory yet", out)


class EntryPointTests(unittest.TestCase):
    def test_python_dash_m_dspm(self):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        out = subprocess.run([sys.executable, "-m", "dspm", "--version"], capture_output=True, text=True,
                             cwd=root, timeout=60)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn("dspm ", out.stdout)


if __name__ == "__main__":
    unittest.main()
