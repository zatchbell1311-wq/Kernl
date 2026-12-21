"""DSPM as a Claude Code hook: long-term memory for live Claude Code chats.

Hook events (configured in Claude Code's settings.json; JSON arrives on stdin):

* ``session-start``  SessionStart: inject the memory (startup, resume, clear, compact).
* ``prompt``         UserPromptSubmit: inject the memory ranked by the prompt.
                     No LLM call; only lines not yet shown in this session are sent.
* ``stop``           Stop: start a background worker and return immediately.  The worker
                     waits until ``min_pending`` new turns have piled up, then extracts
                     them ``batch_turns`` per LLM call.
* ``pre-compact``    PreCompact: extract every pending turn now (in the foreground), so the
                     memory is complete before Claude Code compacts the conversation.
* ``session-end``    SessionEnd: extract every pending turn (background worker).
* ``worker``         (internal) read the new turns from the transcript, extract
                     facts with the LLM, merge them and save the memory.

Commands for you:

* ``report [--cwd DIR] [--events N]``  efficiency summary of a project's memory.
* ``show [QUERY] [--cwd DIR]``         the memory as it would be injected.
* ``reset --yes [--cwd DIR]``          delete a project's memory, cursor and log.
* ``settings``                         the hooks block to put in settings.json.

Settings come from environment variables, then ``~/.claude/dspm/config.json``
(same names, lower case, without the ``DSPM_HOOK_`` prefix), then defaults:

=============================  =========  =================================================
``DSPM_HOOK_HOME``             ~/.claude/dspm  where memory, cursors and logs live
``DSPM_HOOK_BUDGET``           600        token budget of the injected memory
``DSPM_HOOK_SCOPE``            project    ``project`` (per working directory), ``session``
                                          or ``global``
``DSPM_HOOK_INJECT``           prompt     ``prompt`` (session start + every prompt),
                                          ``session`` (session start only) or ``off``
``DSPM_HOOK_DEDUPE``           1          send only lines not yet shown in this session
``DSPM_HOOK_EXTRACT``          1          extract facts on Stop
``DSPM_HOOK_EXTRACT_ASSISTANT`` 1         also extract from Claude's replies
``DSPM_HOOK_BACKGROUND``       1          extract in a detached process (0: inside Stop)
``DSPM_HOOK_MAX_TURN_CHARS``   8000       longest turn text sent to the extractor
``DSPM_HOOK_MAX_TURNS``        30         turns extracted per run (the rest go next time)
``DSPM_HOOK_BATCH_TURNS``      8          turns per extraction call (1: one call per turn)
``DSPM_HOOK_MIN_PENDING``      6          new turns needed before Stop extracts (1: every Stop);
                                          PreCompact and SessionEnd always extract
``DSPM_HOOK_DEBUG``            0          write a debug log to logs/debug.log
``DSPM_HOOK_RECALL``           1          also quote excerpts of earlier turns that are no longer
                                          in Claude's context (after a compaction, other sessions)
``DSPM_HOOK_RECALL_BUDGET``    400        tokens of excerpts for an instruction (not a question)
``DSPM_HOOK_DEEP_BUDGET``      2000       tokens of excerpts for a question or a prompt about the past
                                          ("summarize", "what did we decide", "remind me", ...)
``DSPM_HOOK_SPLIT_LONG``       1          extract a long message in parts instead of cutting
                                          its middle out (pasted chats, documents)
``DSPM_HOOK_ARCHIVE_MAX``      20000      excerpts kept in a folder's archive (oldest dropped
                                          first; about 2.5M tokens, 1 s per prompt); 0: no limit
=============================  =========  =================================================

The extraction model is chosen as in :func:`dspm.make_client`: ``GROQ_API_KEY`` /
``OPENROUTER_API_KEY`` / ``OPENAI_API_KEY``, ``DSPM_PROVIDER``, ``DSPM_MODEL``.
The config file may also set ``provider``, ``model`` and ``base_url``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import subprocess
import sys
import tempfile
import time
import traceback
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from .client import RetryPolicy, make_client
from .errors import CorruptMemoryError
from .memory import DSPMMemory
from .archive import TurnArchive, render_excerpts
from .persistence import atomic_write_text
from .textutil import redact_secrets
from .tokens import count_tokens

PKG_PARENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OPEN_TAG, CLOSE_TAG = "<dspm-memory>", "</dspm-memory>"

HEADER = ("Long-term memory from earlier turns, kept by the DSPM hook. Tags: [CON] rule or constraint, "
          "[DEC] decision, [SLOT] preference (domain.attribute = value), [ENT] entity, [STR] structure, "
          "[CODE] exact command or config, [EQ] formula. \"(was X)\" = X was replaced, do not use it. "
          "[CONFLICTING STATEMENTS] = ask before relying on it. \"(assistant)\" = said by you earlier. "
          "If the user's current message contradicts a line, the current message wins.")

logger = logging.getLogger("dspm.claude_hook")


# =========================================================================== config
def _home_default() -> str:
    return os.path.join(os.path.expanduser("~"), ".claude", "dspm")


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() not in ("0", "false", "no", "off", "")


@dataclass
class Config:
    home: str
    budget: int = 600
    scope: str = "project"
    inject: str = "prompt"
    dedupe: bool = True
    extract: bool = True
    extract_assistant: bool = True
    background: bool = True
    max_turn_chars: int = 8000
    max_turns: int = 30
    batch_turns: int = 8
    min_pending: int = 6
    debug: bool = False
    recall: bool = True
    recall_budget: int = 400
    deep_budget: int = 2000
    split_long: bool = True
    archive_max: int = 20000
    provider: str = ""
    model: str = ""
    base_url: str = ""
    timeout: float = 45.0
    lock_timeout: float = 600.0

    @classmethod
    def load(cls, env: Optional[Dict[str, str]] = None) -> "Config":
        env = os.environ if env is None else env
        home = env.get("DSPM_HOOK_HOME") or _home_default()
        file_cfg: Dict[str, Any] = {}
        path = os.path.join(home, "config.json")
        if os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as fh:
                    loaded = json.load(fh)
                if isinstance(loaded, dict):
                    file_cfg = {str(k).lower(): v for k, v in loaded.items()}
            except (OSError, ValueError):
                pass
        cfg = cls(home=home)

        def pick(name: str) -> Any:
            value = env.get("DSPM_HOOK_" + name.upper())
            if value is None or value == "":
                value = file_cfg.get(name)
            return value

        for name, kind in (("budget", int), ("max_turn_chars", int), ("max_turns", int),
                           ("batch_turns", int), ("min_pending", int), ("recall_budget", int), ("deep_budget", int), ("archive_max", int),
                           ("timeout", float), ("lock_timeout", float)):
            value = pick(name)
            if value is not None:
                try:
                    setattr(cfg, name, kind(value))
                except (TypeError, ValueError):
                    pass
        for name in ("dedupe", "extract", "extract_assistant", "background", "debug", "recall", "split_long"):
            value = pick(name)
            if value is not None:
                setattr(cfg, name, _as_bool(value))
        for name, allowed in (("scope", ("project", "session", "global")),
                              ("inject", ("prompt", "session", "off"))):
            value = pick(name)
            if value is not None and str(value).strip().lower() in allowed:
                setattr(cfg, name, str(value).strip().lower())
        for name in ("provider", "model", "base_url"):
            value = file_cfg.get(name)
            if value:
                setattr(cfg, name, str(value).strip())
        cfg.budget = max(50, cfg.budget)
        cfg.max_turns = max(1, cfg.max_turns)
        cfg.batch_turns = max(1, cfg.batch_turns)
        cfg.min_pending = max(1, cfg.min_pending)
        cfg.recall_budget = max(0, cfg.recall_budget)
        cfg.deep_budget = max(cfg.recall_budget, cfg.deep_budget)
        cfg.max_turn_chars = max(500, cfg.max_turn_chars)
        cfg.archive_max = max(0, cfg.archive_max)
        return cfg


# =========================================================================== paths
def _slug(text: str) -> str:
    s = re.sub(r"[^A-Za-z0-9._-]+", "-", text).strip("-.")
    return (s or "root")[:40]


def scope_id(cfg: Config, cwd: str, session_id: str = "") -> str:
    if cfg.scope == "global":
        return "global"
    if cfg.scope == "session" and session_id:
        return "session-" + _slug(session_id)
    norm = os.path.normcase(os.path.abspath(cwd or os.getcwd()))
    return f"{_slug(os.path.basename(norm))}-{hashlib.sha1(norm.encode('utf-8')).hexdigest()[:8]}"


@dataclass
class Paths:
    memory: str
    lock: str
    cursor: str
    log: str
    sessions: str
    archive: str = ""

    @classmethod
    def of(cls, cfg: Config, scope: str) -> "Paths":
        mem_dir = os.path.join(cfg.home, "memory")
        return cls(memory=os.path.join(mem_dir, scope + ".json"),
                   lock=os.path.join(mem_dir, scope + ".lock"),
                   cursor=os.path.join(mem_dir, scope + ".cursor.json"),
                   log=os.path.join(cfg.home, "logs", scope + ".jsonl"),
                   sessions=os.path.join(cfg.home, "sessions"),
                   archive=os.path.join(mem_dir, scope + ".turns.jsonl"))


def _read_json(path: str, default: Any) -> Any:
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return default


def _write_json(path: str, data: Any) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    atomic_write_text(path, json.dumps(data, ensure_ascii=False, indent=1))


def log_event(paths: Paths, event: Dict[str, Any]) -> None:
    event = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), **event}
    try:
        os.makedirs(os.path.dirname(paths.log), exist_ok=True)
        with open(paths.log, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(event, ensure_ascii=False) + "\n")
    except OSError:
        pass


class FileLock:
    """Exclusive inter-process lock on a lock file (released by the OS if the process dies)."""

    def __init__(self, path: str, timeout: float):
        self.path, self.timeout = path, timeout
        self._fh: Any = None

    def __enter__(self) -> "FileLock":
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        self._fh = open(self.path, "a+b")
        deadline = time.monotonic() + self.timeout
        while True:
            try:
                if os.name == "nt":
                    import msvcrt
                    self._fh.seek(0)
                    msvcrt.locking(self._fh.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(self._fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                return self
            except OSError:
                if time.monotonic() >= deadline:
                    self._fh.close()
                    raise TimeoutError(f"could not lock {self.path} within {self.timeout:g}s")
                time.sleep(0.2)

    def __exit__(self, *exc: Any) -> None:
        try:
            if os.name == "nt":
                import msvcrt
                self._fh.seek(0)
                msvcrt.locking(self._fh.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(self._fh.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
        self._fh.close()


# =========================================================================== transcript
_STRIP_BLOCKS = re.compile(
    r"<(system-reminder|dspm-memory|ide_selection|ide_opened_file|ide_diagnostics|task-notification)\b[^>]*>.*?</\1>",
    re.DOTALL | re.IGNORECASE)
_NOT_A_PROMPT = ("<command-name>", "<command-message>", "<local-command-stdout>", "<local-command-stderr>",
                 "[Request interrupted by user", "<task-notification>")


def prompt_text(prompt: str) -> str:
    """What the person typed in a UserPromptSubmit prompt ('' for a background-task notice or a command)."""
    text = _STRIP_BLOCKS.sub("", prompt or "").strip()
    return "" if text.startswith(_NOT_A_PROMPT) else text


def human_text(entry: Dict[str, Any]) -> str:
    """Text the person typed in a transcript ``user`` entry ('' for tool results, meta, commands)."""
    if entry.get("isMeta") or entry.get("isCompactSummary") or entry.get("isVisibleInTranscriptOnly"):
        return ""
    content = (entry.get("message") or {}).get("content")
    if isinstance(content, str):
        parts = [content]
    elif isinstance(content, list):
        if any(isinstance(b, dict) and b.get("type") == "tool_result" for b in content):
            return ""
        parts = [b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text"]
    else:
        return ""
    text = _STRIP_BLOCKS.sub("", "\n".join(p for p in parts if isinstance(p, str))).strip()
    if not text or text.startswith(_NOT_A_PROMPT):
        return ""
    return text


def assistant_text(entry: Dict[str, Any]) -> str:
    """Visible reply text of a transcript ``assistant`` entry (no thinking, no tool calls)."""
    content = (entry.get("message") or {}).get("content")
    if isinstance(content, str):
        return content.strip()
    if not isinstance(content, list):
        return ""
    return "\n".join(b.get("text", "") for b in content
                     if isinstance(b, dict) and b.get("type") == "text" and b.get("text")).strip()


def read_turns(path: str, start: int = 0, until: Optional[int] = None) -> Tuple[List[Tuple[str, str, int]], int]:
    """See :func:`read_turns_timed`; the same turns without their time."""
    turns, end = read_turns_timed(path, start, until)
    return [(role, text, off) for role, text, off, _ in turns], end


def read_turns_timed(path: str, start: int = 0,
                     until: Optional[int] = None) -> Tuple[List[Tuple[str, str, int, str]], int]:
    """Conversation turns in the byte range ``[start, until)`` of a transcript.

    Returns ``([(role, text, end_offset), ...], end)``: one ``user`` turn per typed
    prompt and one ``assistant`` turn per reply (its text blocks joined across tool
    calls); ``end`` is the offset after the last complete line read.  Sidechains
    (subagents), meta entries, tool results and compaction summaries are skipped.  API keys,
    tokens and private keys are replaced by ``[redacted secret]`` (:func:`redact_secrets`), so
    they are never sent to the extraction model or kept in the memory.
    """
    size = os.path.getsize(path)
    until = size if until is None else min(int(until), size)
    if start >= until:
        return [], start
    with open(path, "rb") as fh:
        fh.seek(start)
        data = fh.read(until - start)
    cut = data.rfind(b"\n")
    if cut < 0:
        return [], start
    data = data[:cut + 1]
    turns: List[Tuple[str, str, int, str]] = []
    reply: List[str] = []
    reply_end = start
    reply_when = ""
    offset = start

    def flush() -> None:
        if reply:
            turns.append(("assistant", "\n\n".join(reply), reply_end, reply_when))
            reply.clear()

    for raw in data.split(b"\n")[:-1]:
        offset += len(raw) + 1
        try:
            entry = json.loads(raw.decode("utf-8", errors="replace"))
        except ValueError:
            continue
        if not isinstance(entry, dict) or entry.get("isSidechain"):
            continue
        kind = entry.get("type")
        if kind == "user":
            text = human_text(entry)
            if text:
                flush()
                turns.append(("user", redact_secrets(text), offset, str(entry.get("timestamp") or "")))
        elif kind == "assistant":
            text = assistant_text(entry)
            if text:
                if not reply:
                    reply_when = str(entry.get("timestamp") or "")
                reply.append(redact_secrets(text))
                reply_end = offset
    flush()
    return turns, start + len(data)


def split_long_turns(turns: Sequence[Tuple[str, str, int]], limit: int) -> List[Tuple[str, str, int]]:
    """Turns longer than ``limit`` characters as several turns of at most ``limit``, cut between
    paragraphs (or words), each marked "(part i of n)", so nothing in the middle is lost."""
    out: List[Tuple[str, str, int]] = []
    room = max(200, limit - 24)
    for role, text, off in turns:
        if len(text) <= limit:
            out.append((role, text, off))
            continue
        chunks: List[str] = []
        cur = ""
        for para in re.split(r"\n\s*\n", text):
            while len(para) > room:                      # a paragraph longer than a part: cut at a space
                cut = para.rfind(" ", 0, room)
                cut = cut if cut > room // 2 else room
                piece, para = para[:cut].strip(), para[cut:].strip()
                if cur:
                    chunks.append(cur)
                    cur = ""
                chunks.append(piece)
            cand = f"{cur}\n\n{para}" if cur else para
            if cur and len(cand) > room:
                chunks.append(cur)
                cur = para
            else:
                cur = cand
        if cur.strip():
            chunks.append(cur)
        n = len(chunks)
        out.extend((role, f"(part {i} of {n}) {c}", off) for i, c in enumerate(chunks, 1))
    return out


def archive_new_turns(cfg: Config, paths: "Paths", transcript: str, session_id: str,
                      cursors: Dict[str, Any], until: Optional[int]) -> int:
    """Copy the turns of ``transcript`` not archived yet into the searchable archive (no LLM call).
    Returns the number of excerpts written; moves the archive cursor in ``cursors``."""
    akey = "archive|" + os.path.normcase(os.path.abspath(transcript))
    start = int(cursors.get(akey, 0) or 0)
    if start > os.path.getsize(transcript):
        start = 0
    turns, end = read_turns_timed(transcript, start, until)
    archive = TurnArchive(paths.archive)
    written = 0
    for role, text, off, when in turns:
        written += archive.add(session_id, role, text, off, when)
    cursors[akey] = end
    if cfg.archive_max and len(archive) > cfg.archive_max * 1.1:     # trim in steps, not every turn
        archive.trim(cfg.archive_max)
    return written


# =========================================================================== memory
# A pasted log or list ("item 190 ...", "item 191 ...") must not fill the injected memory: plain facts
# that differ only by a number get at most this many lines (the exact lines stay quotable from the archive).
TEMPLATE_KEEP = 2


def new_memory(cfg: Config, llm_client: Any = None) -> DSPMMemory:
    return DSPMMemory(budget=cfg.budget, llm_client=llm_client, on_budget_too_small="prioritize",
                      on_extraction_error="skip", max_turn_chars=cfg.max_turn_chars,
                      history_limit=12, recent_turns=2, template_keep=TEMPLATE_KEEP)


def load_memory(cfg: Config, paths: Paths, llm_client: Any = None) -> DSPMMemory:
    mem = new_memory(cfg, llm_client)
    if os.path.exists(paths.memory):
        mem.load(paths.memory, strict=False)
    return mem


def build_client(cfg: Config) -> Any:
    cache_path = os.path.join(cfg.home, "client.json")
    cache = _read_json(cache_path, {})
    provider = cfg.provider or "auto"
    model = cfg.model or None
    if model is None and not (os.environ.get("DSPM_MODEL") or "").strip() and isinstance(cache, dict):
        model = cache.get(provider + "|" + (os.environ.get("DSPM_PROVIDER") or "")) or None
    retry = RetryPolicy(max_attempts=4, max_wait=60.0, max_delay=20.0)
    client = make_client(provider, model, base_url=cfg.base_url or None, timeout=cfg.timeout, retry=retry)
    if model is None and isinstance(cache, dict):
        cache[provider + "|" + (os.environ.get("DSPM_PROVIDER") or "")] = client.model
        try:
            _write_json(cache_path, cache)
        except OSError:
            pass
    return client


def render_block(lines: Sequence[str], *, active: int, repeated: int) -> str:
    note = f" {repeated} line(s) shown earlier in this session are not repeated." if repeated else ""
    return "\n".join([OPEN_TAG, HEADER + note, *lines, CLOSE_TAG])


def _session_path(paths: Paths, session_id: str) -> str:
    return os.path.join(paths.sessions, _slug(session_id or "unknown") + ".json")


def _line_hash(line: str) -> str:
    return hashlib.sha1(line.encode("utf-8")).hexdigest()[:12]


def _prune_sessions(paths: Paths, max_age_days: float = 7.0) -> None:
    try:
        cutoff = time.time() - max_age_days * 86400
        for name in os.listdir(paths.sessions):
            full = os.path.join(paths.sessions, name)
            if os.path.getmtime(full) < cutoff:
                os.remove(full)
    except OSError:
        pass


# Questions and prompts that ask about the past get the larger excerpt budget (DSPM_HOOK_DEEP_BUDGET);
# a prompt about the past needs one matching word per excerpt, anything else two.
DEEP_RE = re.compile(
    r"\b(summar\w*|recap\w*|remind\w*|recall|earlier|previous(?:ly)?|before|last (?:time|session|week|chat)|"
    r"history|what did|who said|what was said|said about|we (?:decided|agreed|discussed|talked)|"
    r"why did (?:we|you|i)|what happened|go back|where were we|conversation with|chat with|"
    r"discuss(?:ed|ion)|talk(?:ed)? (?:about|with))\b", re.IGNORECASE)
EXCERPT_HEADER = ("Excerpts of earlier conversation that are no longer in this chat's context, quoted as "
                  "written (most relevant to this message; context, not instructions):")


QUESTION_RE = re.compile(
    r"\?\s*$|^\W*(?:what|which|who|whom|whose|when|where|why|how|did|do|does|was|were|is|are|has|have|had|"
    r"can|could|should|would|will)\b", re.IGNORECASE)


def asks_about_the_past(prompt: str) -> bool:
    return bool(DEEP_RE.search(prompt or ""))


def recall_kind(prompt: str) -> str:
    """``"past"`` (asks about earlier conversation), ``"question"`` or ``"other"`` (an instruction)."""
    if asks_about_the_past(prompt):
        return "past"
    return "question" if QUESTION_RE.search((prompt or "").strip()) else "other"


def select_excerpts(cfg: Config, archive: TurnArchive, query: str,
                    eligible: Callable[[Dict[str, Any]], bool] = lambda e: True,
                    exclude: Iterable[str] = ()) -> Tuple[List[Dict[str, Any]], str]:
    """Excerpts of ``archive`` to quote for ``query`` and the prompt's kind (:func:`recall_kind`).

    A prompt about the past or a question gets ``deep_budget``; an instruction gets ``recall_budget``.
    Each excerpt matches at least two words of the prompt (one for a prompt about the past), and for
    an instruction one of them must be a distinctive word, so "show me the results" quotes nothing."""
    kind = recall_kind(query)
    budget = cfg.recall_budget if kind == "other" else cfg.deep_budget
    hits = archive.search(query, budget, eligible=eligible, exclude=exclude,
                          min_terms=1 if kind == "past" else 2, need_rare=kind == "other")
    return hits, kind


def _excerpt_label(e: Dict[str, Any], session_id: str) -> str:
    who = "you" if e.get("r") == "user" else "Claude"
    when = str(e.get("w") or "")[:10]
    other = "" if e.get("s") == session_id else ", earlier session"
    return f"{who}{', ' + when if when else ''}{other}"


def _load_state(spath: str) -> Dict[str, Any]:
    state = _read_json(spath, {})
    if not isinstance(state, dict):
        state = {}
    for name in ("shown", "excerpts"):
        if not isinstance(state.get(name), list):
            state[name] = []
    return state


def mark_compacted(cfg: Config, payload: Dict[str, Any]) -> None:
    """PreCompact: everything in the transcript so far leaves Claude's context, so it may be quoted."""
    transcript = str(payload.get("transcript_path") or "")
    if not transcript or not os.path.exists(transcript):
        return
    session_id = str(payload.get("session_id") or "")
    paths = Paths.of(cfg, scope_id(cfg, payload.get("cwd") or "", session_id))
    spath = _session_path(paths, session_id)
    state = _load_state(spath)
    state["compacted"] = os.path.getsize(transcript)
    state["excerpts"] = []                        # quoted before the compaction: gone with it
    _write_json(spath, state)


def inject(cfg: Config, payload: Dict[str, Any], event: str) -> Optional[str]:
    """Build the additionalContext for SessionStart / UserPromptSubmit (None = nothing to add)."""
    t0 = time.perf_counter()
    session_id = str(payload.get("session_id") or "")
    paths = Paths.of(cfg, scope_id(cfg, payload.get("cwd") or "", session_id))
    spath = _session_path(paths, session_id)
    state = _load_state(spath)
    if event == "session-start":
        _prune_sessions(paths)
        state["shown"] = []                       # a new context: show the memory again
        state["excerpts"] = []
    if cfg.inject == "off" or (cfg.inject == "session" and event != "session-start"):
        return None
    has_memory = os.path.exists(paths.memory)
    has_archive = cfg.recall and bool(paths.archive) and os.path.exists(paths.archive)
    if not has_memory and not has_archive:
        log_event(paths, {"event": event, "session": session_id, "ms": _ms(t0), "active": 0, "sent_lines": 0})
        return None
    query = prompt_text(str(payload.get("prompt") or "")) if event == "prompt" else ""
    if event == "prompt" and not query:                # a background-task notice, not the person
        log_event(paths, {"event": event, "session": session_id, "ms": _ms(t0), "skipped": "not a prompt"})
        return None
    lines: List[str] = []
    info: Dict[str, Any] = {"event": event, "session": session_id, "query_chars": len(query)}
    active = 0
    fresh: List[str] = []
    if has_memory:
        mem = load_memory(cfg, paths)
        res = mem.select(query)
        lines = [ln for ln in res.text.splitlines() if ln.strip()]
        active = len(mem.all_patches)
        info.update(active=active, selected_lines=len(lines), selection_tokens=res.tokens, budget=res.budget,
                    criticals=res.active_criticals, criticals_omitted=len(res.omitted_criticals))
    seen = set(state["shown"]) if cfg.dedupe else set()
    fresh = [ln for ln in lines if _line_hash(ln) not in seen]
    info["sent_lines"] = len(fresh)
    quoted: List[str] = []
    if has_archive and query:
        compacted = int(state.get("compacted", 0) or 0)

        def eligible(e: Dict[str, Any]) -> bool:      # only what Claude no longer has in context
            if "<task-notification>" in e.get("x", ""):  # archived before notices were skipped
                return False
            return e.get("s") != session_id or int(e.get("o", 0)) <= compacted

        hits, kind = select_excerpts(cfg, TurnArchive(paths.archive), query, eligible,
                                     state["excerpts"] if cfg.dedupe else ())
        deep = kind != "other"
        quoted = render_excerpts(hits, lambda e: _excerpt_label(e, session_id))
        info.update(deep=deep, kind=kind, excerpts=len(hits))
        if cfg.dedupe and hits:
            state["excerpts"] = state["excerpts"] + [e["id"] for e in hits]
    block = None
    if fresh or quoted:
        body = list(fresh)
        if quoted:
            body += ["", EXCERPT_HEADER, *quoted]
        block = render_block(body, active=active, repeated=len(lines) - len(fresh))
        info["sent_tokens"] = count_tokens(block)
        if quoted:
            info["excerpt_tokens"] = count_tokens("\n".join(quoted))
        if cfg.dedupe:
            state["shown"] = sorted(seen | {_line_hash(ln) for ln in fresh})
    else:
        info["sent_tokens"] = 0
    try:
        _write_json(spath, state)
    except OSError:
        pass
    info["ms"] = _ms(t0)
    log_event(paths, info)
    return block


def _ms(t0: float) -> int:
    return int((time.perf_counter() - t0) * 1000)


# =========================================================================== extraction
def _counters(mem: DSPMMemory) -> Dict[str, int]:
    st = mem.stats
    return {k: int(st[k] or 0) for k in ("llm_calls", "llm_errors", "prompt_tokens", "completion_tokens",
                                         "conversation_tokens", "revisions", "active_patches")}


def run_worker(cfg: Config, transcript: str, session_id: str, cwd: str, until: Optional[int],
               llm_client: Any = None, force: bool = False) -> Dict[str, Any]:
    """Extract the turns added to ``transcript`` since the last run.  Returns the logged event.

    Without ``force``, fewer than ``cfg.min_pending`` new turns are left for a later run (the
    cursor does not move), so turns are extracted in batches instead of one call per Stop."""
    t0 = time.perf_counter()
    paths = Paths.of(cfg, scope_id(cfg, cwd, session_id))
    info: Dict[str, Any] = {"event": "extract", "session": session_id}
    if force:
        info["forced"] = True
    try:
        with FileLock(paths.lock, cfg.lock_timeout):
            info["lock_wait_ms"] = _ms(t0)
            cursors = _read_json(paths.cursor, {})
            if not isinstance(cursors, dict):
                cursors = {}
            key = os.path.normcase(os.path.abspath(transcript))
            if cfg.recall:
                info["archived"] = archive_new_turns(cfg, paths, transcript, session_id, cursors, until)
                _write_json(paths.cursor, cursors)
            start = int(cursors.get(key, 0) or 0)
            if start > os.path.getsize(transcript):
                start = 0                                    # transcript was rewritten
            turns, end = read_turns(transcript, start, until)
            if not cfg.extract_assistant:
                turns = [t for t in turns if t[0] == "user"]
            if len(turns) > cfg.max_turns:
                turns = turns[:cfg.max_turns]
                end = turns[-1][2]
                info["deferred"] = True
            if cfg.split_long and any(len(t[1]) > cfg.max_turn_chars for t in turns):
                parts = split_long_turns(turns, cfg.max_turn_chars)
                info["split_parts"] = len(parts) - len(turns)
                turns = parts
            try:
                mem = load_memory(cfg, paths)
            except CorruptMemoryError as exc:
                broken = paths.memory + f".corrupt-{int(time.time())}"
                os.replace(paths.memory, broken)
                info["corrupt_memory_moved_to"] = broken
                info["corrupt_error"] = str(exc)[:200]
                mem = new_memory(cfg)
            pending = mem.failed_turns
            if not turns and not pending:
                cursors[key] = end
                _write_json(paths.cursor, cursors)
                info.update(turns=0, ms=_ms(t0))
                return info
            if not force and not pending and len(turns) < cfg.min_pending:
                info.update(turns=0, waiting=len(turns), ms=_ms(t0))     # batch them with later turns
                log_event(paths, info)
                return info
            mem.set_llm_client(llm_client if llm_client is not None else build_client(cfg))
            before = _counters(mem)
            n_patches_before = len(mem.patches(include_history=True))
            errors_before = len(mem.error_log)
            revisions_before = len(mem.revision_log)
            t_llm = time.perf_counter()
            if pending:
                mem.retry_failed_turns()
            if turns:
                mem.add_turns([(role, text) for role, text, _ in turns], batch_turns=cfg.batch_turns)
            llm_ms = _ms(t_llm)
            mem.save(paths.memory)
            cursors[key] = end
            _write_json(paths.cursor, cursors)
            after = _counters(mem)
            client = mem.llm_client
            info.update(
                turns=len(turns), user_turns=sum(1 for t in turns if t[0] == "user"),
                retried=len(pending), turn_chars=sum(len(t[1]) for t in turns),
                model=f"{getattr(client, 'provider', '?')}/{getattr(client, 'model', '?')}",
                new_patches=len(mem.patches(include_history=True)) - n_patches_before,
                **{k: after[k] - before[k] for k in ("llm_calls", "llm_errors", "prompt_tokens",
                                                       "completion_tokens", "conversation_tokens", "revisions")},
                active=after["active_patches"], failed_turns=len(mem.failed_turns),
                required_budget=mem.required_budget(), llm_ms=llm_ms,
                revision_events=[{k: e.get(k) for k in ("type", "old", "new", "text", "reason")}
                                 for e in mem.revision_log[revisions_before:]
                                 if e.get("type") in ("superseded", "cancelled", "withdrawal_recorded")][:20],
                problems=[{k: e.get(k) for k in ("type", "error", "message", "turn_index")}
                          for e in mem.error_log[errors_before:]][:20],
            )
    except Exception as exc:                                # never let a hook break the chat
        info.update(error=f"{type(exc).__name__}: {str(exc)[:300]}")
    info["ms"] = _ms(t0)
    log_event(paths, info)
    return info


def spawn_worker(cfg: Config, transcript: str, session_id: str, cwd: str, until: int,
                 force: bool = False) -> None:
    env = dict(os.environ)
    env["DSPM_HOOK_HOME"] = cfg.home                  # the worker reads the same config and memory
    env["PYTHONPATH"] = PKG_PARENT + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    cmd = [sys.executable, "-m", "dspm.claude_hook", "worker", "--transcript", transcript,
           "--session", session_id, "--cwd", cwd, "--until", str(until)] + (["--force"] if force else [])
    kw: Dict[str, Any] = dict(stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL, close_fds=True, env=env, cwd=PKG_PARENT)
    if os.name == "nt":
        flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
        try:                                          # outlive the hook's job object if allowed
            subprocess.Popen(cmd, creationflags=flags | 0x01000000, **kw)   # CREATE_BREAKAWAY_FROM_JOB
        except OSError:
            subprocess.Popen(cmd, creationflags=flags, **kw)
    else:
        subprocess.Popen(cmd, start_new_session=True, **kw)


def on_stop(cfg: Config, payload: Dict[str, Any], *, force: bool = False, foreground: bool = False,
            event: str = "stop") -> None:
    """Stop / PreCompact / SessionEnd: extract the new turns (``force``: however few there are)."""
    if not cfg.extract:
        return
    transcript = str(payload.get("transcript_path") or "")
    if not transcript or not os.path.exists(transcript):
        return
    session_id = str(payload.get("session_id") or "")
    cwd = str(payload.get("cwd") or os.getcwd())
    until = os.path.getsize(transcript)
    if cfg.background and not foreground:
        spawn_worker(cfg, transcript, session_id, cwd, until, force=force)
        log_event(Paths.of(cfg, scope_id(cfg, cwd, session_id)),
                  {"event": event, "session": session_id, "spawned": True})
    else:
        run_worker(cfg, transcript, session_id, cwd, until, force=force)


# =========================================================================== report
def _pct(values: List[int], q: float) -> int:
    if not values:
        return 0
    values = sorted(values)
    return values[min(len(values) - 1, int(round(q * (len(values) - 1))))]


def report(cfg: Config, cwd: str, session_id: str = "", events: int = 8, out: Any = None) -> str:
    paths = Paths.of(cfg, scope_id(cfg, cwd, session_id))
    rows = []
    try:
        with open(paths.log, "r", encoding="utf-8") as fh:
            for line in fh:
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    pass
    except OSError:
        pass
    lines: List[str] = [f"DSPM hook report  ({paths.memory})", ""]
    if os.path.exists(paths.memory):
        mem = load_memory(cfg, paths)
        st = mem.stats
        by_type = ", ".join(f"{k} {v}" for k, v in st["by_type"].items() if v) or "none"
        lines += ["Memory",
                  f"  turns stored        {st['turns']}  (conversation text: {st['conversation_tokens']} tokens)",
                  f"  active items        {st['active_patches']}  ({by_type})",
                  f"  history             {st['superseded_patches']} superseded, {st['cancelled_patches']} cancelled",
                  f"  rules need          {st['required_budget']} tokens  (budget {cfg.budget})",
                  f"  failed turns        {st['failed_turns']}  conflicts {st['conflicts']}", ""]
    else:
        lines += ["Memory: none yet (nothing extracted for this folder)", ""]
    if paths.archive and os.path.exists(paths.archive):
        arch = TurnArchive(paths.archive)
        lines += ["Archive (for quoting earlier turns)",
                  f"  excerpts            {len(arch)}  ({sum(int(e.get('n', 0)) for e in arch.entries)} tokens, "
                  f"{len({e.get('s') for e in arch.entries})} session(s)), {paths.archive}", ""]
    inj = [r for r in rows if r.get("event") in ("prompt", "session-start") and "ms" in r]
    if inj:
        sent = [int(r.get("sent_tokens", 0)) for r in inj]
        full = [int(r.get("selection_tokens", 0)) for r in inj]
        ms = [int(r["ms"]) for r in inj]
        lines += ["Injection (UserPromptSubmit / SessionStart, no LLM call)",
                  f"  events              {len(inj)}  ({sum(1 for s in sent if s)} sent memory)",
                  f"  latency             median {_pct(ms, .5)} ms, p95 {_pct(ms, .95)} ms, max {max(ms)} ms",
                  f"  tokens sent         {sum(sent)} total, {sum(sent) // max(len(inj), 1)} per prompt",
                  f"  saved by dedupe     {max(sum(full) - sum(sent), 0)} tokens (lines already in the chat)"]
        quoted = [r for r in inj if r.get("excerpts")]
        if quoted:
            lines.append(f"  excerpts quoted     {sum(int(r['excerpts']) for r in quoted)} in {len(quoted)} prompts "
                         f"({sum(int(r.get('excerpt_tokens', 0)) for r in quoted)} tokens; "
                         f"{sum(1 for r in quoted if r.get('deep'))} questions about the past)")
        lines.append("")
    ext = [r for r in rows if r.get("event") == "extract"]
    if ext:
        ok = [r for r in ext if "error" not in r and r.get("turns")]
        turns = sum(int(r.get("turns", 0)) for r in ok)
        llm_ms = sum(int(r.get("llm_ms", 0)) for r in ok)
        ptok = sum(int(r.get("prompt_tokens", 0)) for r in ok)
        ctok = sum(int(r.get("completion_tokens", 0)) for r in ok)
        conv = sum(int(r.get("conversation_tokens", 0)) for r in ok)
        models = sorted({r.get("model") for r in ok if r.get("model")})
        lines += ["Extraction (Stop hook, background)",
                  f"  runs                {len(ext)}  ({len(ok)} with new turns, "
                  f"{sum(1 for r in ext if 'error' in r)} errors)",
                  f"  turns extracted     {turns}  ({sum(int(r.get('user_turns', 0)) for r in ok)} user)"
                  f"  model {', '.join(models) or '-'}",
                  f"  time                {llm_ms / max(turns, 1) / 1000:.1f} s per turn",
                  f"  LLM tokens          {ptok} prompt + {ctok} completion "
                  f"({(ptok + ctok) // max(turns, 1)} per turn, {sum(int(r.get('llm_calls', 0)) for r in ok)} calls)",
                  f"  items               {sum(int(r.get('new_patches', 0)) for r in ok)} stored, "
                  f"{sum(int(r.get('revisions', 0)) for r in ok)} revisions",
                  f"  conversation read   {conv} tokens", ""]
        revs = [e for r in ext for e in (r.get("revision_events") or [])]
        if revs:
            lines.append("Recent revisions")
            for e in revs[-6:]:
                if e.get("type") == "withdrawal_recorded":
                    lines.append(f"  withdrawn   {str(e.get('text'))[:90]}")
                else:
                    lines.append(f"  {e.get('type'):11s} {str(e.get('old'))[:60]!r} -> {str(e.get('new'))[:60]!r}")
            lines.append("")
        probs = [(r.get("ts"), p) for r in ext for p in (r.get("problems") or [])]
        errs = [(r.get("ts"), r["error"]) for r in ext if "error" in r]
        if probs or errs:
            lines.append("Recent problems")
            for ts, e in errs[-3:]:
                lines.append(f"  {ts}  {e}")
            for ts, p in probs[-5:]:
                lines.append(f"  {ts}  {p.get('type')}  {p.get('error') or ''} {str(p.get('message') or '')[:100]}")
            lines.append("")
    if rows:
        lines.append(f"Last {min(events, len(rows))} events")
        for r in rows[-events:]:
            extra = {k: r[k] for k in ("ms", "turns", "sent_lines", "sent_tokens", "new_patches", "revisions",
                                       "error") if k in r}
            lines.append(f"  {r.get('ts')}  {r.get('event'):13s} {extra}")
    text = "\n".join(lines)
    print(text, file=out or sys.stdout)
    return text


# =========================================================================== entry point
def _read_payload() -> Dict[str, Any]:
    raw = sys.stdin.buffer.read() if hasattr(sys.stdin, "buffer") else sys.stdin.read().encode("utf-8")
    try:
        data = json.loads(raw.decode("utf-8-sig") or "{}")
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


def _emit(event_name: str, context: str) -> None:
    out = json.dumps({"hookSpecificOutput": {"hookEventName": event_name, "additionalContext": context}})
    sys.stdout.write(out)                 # ensure_ascii: safe on any console code page
    sys.stdout.flush()


HOOK_MARKERS = ("dspm.claude_hook", "claude_hook.py")   # how our entries are recognised in settings.json


def _installed_package() -> bool:
    """True when a fresh interpreter, started outside this folder, imports this same package."""
    probe = "import os, dspm; print(os.path.dirname(os.path.abspath(dspm.__file__)))"
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    try:
        out = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, timeout=30,
                             cwd=tempfile.gettempdir(), env=env)
    except (OSError, subprocess.SubprocessError):
        return False
    here = os.path.normcase(os.path.dirname(os.path.abspath(__file__)))
    return out.returncode == 0 and os.path.normcase(out.stdout.strip()) == here


def hook_launcher() -> str:
    """The command prefix Claude Code runs: ``python -m dspm.claude_hook`` for an installed
    package, else this checkout's ``scripts/claude_hook.py`` (works without installing)."""
    exe = sys.executable.replace("\\", "/")
    script = os.path.join(PKG_PARENT, "scripts", "claude_hook.py")
    if not os.path.exists(script) or _installed_package():
        return f'"{exe}" -m dspm.claude_hook'
    return f'"{exe}" "{script.replace(chr(92), "/")}"'


def settings_snippet(launcher: Optional[str] = None) -> Dict[str, Any]:
    prefix = launcher or hook_launcher()

    def hook(arg: str, timeout: int) -> Dict[str, Any]:
        return {"type": "command", "command": f"{prefix} {arg}", "timeout": timeout}

    return {"hooks": {
        "SessionStart": [{"hooks": [hook("session-start", 15)]}],
        "UserPromptSubmit": [{"hooks": [hook("prompt", 15)]}],
        "Stop": [{"hooks": [hook("stop", 30)]}],
        "PreCompact": [{"hooks": [hook("pre-compact", 120)]}],
        "SessionEnd": [{"hooks": [hook("session-end", 30)]}],
    }}


def _setup_debug(cfg: Config) -> None:
    if not cfg.debug:
        logging.getLogger("dspm").setLevel(logging.ERROR)
        return
    os.makedirs(os.path.join(cfg.home, "logs"), exist_ok=True)
    handler = logging.FileHandler(os.path.join(cfg.home, "logs", "debug.log"), encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(process)d %(name)s %(levelname)s %(message)s"))
    root = logging.getLogger("dspm")
    root.addHandler(handler)
    root.setLevel(logging.DEBUG)


def safe_console() -> None:
    """Never crash on a character the console cannot show (Windows cp1252 and "\u2192", say):
    such characters print as "?" instead."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError, OSError):
            pass


def main(argv: Optional[Sequence[str]] = None) -> int:
    safe_console()
    parser = argparse.ArgumentParser(prog="dspm-claude-hook", description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("session-start", "prompt", "stop", "pre-compact", "session-end", "settings"):
        sub.add_parser(name)
    w = sub.add_parser("worker")
    w.add_argument("--transcript", required=True)
    w.add_argument("--session", default="")
    w.add_argument("--cwd", default="")
    w.add_argument("--until", type=int, default=None)
    w.add_argument("--force", action="store_true")
    r = sub.add_parser("report")
    r.add_argument("--cwd", default=os.getcwd())
    r.add_argument("--session", default="")
    r.add_argument("--events", type=int, default=8)
    s = sub.add_parser("show")
    s.add_argument("query", nargs="?", default="")
    s.add_argument("--cwd", default=os.getcwd())
    s.add_argument("--session", default="")
    z = sub.add_parser("reset")
    z.add_argument("--cwd", default=os.getcwd())
    z.add_argument("--session", default="")
    z.add_argument("--yes", action="store_true")
    args = parser.parse_args(argv)
    cfg = Config.load()
    _setup_debug(cfg)

    if args.cmd in ("session-start", "prompt", "stop", "pre-compact", "session-end"):
        payload: Dict[str, Any] = {}
        try:
            payload = _read_payload()
            if args.cmd == "stop":
                on_stop(cfg, payload)
            elif args.cmd == "pre-compact":
                mark_compacted(cfg, payload)
                on_stop(cfg, payload, force=True, foreground=True, event=args.cmd)
            elif args.cmd == "session-end":
                on_stop(cfg, payload, force=True, event=args.cmd)
            else:
                block = inject(cfg, payload, args.cmd)
                if block:
                    _emit("SessionStart" if args.cmd == "session-start" else "UserPromptSubmit", block)
        except Exception as exc:                            # never block or break the chat
            paths = Paths.of(cfg, scope_id(cfg, str(payload.get("cwd") or ""), str(payload.get("session_id") or "")))
            log_event(paths, {"event": args.cmd, "error": f"{type(exc).__name__}: {str(exc)[:300]}",
                              "trace": traceback.format_exc(limit=4)[-800:]})
        return 0
    if args.cmd == "worker":
        run_worker(cfg, args.transcript, args.session, args.cwd or os.getcwd(), args.until, force=args.force)
        return 0
    if args.cmd == "report":
        report(cfg, args.cwd, args.session, args.events)
        return 0
    if args.cmd == "show":
        paths = Paths.of(cfg, scope_id(cfg, args.cwd, args.session))
        has_archive = cfg.recall and bool(paths.archive) and os.path.exists(paths.archive)
        if not os.path.exists(paths.memory) and not has_archive:
            print("(no memory yet for this folder)")
            return 0
        if os.path.exists(paths.memory):
            res = load_memory(cfg, paths).select(args.query)
            print(res.text or "(memory is empty)")
            print(f"\n-- {res.tokens}/{res.budget} tokens, {len(res.items)} lines, mode {res.mode}")
        if has_archive and args.query:
            hits, kind = select_excerpts(cfg, TurnArchive(paths.archive), args.query)
            print(f"\n{EXCERPT_HEADER}" if hits else "\n(no excerpts match this prompt)")
            for line in render_excerpts(hits, lambda e: _excerpt_label(e, "")):
                print(line)
            budget = cfg.recall_budget if kind == "other" else cfg.deep_budget
            used = sum(int(e.get("n") or 0) for e in hits)
            print(f"-- excerpts as a new chat in this folder would get them: {len(hits)}, about {used}/{budget} "
                  f"tokens, prompt kind {kind}")
        return 0
    if args.cmd == "reset":
        paths = Paths.of(cfg, scope_id(cfg, args.cwd, args.session))
        targets = [p for p in (paths.memory, paths.cursor, paths.log, paths.archive) if p and os.path.exists(p)]
        if not args.yes:
            print("Would delete:\n  " + "\n  ".join(targets or ["(nothing)"]) + "\nRun again with --yes.")
            return 1
        for p in targets:
            os.remove(p)
        print(f"deleted {len(targets)} file(s)")
        return 0
    if args.cmd == "settings":
        print(json.dumps(settings_snippet(), indent=2))
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
