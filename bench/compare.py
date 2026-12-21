#!/usr/bin/env python3
"""Compare DSPM with an LLM rolling summary and Top-K retrieval under the same token budget.

Memory systems (all limited to the same context budget, counted with dspm's token counter):

* dspm     DSPMMemory as the Claude Code hook configures it: one extraction call per turn,
           prioritize budget policy, query-aware selection.
* summary  rolling LLM summary: after every turn the model rewrites a running summary
           (capped at the budget) from the old summary, the previous turn and the new turn.
           One LLM call per turn, the same as DSPM.
* topk     Top-K retrieval: turns are cut into chunks of about 100 tokens and ranked with
           BM25 against the question; the best chunks that fit the budget are shown in
           conversation order.  No LLM calls while ingesting.
* recent   reference: the last turns of the conversation that fit the budget.
* full     reference, opt-in: the whole conversation with no budget.

Window systems (the budget is then the size of the whole history part of the prompt, "window"):

* hybrid     HybridMemory: DSPM memory of the oldest turns (frozen between checkpoints) + the recent
             turns word for word.  Below the window it is the full history, unchanged.
* compact    the same layout with a rolling LLM summary instead of DSPM memory (what a compaction does).
* topk_tail  the same layout with BM25 chunks of the older turns instead of DSPM memory.

DSPM uses batched extraction (--dspm-batch turns per call, default 8) and the grouped layout
(--dspm-layout) unless told otherwise.

Datasets

* multiwoz  MultiWOZ 2.2 test dialogues (bench/data/multiwoz22_test_60.json: 30 dialogues where
            the user changes a value, 30 without).  After each dialogue the answering model
            reads the memory and outputs the user's final requirements as slot JSON, scored
            against the gold belief state: slot recall, slot precision, joint goal accuracy
            (every slot right, nothing extra) and stale values (an outdated value given).
* long      long multi-session chats from bench/long_chats.py with answer-keyed questions
            about the final state (facts, changed values, cancelled items, exact identifiers).

The same model answers for every system, with the same prompt; DSPM additionally gets its
fixed tag legend (as the hook sends it).  Every LLM reply is cached in bench/results/cache,
so an interrupted run resumes for free and a rerun is reproducible.

    PowerShell:  $env:GROQ_API_KEY = "gsk_..."
                 python bench/compare.py --dataset multiwoz -n 20
                 python bench/compare.py --dataset long
                 python bench/compare.py --dataset all

Groq keys: one per line in ~/.groq_keys (or --keys-file).  They are used in order and the client moves to
the next key when one is rate limited.  Finished replies are cached, so a stopped run resumes where it left off.

Exit codes: 0 finished, 2 setup or provider error (partial results are still written).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import math
import os
import re
import shutil
import sys
import tempfile
import threading
import time
from collections import Counter, defaultdict
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, HERE)

from dspm import (BackendError, ChatResult, DSPMMemory, FatalBackendError, HybridMemory, JSONGenerationError,  # noqa: E402
                  RateLimitError, RequestTooLargeError, ResponseFormatUnsupported, RetryPolicy,
                  TransientBackendError, count_tokens, make_client)
from dspm.archive import TurnArchive  # noqa: E402
from dspm.claude_hook import Config as HookConfig, EXCERPT_HEADER, new_memory as hook_memory, render_block  # noqa: E402
from dspm.claude_hook import select_excerpts  # noqa: E402
from dspm.extractor import clip_turn  # noqa: E402
from multiwoz_eval import SKIP_VALUES, gold, load_dialogues  # noqa: E402

MWOZ_DATA = os.path.join(HERE, "data", "multiwoz22_test_60.json")
RESULTS = os.path.join(HERE, "results")
ALL_SYSTEMS = ("dspm", "summary", "topk", "recent", "full", "hybrid", "compact", "topk_tail", "topk_fill",
               "compact_hook", "compact_hook_recall")
DEFAULT_SYSTEMS = ("dspm", "summary", "topk", "recent")
WINDOW_SYSTEMS = ("hybrid", "compact", "topk_tail", "topk_fill")
DSPM_BATCH = 8                 # turns per extraction call (--dspm-batch)
DSPM_LAYOUT = "grouped"        # --dspm-layout
WINDOW_KEEP, WINDOW_MEMORY = 0.4, 0.4     # share of the window kept verbatim / given to the memory
HYBRID_RECALL = "off"          # --hybrid-recall: HybridMemory's question-aware recall (off, memory, turns, both)
HYBRID_RESERVE = 0.0           # --hybrid-recall-reserve: share of the window checkpoints keep free for it
MAX_TURN_CHARS = 8000          # same clipping as the Claude Code hook
REASONING_HEADROOM = 1024      # reasoning models spend completion tokens on thinking before the reply
SYSTEM_LABELS = {"dspm": "DSPM", "summary": "LLM summary", "topk": "Top-K (BM25)",
                 "recent": "Recent window", "full": "Full history",
                 "hybrid": "DSPM hybrid", "compact": "Summary + recent turns",
                 "topk_tail": "Top-K + recent turns", "topk_fill": "Top-K + recent turns, filling the window",
                 "compact_hook": "Summary + recent turns + DSPM hook memory",
                 "compact_hook_recall": "Summary + recent turns + DSPM hook memory and quoted turns"}


KEYS_FILE = os.path.join(os.path.expanduser("~"), ".groq_keys")


def load_keys_file(path: str) -> int:
    """Load Groq keys (one per line, '#' starts a comment) into GROQ_API_KEY, _2, _3 ... (at most ten).

    The file replaces GROQ_API_KEY* variables already set, so a run uses exactly the file's keys, in order.
    A missing or empty file changes nothing and returns 0.
    """
    if not path or not os.path.exists(path):
        return 0
    with open(path, encoding="utf-8") as fh:
        keys = [ln.strip() for ln in fh if ln.strip() and not ln.lstrip().startswith("#")]
    if not keys:
        return 0
    keys = keys[:10]
    for name in [n for n in os.environ if n == "GROQ_API_KEY" or re.fullmatch(r"GROQ_API_KEY_\d+", n)]:
        del os.environ[name]
    for i, key in enumerate(keys, 1):
        os.environ["GROQ_API_KEY" if i == 1 else f"GROQ_API_KEY_{i}"] = key
    return len(keys)


class Abort(Exception):
    """The provider refused (quota or auth): stop the run, keep what is finished.

    ``partial`` holds the results finished before the stop (set by the runners)."""

    partial: Optional[list] = None


# Errors the memory systems recover from (DSPM retries without JSON mode, shrinks the request, or
# skips the turn).  They are cached like replies, so a cached run replays exactly the same path.
REPLAYED_ERRORS = {cls.__name__: cls for cls in (JSONGenerationError, RequestTooLargeError,
                                                  ResponseFormatUnsupported, TransientBackendError)}


def _rebuild_error(rec: dict) -> BackendError:
    cls = REPLAYED_ERRORS[rec["error"]]
    if cls is JSONGenerationError:
        return cls(rec.get("message", ""), rec.get("status_code"), rec.get("provider_message", ""),
                   failed_generation=rec.get("failed_generation", ""))
    return cls(rec.get("message", ""), rec.get("status_code"), rec.get("provider_message", ""))


# =========================================================================== LLM client with cache
class CachedClient:
    """Wraps a dspm chat client: disk cache keyed by the full request, abort on quota/auth errors.

    Replies and recoverable errors (:data:`REPLAYED_ERRORS`) are cached; rate limits and fatal errors
    (auth, unknown model, ...) stop the run with :class:`Abort` and are not cached, so a rerun retries them.
    """

    def __init__(self, inner: Any, cache_path: Optional[str], variant: str = "",
                 max_new_calls: Optional[int] = None):
        self.inner = inner
        self.variant = variant              # request settings that change replies (e.g. reasoning effort)
        self.max_new_calls = max_new_calls
        self.started = 0
        self.provider = getattr(inner, "provider", "?")
        self.model = getattr(inner, "model", "?")
        self.supports_json_mode = getattr(inner, "supports_json_mode", True)
        self.cache_path = cache_path
        self.cache: Dict[str, dict] = {}
        self.hits = self.misses = 0
        self.aborted: Optional[BaseException] = None
        self._lock = threading.Lock()
        if cache_path and os.path.exists(cache_path):
            with open(cache_path, encoding="utf-8") as fh:
                for line in fh:
                    try:
                        rec = json.loads(line)
                        if rec.get("error") and rec["error"] not in REPLAYED_ERRORS:
                            continue
                        self.cache[rec["key"]] = rec
                    except (ValueError, KeyError, AttributeError):
                        continue

    def _key(self, messages: List[dict], kw: dict) -> str:
        blob = json.dumps({"model": self.model, "variant": self.variant, "messages": messages,
                           "params": {k: kw.get(k) for k in ("temperature", "max_tokens", "json_mode")}},
                          sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def complete(self, messages: List[dict], **kw: Any) -> ChatResult:
        key = self._key(messages, kw)
        with self._lock:
            rec = self.cache.get(key)
            if rec is not None:
                self.hits += 1
                if rec.get("error"):
                    raise _rebuild_error(rec)
                return ChatResult(content=rec["content"], usage=dict(rec.get("usage") or {}),
                                  model=self.model, finish_reason=rec.get("finish_reason"))
            if self.aborted is not None:
                raise Abort(str(self.aborted))
            if self.max_new_calls is not None and self.started >= self.max_new_calls:
                self.aborted = RuntimeError(f"reached --max-new-calls {self.max_new_calls}")
                raise Abort(str(self.aborted))
            self.started += 1
        try:
            res = self.inner.complete(messages, **kw)
        except tuple(REPLAYED_ERRORS.values()) as exc:          # recoverable: cache it, let the caller handle it
            self._store({"key": key, "error": type(exc).__name__, "message": str(exc),
                         "status_code": exc.status_code, "provider_message": exc.provider_message,
                         "failed_generation": getattr(exc, "failed_generation", "")})
            raise
        except (RateLimitError, FatalBackendError) as exc:
            with self._lock:
                self.aborted = exc
            raise Abort(f"{type(exc).__name__}: {exc}") from exc
        self._store({"key": key, "content": res.content, "usage": dict(res.usage or {}),
                     "finish_reason": res.finish_reason})
        return res

    def _store(self, rec: dict) -> None:
        with self._lock:
            self.misses += 1
            self.cache[rec["key"]] = rec
            if self.cache_path:
                with open(self.cache_path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    async def acomplete(self, messages: List[dict], **kw: Any) -> ChatResult:
        return self.complete(messages, **kw)


def _usage_tokens(res: ChatResult) -> Tuple[int, int]:
    u = res.usage or {}
    return int(u.get("prompt_tokens") or 0), int(u.get("completion_tokens") or 0)


# =========================================================================== token helpers
def clip_tokens(text: str, budget: int, keep: str = "head") -> str:
    """Cut text to at most ``budget`` tokens, at a word boundary (keep the head or the tail)."""
    if budget <= 0 or not text:
        return ""
    if count_tokens(text) <= budget:
        return text
    words = text.split(" ")
    lo, hi = 0, len(words)
    while lo < hi:                                   # largest word count that fits
        mid = (lo + hi + 1) // 2
        part = " ".join(words[:mid] if keep == "head" else words[-mid:])
        if count_tokens(part) <= budget:
            lo = mid
        else:
            hi = mid - 1
    return " ".join(words[:lo] if keep == "head" else words[-lo:]) if lo else ""


# =========================================================================== memory systems
class MemorySystem:
    name = "base"
    preamble = ""                 # extra reading instructions given to the answering model

    def __init__(self, budget: int):
        self.budget = budget
        self.llm_calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.failed_turns = 0
        self.ingest_seconds = 0.0

    def add_turn(self, role: str, text: str) -> None:
        raise NotImplementedError

    def ingest(self, turns: Sequence[Tuple[str, str]]) -> None:
        t0 = time.perf_counter()
        for role, text in turns:
            self.add_turn(role, text)
        self.ingest_seconds += time.perf_counter() - t0

    def context(self, query: str) -> str:
        raise NotImplementedError

    def cost(self) -> dict:
        return {"llm_calls": self.llm_calls, "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens, "failed_turns": self.failed_turns,
                "ingest_seconds": round(self.ingest_seconds, 2)}


class DSPMSystem(MemorySystem):
    name = "dspm"

    def __init__(self, budget: int, client: Any):
        super().__init__(budget)
        self.mem = DSPMMemory(budget=budget, llm_client=client, on_budget_too_small="prioritize",
                              on_extraction_error="skip", history_limit=12, recent_turns=2,
                              max_turn_chars=MAX_TURN_CHARS, layout=DSPM_LAYOUT)
        self.preamble = self.mem.get_tag_legend()

    def add_turn(self, role: str, text: str) -> None:
        self.mem.add_turn(role, text)

    def ingest(self, turns: Sequence[Tuple[str, str]]) -> None:
        t0 = time.perf_counter()
        self.mem.add_turns(list(turns), batch_turns=DSPM_BATCH)
        self.ingest_seconds += time.perf_counter() - t0

    def context(self, query: str) -> str:
        return self.mem.select(query).text

    def cost(self) -> dict:
        s = self.mem.stats
        out = super().cost()
        out.update(llm_calls=s["llm_calls"], prompt_tokens=s["prompt_tokens"],
                   completion_tokens=s["completion_tokens"], failed_turns=s["failed_turns"],
                   items=s["active_patches"], revisions=s["revisions"])
        return out


SUMMARY_SYSTEM = """You maintain the long-term memory of a conversation between a user and an AI assistant, as one compact summary.
You receive the current summary, the previous turn (for reference only) and the newest turn. Reply with the updated summary.
- Keep every durable fact: requirements, preferences, constraints, decisions, names, numbers with units, dates, times, identifiers and commands (exactly as written).
- When the newest turn changes, corrects or cancels something, update or remove it so the summary states only what is true now.
- Leave out greetings, filler and explanations that will not matter later.
- Hard limit: {words} words. Reply with the summary text only."""


class SummarySystem(MemorySystem):
    name = "summary"

    def __init__(self, budget: int, client: Any):
        super().__init__(budget)
        self.client = client
        self.summary = ""
        self.prev: Optional[Tuple[str, str]] = None
        self.words = max(30, int(budget * 0.7))

    def add_turn(self, role: str, text: str) -> None:
        turn, _ = clip_turn(text, MAX_TURN_CHARS)
        prev = ""
        if self.prev is not None:
            prev = f"PREVIOUS TURN ({self.prev[0]}):\n{clip_turn(self.prev[1], 600)[0]}\n\n"
        user = (f"CURRENT SUMMARY:\n{self.summary or '(empty)'}\n\n{prev}"
                f"NEWEST TURN ({role}):\n{turn}\n\nUpdated summary:")
        messages = [{"role": "system", "content": SUMMARY_SYSTEM.format(words=self.words)},
                    {"role": "user", "content": user}]
        self.prev = (role, text)
        self.llm_calls += 1
        try:
            res = self.client.complete(messages, temperature=0.0,
                                       max_tokens=int(self.budget * 1.6) + 64 + REASONING_HEADROOM)
        except Abort:
            raise
        except BackendError:
            self.failed_turns += 1
            return
        p, c = _usage_tokens(res)
        self.prompt_tokens += p
        self.completion_tokens += c
        new = (res.content or "").strip()
        if new:
            self.summary = clip_tokens(new, self.budget)
        else:                                   # empty or cut-off reply: the old summary stays
            self.failed_turns += 1

    def context(self, query: str) -> str:
        return self.summary


_WORD = re.compile(r"[a-z0-9]+(?:[.\-:/][a-z0-9]+)*")
STOPWORDS = set("""a an the and or but if then else of to in on at by for with from as is are was were be been
being it its this that these those i you he she we they me my your our their what which who whom how when where
why do does did done has have had can could should would will shall may might must not no yes so than too very
just also about into over under again further once here there all any both each few more most other some such
only own same s t don now please let lets ok okay""".split())


def bm25_tokens(text: str) -> List[str]:
    return [w for w in _WORD.findall(text.lower()) if w not in STOPWORDS]


class TopKSystem(MemorySystem):
    """BM25 over ~100-token chunks of the raw turns; best chunks that fit the budget."""
    name = "topk"
    CHUNK_TOKENS = 100
    k1, b = 1.5, 0.75

    def __init__(self, budget: int):
        super().__init__(budget)
        self.chunks: List[dict] = []
        self.turn = 0
        self.last_k = 0

    def _split(self, text: str) -> List[str]:
        parts = re.split(r"(?<=[.!?])\s+|\n+", text.strip())
        out, cur = [], ""
        for part in (p.strip() for p in parts):
            if not part:
                continue
            cand = (cur + " " + part).strip()
            if cur and count_tokens(cand) > self.CHUNK_TOKENS:
                out.append(cur)
                cur = part
            else:
                cur = cand
        if cur:
            out.append(cur)
        return [clip_tokens(c, self.CHUNK_TOKENS * 2) for c in out]

    def add_turn(self, role: str, text: str) -> None:
        for piece in self._split(text):
            line = f"[turn {self.turn}, {role}] {piece}"
            self.chunks.append({"turn": self.turn, "line": line, "terms": Counter(bm25_tokens(piece)),
                                "tokens": count_tokens(line)})
        self.turn += 1

    def _scores(self, query: str) -> List[float]:
        q = set(bm25_tokens(query))
        n = len(self.chunks)
        if not q or not n:
            return [0.0] * n
        avgdl = sum(sum(c["terms"].values()) for c in self.chunks) / n or 1.0
        df = {t: sum(1 for c in self.chunks if t in c["terms"]) for t in q}
        scores = []
        for c in self.chunks:
            dl = sum(c["terms"].values()) or 1
            s = 0.0
            for t in q:
                f = c["terms"].get(t, 0)
                if f:
                    idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
                    s += idf * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / avgdl))
            scores.append(s)
        return scores

    def context(self, query: str) -> str:
        scores = self._scores(query)
        order = sorted(range(len(self.chunks)), key=lambda i: (-scores[i], -i))   # ties: newer first
        picked, used = [], 0
        for i in order:
            if scores[i] <= 0 and picked:
                break
            cost = self.chunks[i]["tokens"] + 1
            if used + cost <= self.budget:
                picked.append(i)
                used += cost
        self.last_k = len(picked)
        return "\n".join(self.chunks[i]["line"] for i in sorted(picked))


class RecentSystem(MemorySystem):
    name = "recent"

    def __init__(self, budget: int):
        super().__init__(budget)
        self.lines: List[str] = []

    def add_turn(self, role: str, text: str) -> None:
        self.lines.append(f"{role}: {text}")

    def context(self, query: str) -> str:
        out, used = [], 0
        for line in reversed(self.lines):
            cost = count_tokens(line) + 1
            if used + cost > self.budget:
                rest = clip_tokens(line, self.budget - used - 1, keep="tail")
                if rest:
                    out.append("... " + rest)
                break
            out.append(line)
            used += cost
        return "\n".join(reversed(out))


class FullSystem(RecentSystem):
    name = "full"

    def context(self, query: str) -> str:
        return "\n".join(self.lines)


class WindowSystem(MemorySystem):
    """Recent turns word for word + a compressed version of everything older, within ``budget`` tokens.

    Subclasses decide how the turns that no longer fit are kept (``_absorb``) and shown (``_older``).
    Checkpoints work as in HybridMemory: when the history is over the window, the oldest turns move
    until the recent ones take at most ``keep`` tokens."""

    HEADER = "Compressed notes on the earlier part of the conversation, then the recent turns word for word."
    MIN_RECENT = 2

    def __init__(self, budget: int):
        super().__init__(budget)
        self.keep = int(budget * WINDOW_KEEP)
        self.mem_budget = int(budget * WINDOW_MEMORY)
        self.turns: List[Tuple[str, str]] = []
        self.tok: List[int] = []
        self.cut = 0
        self.checkpoints = 0
        self.older_text = ""

    @staticmethod
    def _line(role: str, text: str) -> str:
        return f"{role}: {text}"

    def _older_tokens(self) -> int:
        return count_tokens(self.older_text) + 6 if self.cut else 0

    def add_turn(self, role: str, text: str) -> None:
        self.turns.append((role, text))
        self.tok.append(count_tokens(self._line(role, text)) + 4)
        if self._older_tokens() + sum(self.tok[self.cut:]) > self.budget and len(self.turns) - self.cut > self.MIN_RECENT:
            self._checkpoint()

    def _checkpoint(self) -> None:
        end, tail = self.cut, sum(self.tok[self.cut:])
        while end < len(self.turns) - self.MIN_RECENT and tail > self.keep:
            tail -= self.tok[end]
            end += 1
        if end == self.cut:
            return
        moved = self.turns[self.cut:end]
        self._absorb(moved)
        self.cut = end
        self.checkpoints += 1

    def _absorb(self, moved: Sequence[Tuple[str, str]]) -> None:
        raise NotImplementedError

    def _older(self, query: str) -> str:
        return self.older_text

    def context(self, query: str) -> str:
        parts = []
        if self.cut:
            parts += [self.HEADER, self._older(query) or "(nothing)"]
        parts += [self._line(r, t) for r, t in self.turns[self.cut:]]
        return "\n".join(parts)


class HybridSystem(WindowSystem):
    name = "hybrid"

    def __init__(self, budget: int, client: Any):
        super().__init__(budget)
        reserve = int(budget * HYBRID_RESERVE) if HYBRID_RECALL != "off" else 0
        mem = int(budget * (WINDOW_MEMORY - HYBRID_RESERVE / 2)) if reserve else self.mem_budget
        self.hist = HybridMemory(client, window_tokens=budget, keep_tokens=self.keep, memory_budget=mem,
                                 recall=None if HYBRID_RECALL == "off" else HYBRID_RECALL, recall_tokens=reserve,
                                 batch_turns=DSPM_BATCH, min_recent_turns=self.MIN_RECENT, layout=DSPM_LAYOUT,
                                 on_extraction_error="keep", history_limit=12, recent_turns=2,
                                 max_turn_chars=MAX_TURN_CHARS)

    def add_turn(self, role: str, text: str) -> None:
        self.hist.add_turn(role, text)

    def context(self, query: str) -> str:
        return self.hist.as_text(query=query)

    def cost(self) -> dict:
        st = self.hist.stats
        out = super().cost()
        out.update(llm_calls=st["llm_calls"], prompt_tokens=st["prompt_tokens"],
                   completion_tokens=st["completion_tokens"], failed_turns=len(self.hist.memory.failed_turns),
                   items=st["active_patches"], checkpoints=st["checkpoints"])
        return out


COMPACT_SYSTEM = """You maintain the long-term memory of a conversation between a user and an AI assistant, as one compact summary.
You receive the current summary and the next turns of the conversation. Reply with the updated summary.
- Keep every durable fact: requirements, preferences, constraints, decisions, names, numbers with units, dates, times, identifiers and commands (exactly as written).
- When the new turns change, correct or cancel something, update or remove it so the summary states only what is true now.
- Leave out greetings, filler and explanations that will not matter later.
- Hard limit: {words} words. Reply with the summary text only."""


class CompactSystem(WindowSystem):
    """What a compaction does: an LLM summary of the older turns (updated at every checkpoint) + the recent turns."""
    name = "compact"

    def __init__(self, budget: int, client: Any):
        super().__init__(budget)
        self.client = client
        self.words = max(30, int((self.mem_budget - 30) * 0.7))

    def _absorb(self, moved: Sequence[Tuple[str, str]]) -> None:
        body = "\n".join(self._line(r, clip_turn(t, MAX_TURN_CHARS)[0]) for r, t in moved)
        user = f"CURRENT SUMMARY:\n{self.older_text or '(empty)'}\n\nNEXT TURNS:\n{body}\n\nUpdated summary:"
        messages = [{"role": "system", "content": COMPACT_SYSTEM.format(words=self.words)},
                    {"role": "user", "content": user}]
        self.llm_calls += 1
        try:
            res = self.client.complete(messages, temperature=0.0,
                                       max_tokens=int(self.mem_budget * 1.6) + 64 + REASONING_HEADROOM)
        except Abort:
            raise
        except BackendError:
            self.failed_turns += len(moved)
            return
        p, c = _usage_tokens(res)
        self.prompt_tokens += p
        self.completion_tokens += c
        new = (res.content or "").strip()
        if new:
            self.older_text = clip_tokens(new, self.mem_budget - 30)
        else:
            self.failed_turns += len(moved)


class CompactHookSystem(CompactSystem):
    """Claude Code with the DSPM hook, after a compaction: its summary of the older turns + the recent turns
    (as ``compact``), plus the block the hook injects with the prompt: the hook's own memory settings
    (``dspm.claude_hook`` defaults: 600 tokens, items ranked by the prompt), extraction after an assistant
    turn once ``min_pending`` turns are waiting, ``batch_turns`` per call, and every waiting turn before a
    compaction (PreCompact).  The block comes on top of the window, as the hook adds it on top of Claude
    Code's context.  Each question is treated as the first prompt after the compaction (no lines shown yet)."""
    name = "compact_hook"

    def __init__(self, budget: int, client: Any):
        super().__init__(budget, client)
        self.hook = HookConfig(home="")
        self.mem = hook_memory(self.hook, client)
        self.pending: List[Tuple[str, str]] = []

    def _extract(self) -> None:
        if self.pending:
            self.mem.add_turns(self.pending, batch_turns=self.hook.batch_turns)
            self.pending = []

    def add_turn(self, role: str, text: str) -> None:
        self.pending.append((role, text))
        super().add_turn(role, text)                 # a compaction here extracts the waiting turns first
        if role == "assistant" and len(self.pending) >= self.hook.min_pending:      # the Stop hook
            self._extract()

    def _checkpoint(self) -> None:
        self._extract()                              # PreCompact
        super()._checkpoint()

    def context(self, query: str) -> str:
        base = super().context(query)
        lines = [ln for ln in self.mem.select(query).text.splitlines() if ln.strip()]
        if not lines:
            return base
        return base + "\n\n" + render_block(lines, active=len(self.mem.all_patches), repeated=0)

    def cost(self) -> dict:
        out = super().cost()
        s = self.mem.stats
        out.update(llm_calls=out["llm_calls"] + s["llm_calls"],
                   prompt_tokens=out["prompt_tokens"] + s["prompt_tokens"],
                   completion_tokens=out["completion_tokens"] + s["completion_tokens"],
                   failed_turns=out.get("failed_turns", 0) + s["failed_turns"], items=s["active_patches"])
        return out


class CompactHookRecallSystem(CompactHookSystem):
    """``compact_hook`` with the hook's quoted recall: every turn also goes into the hook's turn archive,
    and the block quotes the excerpts of the compacted turns (those no longer in the window) that the hook
    would pick for the question (``claude_hook.select_excerpts``: its budgets and matching rules)."""
    name = "compact_hook_recall"

    def __init__(self, budget: int, client: Any):
        super().__init__(budget, client)
        self._dir = tempfile.mkdtemp(prefix="dspm-bench-archive-")
        self.archive = TurnArchive(os.path.join(self._dir, "chat.turns.jsonl"))
        self.n = 0

    def add_turn(self, role: str, text: str) -> None:
        self.archive.add("chat", role, text, self.n)
        self.n += 1
        super().add_turn(role, text)

    def context(self, query: str) -> str:
        base = super().context(query)
        hits, _ = select_excerpts(self.hook, self.archive, query, eligible=lambda e: int(e["o"]) < self.cut)
        if not hits:
            return base
        quoted = [f"[{e['r']}] {e['x']}" for e in hits]
        return base + "\n\n" + EXCERPT_HEADER + "\n" + "\n".join(quoted)

    def close(self) -> None:
        shutil.rmtree(self._dir, ignore_errors=True)


class TopKTailSystem(WindowSystem):
    """BM25 chunks of the older turns (ranked by the question) + the recent turns."""
    name = "topk_tail"

    def __init__(self, budget: int):
        super().__init__(budget)
        self.topk = TopKSystem(max(50, self.mem_budget - 30))

    def _absorb(self, moved: Sequence[Tuple[str, str]]) -> None:
        for role, text in moved:
            self.topk.add_turn(role, text)

    def _older(self, query: str) -> str:
        return self.topk.context(query)

    def _older_tokens(self) -> int:
        return self.mem_budget + 6 if self.cut else 0


class TopKFillSystem(TopKTailSystem):
    """Top-K + recent turns where the chunks take all the room the recent turns leave (like HybridMemory's
    recall), not a fixed share: the same checkpoints as topk_tail, a fuller prompt."""
    name = "topk_fill"

    def _older(self, query: str) -> str:
        recent = sum(self.tok[self.cut:])            # each recent line counted with 4 tokens of slack
        self.topk.budget = max(50, self.budget - recent - count_tokens(self.HEADER) - 8)
        return self.topk.context(query)


def build_system(name: str, budget: int, client: Any) -> MemorySystem:
    if name == "hybrid":
        return HybridSystem(budget, client)
    if name == "compact":
        return CompactSystem(budget, client)
    if name == "topk_tail":
        return TopKTailSystem(budget)
    if name == "topk_fill":
        return TopKFillSystem(budget)
    if name == "compact_hook":
        return CompactHookSystem(budget, client)
    if name == "compact_hook_recall":
        return CompactHookRecallSystem(budget, client)
    if name == "dspm":
        return DSPMSystem(budget, client)
    if name == "summary":
        return SummarySystem(budget, client)
    if name == "topk":
        return TopKSystem(budget)
    if name == "recent":
        return RecentSystem(budget)
    if name == "full":
        return FullSystem(budget)
    raise ValueError(f"unknown system {name!r}")


# =========================================================================== answering
ANSWER_SYSTEM = ("You answer questions about an earlier conversation between a user and an AI assistant, "
                 "using ONLY the memory provided. The memory may be incomplete. If the memory does not "
                 "contain the answer, reply exactly: unknown")


def answer_messages(preamble: str, context: str, question: str) -> List[dict]:
    head = (preamble.strip() + "\n\n") if preamble else ""
    user = (f"{head}MEMORY:\n{context.strip() or '(empty)'}\n\nQUESTION: {question}\n"
            "Reply with only the current answer in a few words: no explanation, no earlier values.")
    return [{"role": "system", "content": ANSWER_SYSTEM}, {"role": "user", "content": user}]


def mwoz_question(slots: Sequence[str]) -> str:
    return ("What does the user want at the end of the conversation? Give the user's final requirements as "
            "ONE JSON object mapping slot names to values. Allowed slot names: " + ", ".join(slots) + ". "
            "Include only slots the user asked for or agreed to; leave out unknown slots and slots the user "
            "does not care about. If a value changed, give only the latest one. Reply with the JSON only.")


def mwoz_answer_messages(preamble: str, context: str, slots: Sequence[str]) -> List[dict]:
    head = (preamble.strip() + "\n\n") if preamble else ""
    user = f"{head}MEMORY:\n{context.strip() or '(empty)'}\n\nQUESTION: {mwoz_question(slots)}"
    return [{"role": "system", "content": ANSWER_SYSTEM.replace("reply exactly: unknown",
                                                                "leave that slot out")},
            {"role": "user", "content": user}]


def parse_json_object(text: str) -> Dict[str, Any]:
    text = (text or "").strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    for cand in (text, (re.search(r"\{.*\}", text, re.DOTALL) or [None])[0]):
        if not cand:
            continue
        try:
            obj = json.loads(cand)
        except ValueError:
            continue
        if isinstance(obj, dict):
            return obj
    return {}


# =========================================================================== scoring: long chats
_UNKNOWN = re.compile(r"\b(unknown|not (?:mentioned|specified|stated|provided|available|known|given)|"
                      r"not in (?:the )?memory|no (?:information|info|mention|record|data)|"
                      r"(?:cannot|can't|can not) (?:tell|determine|say)|(?:doesn't|does not|don't|do not) "
                      r"(?:say|mention|know)|unclear)\b")


def _norm_answer(text: str) -> str:
    text = (text or "").lower().replace("–", "-").replace("—", "-").replace("‑", "-")
    return re.sub(r"\s+", " ", text).strip()


def mentions(text: str, phrase: str) -> bool:
    phrase = phrase.lower()
    return re.search(r"(?<![a-z0-9])" + re.escape(phrase) + r"(?![a-z0-9])", text) is not None


def judge_probe(answer: str, probe: dict) -> str:
    """correct | stale | unknown | wrong."""
    text = _norm_answer(answer)
    if all(any(mentions(text, alt) for alt in group) for group in probe["accept"]):
        return "correct"
    if any(mentions(text, r) for r in probe.get("reject", [])):
        return "stale"
    if not text or _UNKNOWN.search(text):
        return "unknown"
    return "wrong"


# =========================================================================== scoring: MultiWOZ
_NUM_WORDS = {"zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6",
              "seven": "7", "eight": "8", "nine": "9", "ten": "10"}
_SYNONYMS = {"center": "centre", "city centre": "centre", "city center": "centre", "central": "centre",
             "town centre": "centre", "moderately priced": "moderate", "moderate price": "moderate",
             "moderately": "moderate", "mid": "moderate", "inexpensive": "cheap", "low": "cheap",
             "high end": "expensive", "upscale": "expensive", "pricey": "expensive", "free": "yes",
             "true": "yes", "false": "no", "guest house": "guesthouse", "guesthouses": "guesthouse",
             "hotels": "hotel", "museums": "museum", "colleges": "college"}
_TIME = re.compile(r"^(\d{1,2})(?:[:.](\d{2}))?\s*(am|pm|a\.m\.|p\.m\.)?$")


def norm_value(v: Any) -> str:
    s = str(v if v is not None else "").lower().strip()
    s = re.sub(r"[\"'`]", "", s)
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"^(the|a|an) ", "", s)
    s = re.sub(r"\b(stars?|nights?|people|persons?|guests?|days?)\b", "", s).strip(" ,.-")
    if s in _NUM_WORDS:
        s = _NUM_WORDS[s]
    s = _SYNONYMS.get(s, s)
    m = _TIME.match(s)
    if m and (m.group(2) or m.group(3)):
        h, mm, ap = int(m.group(1)), m.group(2) or "00", (m.group(3) or "").replace(".", "")
        if ap == "pm" and h < 12:
            h += 12
        if ap == "am" and h == 12:
            h = 0
        s = f"{h:02d}:{mm}"
    return s


def values_match(pred: Any, golds: Sequence[str]) -> bool:
    p = norm_value(pred)
    if not p:
        return False
    for g in golds:
        g = norm_value(g)
        if p == g:
            return True
        if min(len(p), len(g)) >= 4 and (mentions(p, g) or mentions(g, p)):
            return True
    return False


def mwoz_slot_names(dialogues: Sequence[dict]) -> Dict[str, List[str]]:
    by_domain: Dict[str, set] = defaultdict(set)
    for d in dialogues:
        for t in d["turns"]:
            for slot in t.get("state", {}):
                by_domain[slot.split("-", 1)[0]].add(slot)
    return {k: sorted(v) for k, v in by_domain.items()}


def score_mwoz(pred: Dict[str, Any], final: Dict[str, List[str]], stale: Dict[str, List[str]]) -> dict:
    pred_n: Dict[str, Any] = {}
    for k, v in pred.items():
        if isinstance(v, list):
            v = v[0] if v else ""
        if v is None or norm_value(v) in SKIP_VALUES or norm_value(v) in ("any", "unknown", "not specified"):
            continue
        pred_n[str(k).strip().lower().replace(".", "-", 1).replace("_", "-")] = v
    correct = [s for s, g in final.items() if s in pred_n and values_match(pred_n[s], g)]
    stale_given = [s for s, olds in stale.items()
                   if s in pred_n and values_match(pred_n[s], olds) and not values_match(pred_n[s], final.get(s, []))]
    extra = [s for s in pred_n if s not in final]
    return {"gold": len(final), "pred": len(pred_n), "correct": len(correct), "stale_given": len(stale_given),
            "stale_checked": sum(len(v) for v in stale.values()), "extra": len(extra),
            "joint": len(correct) == len(final) and len(pred_n) == len(correct),
            "missed": sorted(set(final) - set(correct)), "stale_slots": stale_given}


# =========================================================================== runners
def _ingest_all(systems: Dict[str, MemorySystem], turns: Sequence[Tuple[str, str]], workers: int) -> None:
    with cf.ThreadPoolExecutor(max_workers=max(1, min(workers, len(systems)))) as ex:
        futs = [ex.submit(s.ingest, turns) for s in systems.values()]
        for f in futs:
            f.result()


def _context(system: MemorySystem, query: str) -> Tuple[str, float]:
    t0 = time.perf_counter()
    text = system.context(query)
    return text, (time.perf_counter() - t0) * 1000


def run_long(client: CachedClient, names: Sequence[str], budget: int, scenarios: Sequence[dict],
             workers: int, log: Callable[[str], None]) -> List[dict]:
    out: List[dict] = []
    for sc in scenarios:
        try:
            out.append(_run_scenario(client, names, budget, sc, workers, log))
        except Abort as exc:
            exc.partial = out
            raise
    return out


def _run_scenario(client: CachedClient, names: Sequence[str], budget: int, sc: dict, workers: int,
                  log: Callable[[str], None]) -> dict:
    t0 = time.perf_counter()
    systems = {n: build_system(n, budget, client) for n in names}
    _ingest_all(systems, sc["turns"], workers)
    conv_tokens = sum(count_tokens(t) for _, t in sc["turns"])
    rec = {"id": sc["id"], "title": sc["title"], "turns": len(sc["turns"]),
           "conversation_tokens": conv_tokens, "systems": {}}

    def answer_all(name: str) -> dict:
        s = systems[name]
        rows, ctx_tokens, ms, calls, ptok, ctok = [], [], [], 0, 0, 0
        for probe in sc["probes"]:
            ctx, dt = _context(s, probe["q"])
            ms.append(dt)
            ctx_tokens.append(count_tokens(ctx))
            res = client.complete(answer_messages(s.preamble, ctx, probe["q"]), temperature=0.0,
                                  max_tokens=60 + REASONING_HEADROOM)
            p, c = _usage_tokens(res)
            calls, ptok, ctok = calls + 1, ptok + p, ctok + c
            verdict = judge_probe(res.content, probe)
            rows.append({"q": probe["q"], "kind": probe["kind"], "answer": (res.content or "").strip(),
                         "verdict": verdict, "context_tokens": ctx_tokens[-1],
                         "answer_error": not (res.content or "").strip() or res.finish_reason == "length"})
        return {"probes": rows, "cost": s.cost(), "context_tokens_avg": sum(ctx_tokens) / len(ctx_tokens),
                "context_tokens_max": max(ctx_tokens), "query_ms_avg": sum(ms) / len(ms),
                "answer_calls": calls, "answer_tokens": ptok + ctok,
                "topk_k": getattr(s, "last_k", None), "sample_context": ctx}

    with cf.ThreadPoolExecutor(max_workers=max(1, min(workers, len(systems)))) as ex:
        futs = {n: ex.submit(answer_all, n) for n in names}
        for n, f in futs.items():
            rec["systems"][n] = f.result()
    acc = {n: sum(r["verdict"] == "correct" for r in v["probes"]) for n, v in rec["systems"].items()}
    log(f"  {sc['id']:24s} {len(sc['turns'])} turns, {conv_tokens} tok   "
        + "   ".join(f"{n} {acc[n]}/{len(sc['probes'])}" for n in names)
        + f"   {time.perf_counter() - t0:.0f}s")
    return rec


def run_mwoz(client: CachedClient, names: Sequence[str], budget: int, dialogues: Sequence[dict],
             slot_names: Dict[str, List[str]], workers: int, log: Callable[[str], None]) -> List[dict]:
    out = []

    def one(d: dict) -> dict:
        turns = [("user" if t["speaker"] == "USER" else "assistant", t["utterance"]) for t in d["turns"]]
        final, stale = gold(d)
        domains = sorted(set(d.get("services", [])) | {s.split("-", 1)[0] for s in final})
        slots = [s for dom in domains for s in slot_names.get(dom, [])]
        query = ("user's final requirements for " + " and ".join(domains) + ": "
                 + " ".join(sorted({s.split("-", 1)[1] for s in slots})))
        systems = {n: build_system(n, budget, client) for n in names}
        for s in systems.values():          # one dialogue per worker thread; systems in sequence
            s.ingest(turns)
        rec = {"id": d["dialogue_id"], "turns": len(turns), "has_revision": bool(stale),
               "conversation_tokens": sum(count_tokens(t) for _, t in turns), "systems": {}}
        for n, s in systems.items():
            ctx, dt = _context(s, query)
            res = client.complete(mwoz_answer_messages(s.preamble, ctx, slots), temperature=0.0,
                                  max_tokens=400 + REASONING_HEADROOM, json_mode=True)
            p, c = _usage_tokens(res)
            pred = parse_json_object(res.content)
            sc = score_mwoz(pred, final, stale)
            rec["systems"][n] = {"score": sc, "pred": pred, "cost": s.cost(), "context_tokens": count_tokens(ctx),
                                 "query_ms": dt, "answer_tokens": p + c, "topk_k": getattr(s, "last_k", None),
                                 "answer_error": not (res.content or "").strip() or res.finish_reason == "length",
                                 "context": ctx}
        return rec

    abort: Optional[Abort] = None
    with cf.ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        futs = [ex.submit(one, d) for d in dialogues]
        for f in futs:
            try:
                rec = f.result()
            except cf.CancelledError:
                continue
            except Abort as exc:            # this dialogue is incomplete; finished ones stay valid
                if abort is None:
                    abort = exc
                    for g in futs:
                        g.cancel()
                continue
            out.append(rec)
            log(f"  {rec['id']:14s} {rec['turns']:2d} turns{' (changes)' if rec['has_revision'] else '          '} "
                + "   ".join(f"{n} {v['score']['correct']}/{v['score']['gold']}"
                             f"{'*' if v['score']['joint'] else ' '}" for n, v in rec["systems"].items()))
    if abort is not None:
        abort.partial = out
        raise abort
    return out


# =========================================================================== tables
def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def _md_table(header: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def summarize_mwoz(results: Sequence[dict], names: Sequence[str]) -> Tuple[str, dict]:
    summary = {}
    rows = []
    for n in names:
        sc = [r["systems"][n] for r in results]
        gold_n = sum(x["score"]["gold"] for x in sc)
        pred_n = sum(x["score"]["pred"] for x in sc)
        corr = sum(x["score"]["correct"] for x in sc)
        rev = [r["systems"][n] for r in results if r["has_revision"]]
        st_given = sum(x["score"]["stale_given"] for x in sc)
        st_checked = sum(x["score"]["stale_checked"] for x in sc)
        calls = sum(x["cost"]["llm_calls"] for x in sc)
        toks = sum(x["cost"]["prompt_tokens"] + x["cost"]["completion_tokens"] for x in sc)
        s = {"dialogues": len(sc), "slot_recall": corr / gold_n if gold_n else 0.0,
             "slot_precision": corr / pred_n if pred_n else 0.0,
             "joint_goal": sum(x["score"]["joint"] for x in sc) / max(len(sc), 1),
             "joint_goal_with_changes": sum(x["score"]["joint"] for x in rev) / max(len(rev), 1),
             "stale_given": st_given, "stale_checked": st_checked,
             "context_tokens_avg": sum(x["context_tokens"] for x in sc) / max(len(sc), 1),
             "ingest_calls_per_dialogue": calls / max(len(sc), 1),
             "ingest_tokens_per_dialogue": toks / max(len(sc), 1),
             "failed_turns": sum(x["cost"]["failed_turns"] for x in sc),
             "answer_errors": sum(bool(x.get("answer_error")) for x in sc),
             "query_ms_avg": sum(x["query_ms"] for x in sc) / max(len(sc), 1)}
        summary[n] = s
        rows.append([SYSTEM_LABELS[n], _pct(s["joint_goal"]), _pct(s["joint_goal_with_changes"]),
                     _pct(s["slot_recall"]), _pct(s["slot_precision"]), f"{st_given}/{st_checked}",
                     f"{s['context_tokens_avg']:.0f}", f"{s['ingest_calls_per_dialogue']:.1f}",
                     f"{s['ingest_tokens_per_dialogue']:,.0f}", f"{s['query_ms_avg']:.1f}",
                     f"{s['failed_turns']} / {s['answer_errors']}"])
    n_rev = sum(r["has_revision"] for r in results)
    header = ["System", "Joint goal", f"Joint goal, dialogues with changes ({n_rev})", "Slot recall",
              "Slot precision", "Stale values given", "Context tokens (avg)", "LLM calls / dialogue (memory)",
              "LLM tokens / dialogue (memory)", "Query ms", "Failed turns / answer errors"]
    return _md_table(header, rows), summary


def summarize_long(results: Sequence[dict], names: Sequence[str]) -> Tuple[str, dict]:
    summary = {}
    rows = []
    kinds = ("stable", "revised", "cancelled", "exact")
    for n in names:
        probes = [p for r in results for p in r["systems"][n]["probes"]]
        total = len(probes)
        v = Counter(p["verdict"] for p in probes)
        by_kind = {}
        for k in kinds:
            ps = [p for p in probes if p["kind"] == k]
            by_kind[k] = (sum(p["verdict"] == "correct" for p in ps), len(ps))
        costs = [r["systems"][n]["cost"] for r in results]
        calls = sum(c["llm_calls"] for c in costs)
        toks = sum(c["prompt_tokens"] + c["completion_tokens"] for c in costs)
        ctx = [r["systems"][n]["context_tokens_avg"] for r in results]
        ms = [r["systems"][n]["query_ms_avg"] for r in results]
        s = {"accuracy": v["correct"] / total if total else 0.0, "verdicts": dict(v), "by_kind": by_kind,
             "ingest_calls": calls, "ingest_tokens": toks, "failed_turns": sum(c["failed_turns"] for c in costs),
             "answer_errors": sum(bool(p.get("answer_error")) for p in probes),
             "context_tokens_avg": sum(ctx) / len(ctx), "query_ms_avg": sum(ms) / len(ms)}
        summary[n] = s
        rows.append([SYSTEM_LABELS[n], f"{_pct(s['accuracy'])} ({v['correct']}/{total})"]
                    + [f"{by_kind[k][0]}/{by_kind[k][1]}" for k in kinds]
                    + [v["stale"], v["unknown"], v["wrong"], f"{s['context_tokens_avg']:.0f}", calls,
                       f"{toks:,}", f"{s['query_ms_avg']:.1f}", f"{s['failed_turns']} / {s['answer_errors']}"])
    header = (["System", "Accuracy", "Stable facts", "Changed values", "Cancelled items", "Exact values",
               "Stale answers", "Unknown", "Wrong", "Context tokens (avg)", "LLM calls (memory)",
               "LLM tokens (memory)", "Query ms", "Failed turns / answer errors"])
    return _md_table(header, rows), summary


# =========================================================================== CLI
def main(argv: Optional[List[str]] = None) -> int:
    global DSPM_BATCH, DSPM_LAYOUT, HYBRID_RECALL, HYBRID_RESERVE
    saved = DSPM_BATCH, DSPM_LAYOUT, HYBRID_RECALL, HYBRID_RESERVE   # these flags last for this run only
    try:
        return _main(argv)
    finally:
        DSPM_BATCH, DSPM_LAYOUT, HYBRID_RECALL, HYBRID_RESERVE = saved


def _main(argv: Optional[List[str]] = None) -> int:
    global DSPM_BATCH, DSPM_LAYOUT, HYBRID_RECALL, HYBRID_RESERVE
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except Exception:
            pass
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dataset", default="all", choices=["multiwoz", "long", "all"])
    ap.add_argument("--systems", default=",".join(DEFAULT_SYSTEMS),
                    help=f"comma-separated, from {', '.join(ALL_SYSTEMS)}")
    ap.add_argument("-n", "--num", type=int, default=20, help="MultiWOZ dialogues (default 20)")
    ap.add_argument("--start", type=int, default=0, help="first MultiWOZ dialogue")
    ap.add_argument("--mwoz-data", default=MWOZ_DATA)
    ap.add_argument("--scenarios", default="", help="comma-separated long-chat scenario ids (default all)")
    ap.add_argument("--long-set", default="main", choices=["main", "heldout"],
                    help="long chats: main (bench/long_chats.py) or heldout (bench/long_chats_heldout.py)")
    ap.add_argument("--budget", type=int, default=150,
                    help="MultiWOZ context budget in tokens (default 150, about half a median dialogue)")
    ap.add_argument("--long-budget", type=int, default=500, help="long-chat context budget (default 500)")
    ap.add_argument("--provider", default="groq", choices=["groq", "openrouter", "openai", "auto"])
    ap.add_argument("--model", default=None)
    ap.add_argument("--keys-file", default=KEYS_FILE,
                    help="text file with Groq keys, one per line; they rotate when one is rate limited "
                         "(default: ~/.groq_keys)")
    ap.add_argument("--reasoning-effort", default="", choices=["", "low", "medium", "high"],
                    help="for reasoning models (gpt-oss): sent as reasoning_effort; default: provider default")
    ap.add_argument("--max-wait", type=float, default=90.0,
                    help="longest wait (seconds) for a rate-limited key before stopping; e.g. 900 to wait for "
                         "a daily quota to trickle back instead of stopping (default 90)")
    ap.add_argument("--max-new-calls", type=int, default=None,
                    help="stop cleanly after this many new (uncached) LLM calls, e.g. to stay within a daily quota")
    ap.add_argument("--workers", type=int, default=2, help="parallel conversations/systems (default 2)")
    ap.add_argument("--name", default="", help="name for the result files")
    ap.add_argument("--dspm-batch", type=int, default=DSPM_BATCH,
                    help=f"turns per DSPM extraction call (default {DSPM_BATCH}; 1 = one call per turn)")
    ap.add_argument("--dspm-layout", default=DSPM_LAYOUT, choices=["grouped", "lines"],
                    help=f"DSPM memory layout (default {DSPM_LAYOUT})")
    ap.add_argument("--hybrid-recall", default=HYBRID_RECALL, choices=["off", "memory", "turns", "both"],
                    help="HybridMemory's question-aware recall in the room the window has left (default off)")
    ap.add_argument("--hybrid-recall-reserve", type=float, default=HYBRID_RESERVE,
                    help="share of the window checkpoints keep free for recall, taken half from the memory block "
                         "(default 0: recall uses only the room that is free anyway)")
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--out-dir", default=RESULTS, help="where results and the reply cache go")
    args = ap.parse_args(argv)
    DSPM_BATCH, DSPM_LAYOUT = max(1, args.dspm_batch), args.dspm_layout
    if not 0.0 <= args.hybrid_recall_reserve < 0.4:
        ap.error("--hybrid-recall-reserve must be at least 0 and below 0.4")
    HYBRID_RECALL, HYBRID_RESERVE = args.hybrid_recall, args.hybrid_recall_reserve

    names = [s.strip() for s in args.systems.split(",") if s.strip()]
    bad = [s for s in names if s not in ALL_SYSTEMS]
    if bad:
        print(f"unknown system(s): {', '.join(bad)}")
        return 2

    try:
        n_keys = load_keys_file(args.keys_file)
        if n_keys:
            print(f"Groq keys in rotation: {n_keys} (from {args.keys_file})")
        extra = {"reasoning_effort": args.reasoning_effort} if args.reasoning_effort else None
        inner = make_client(args.provider, args.model, extra_body=extra,
                            retry=RetryPolicy(max_attempts=8, max_wait=args.max_wait, max_delay=30.0,
                                              max_rate_limit_wait=8 * args.max_wait))
    except (FatalBackendError, ValueError, BackendError) as exc:
        print(f"Could not create the {args.provider} client: {exc}")
        print('Set the key first, for example (PowerShell):  $env:GROQ_API_KEY = "gsk_..."')
        return 2
    out_dir = args.out_dir
    os.makedirs(os.path.join(out_dir, "cache"), exist_ok=True)
    variant = f"reasoning_effort={args.reasoning_effort}" if args.reasoning_effort else ""
    safe_model = re.sub(r"[^A-Za-z0-9_.-]+", "_", f"{inner.provider}_{inner.model}"
                        + (f"_{args.reasoning_effort}" if args.reasoning_effort else ""))
    cache_path = None if args.no_cache else os.path.join(out_dir, "cache", safe_model + ".jsonl")
    client = CachedClient(inner, cache_path, variant, args.max_new_calls)
    run_name = args.name or time.strftime("%Y%m%d-%H%M%S")
    print(f"Memory comparison: {inner.provider} / {inner.model}   systems: {', '.join(names)}   "
          f"cache: {len(client.cache)} replies on disk\n")

    report: Dict[str, Any] = {"model": f"{inner.provider}/{inner.model}", "variant": variant, "groq_keys": n_keys, "systems": names,
                              "dspm_batch": DSPM_BATCH, "dspm_layout": DSPM_LAYOUT, "hybrid_recall": HYBRID_RECALL,
                              "hybrid_recall_reserve": HYBRID_RESERVE, "long_set": args.long_set,
                              "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    md: List[str] = [f"# Memory comparison: {', '.join(SYSTEM_LABELS[n] for n in names)}", "",
                     f"Model (memory and answers): `{inner.provider}/{inner.model}`"
                     + (f" ({variant})" if variant else ""), "",
                     "Same token budget for every system (dspm token counter). DSPM also gets its fixed tag "
                     "legend (outside the budget), as the Claude Code hook sends it. Top-K = "
                     "BM25 over ~100-token chunks of the raw turns. Answers are scored by keyword match "
                     "(long chats) or against the gold belief state (MultiWOZ). "
                     f"DSPM extraction: {DSPM_BATCH} turn(s) per call, {DSPM_LAYOUT} layout. "
                     + (f"DSPM hybrid: recall={HYBRID_RECALL} (what is relevant to the question and not in the "
                        "prompt yet: " + {"memory": "memory items the frozen block left out",
                                          "turns": "excerpts of the turns moved into the memory",
                                          "both": "memory items the frozen block left out, then excerpts of the "
                                                  "turns moved into the memory"}[HYBRID_RECALL]
                        + ", in the room the window has left, at the end of the prompt"
                        + (f"; checkpoints keep {HYBRID_RESERVE:.0%} of the window free for it" if HYBRID_RESERVE else "")
                        + "). " if HYBRID_RECALL != "off" and "hybrid" in names else "")
                     + ("Window systems (hybrid, summary + recent turns, Top-K + recent turns): the budget is "
                        "the size of the whole history part of the prompt, recent turns included. " if
                        any(n in WINDOW_SYSTEMS for n in names) else "")
                     + ("Summary + recent turns + DSPM hook memory: Claude Code after a compaction with the DSPM "
                        "hook, i.e. summary + recent turns plus the block the hook injects with the question (its "
                        "default settings: 600 tokens, ranked by the question), on top of the window." if
                        "compact_hook" in names else "")
                     + (" With quoted turns: the same, plus the excerpts of the compacted turns the hook quotes "
                        "for the question (2,000 tokens for a question, 400 for an instruction)." if
                        "compact_hook_recall" in names else ""), ""]
    code = 0
    t_start = time.perf_counter()

    def add_long(res: List[dict], wanted: int) -> None:
        if not res:
            return
        table, summ = summarize_long(res, names)
        partial = len(res) < wanted
        report["long"] = {"budget": args.long_budget, "summary": summ, "results": res, "partial": partial}
        probes = sum(len(r["systems"][names[0]]["probes"]) for r in res)
        turns = sum(r["turns"] for r in res)
        note = f" - PARTIAL: {len(res)} of {wanted} chats finished" if partial else ""
        held = ", held-out set" if args.long_set == "heldout" else ""
        md.extend([f"## Long conversations ({len(res)} chats{held}, {turns} turns, {probes} questions, "
                   f"budget {args.long_budget} tokens){note}", "", table, ""])
        print("\n" + table + "\n")

    def add_mwoz(res: List[dict], wanted: int) -> None:
        if not res:
            return
        table, summ = summarize_mwoz(res, names)
        partial = len(res) < wanted
        report["multiwoz"] = {"budget": args.budget, "summary": summ, "results": res, "partial": partial}
        note = f" - PARTIAL: {len(res)} of {wanted} dialogues finished" if partial else ""
        md.extend([f"## MultiWOZ 2.2 test ({len(res)} dialogues, {sum(r['turns'] for r in res)} turns, "
                   f"budget {args.budget} tokens){note}", "", table, ""])
        print("\n" + table + "\n")

    stage, wanted_n = "", 0
    try:
        if args.dataset in ("long", "all"):
            if args.long_set == "heldout":
                from long_chats_heldout import SCENARIOS
            else:
                from long_chats import SCENARIOS
            wanted = {s.strip() for s in args.scenarios.split(",") if s.strip()}
            scenarios = [s for s in SCENARIOS if not wanted or s["id"] in wanted]
            stage, wanted_n = "long", len(scenarios)
            print(f"Long conversations: {len(scenarios)} scenario(s), budget {args.long_budget} tokens")
            add_long(run_long(client, names, args.long_budget, scenarios, args.workers, print), wanted_n)
        if args.dataset in ("multiwoz", "all"):
            all_d = load_dialogues(args.mwoz_data)
            dialogues = all_d[args.start:args.start + args.num]
            slot_names = mwoz_slot_names(all_d)
            stage, wanted_n = "multiwoz", len(dialogues)
            print(f"MultiWOZ 2.2: {len(dialogues)} dialogue(s), budget {args.budget} tokens   "
                  "(n/m = gold slots right, * = joint goal)")
            add_mwoz(run_mwoz(client, names, args.budget, dialogues, slot_names, args.workers, print), wanted_n)
    except Abort as exc:
        print(f"\nStopped: the provider refused a request ({exc}).")
        print("Finished work is cached; run the same command again later to resume.")
        (add_long if stage == "long" else add_mwoz)(exc.partial or [], wanted_n)
        report["stopped"] = str(exc)[:300]
        code = 2
    elapsed = time.perf_counter() - t_start
    report.update(seconds=round(elapsed, 1), cache_hits=client.hits, new_calls=client.misses)
    md += [f"Run time {elapsed / 60:.1f} min; {client.misses} new LLM calls, {client.hits} served from cache.", ""]
    with open(os.path.join(out_dir, run_name + ".json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=1, ensure_ascii=False)
    with open(os.path.join(out_dir, run_name + ".md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(md))
    print(f"Results: {os.path.join(out_dir, run_name)}.md and .json  ({elapsed / 60:.1f} min, "
          f"{client.misses} new calls, {client.hits} cached)")
    return code


if __name__ == "__main__":
    sys.exit(main())
