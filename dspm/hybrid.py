"""HybridMemory: the full history while it fits, DSPM memory only for what does not.

The prompt is ``[memory of older turns] + [recent turns, word for word]``:

* While the history fits in ``window_tokens``, nothing is extracted and :meth:`HybridMemory.messages`
  returns the turns unchanged: the same prompt as plain full history, byte for byte, at no extra cost.
* When it no longer fits, a *checkpoint* moves the oldest turns into the DSPM memory (batched
  extraction: a few calls for many turns) until the recent turns take at most ``keep_tokens``,
  and renders the memory once, without a query, within ``memory_budget``.  That text then stays
  exactly the same until the next checkpoint, so consecutive prompts only grow at the end and
  provider prompt caches (vLLM prefix caching, OpenAI/Groq/Anthropic caching) keep working.
* With ``recall`` on, the room the window has left is filled with what is relevant to the next
  message and not in the prompt yet: memory items the frozen block left out, excerpts of the
  turns moved into the memory, or both.  That section goes last, so the prefix stays the same.

Example::

    from dspm import HybridMemory, make_client
    hist = HybridMemory(make_client("groq"), window_tokens=6000)
    hist.add_turn("user", "Our budget is $50 a month and we deploy on Fly.io.")
    hist.add_turn("assistant", "Noted.")
    reply = llm.chat(messages=hist.messages(system="You are a helpful assistant.",
                                            new_message="What is the budget?"))
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from .engine import DSPMEngine
from .errors import BackendError, CorruptMemoryError, ExtractionError
from .memory import DEFAULT_BATCH_CHARS, DEFAULT_BATCH_TURNS, DSPMMemory, plan_batches
from .persistence import atomic_write_text
from .tokens import CachedCounter, TokenCounter

HYBRID_FORMAT = "dspm-hybrid"
HYBRID_VERSION = 1
MESSAGE_OVERHEAD = 4          # tokens a chat message costs beyond its text (role, separators)
RECALL_HEADER = "Earlier details that may matter for the next message:"
RECALL_MODES = ("memory", "turns", "both")
RECALL_MIN_ROOM = 16          # below this, recall adds nothing
EXCERPT_TOKENS = 100          # size of the excerpts of earlier turns that recall can bring back
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+|\n+")
DEFAULT_HEADER = ("Memory of the earlier part of this conversation (turns 1 to {last}), compressed. "
                  "The turns after it follow word for word.")
CHAT_ROLES = ("user", "assistant", "system")


def chat_message(role: str, text: str) -> Dict[str, str]:
    """A chat message for ``(role, text)``: other speakers ("Caregiver") become user messages
    that start with their name."""
    r = (role or "user").strip()
    if r.lower() in CHAT_ROLES:
        return {"role": r.lower(), "content": text}
    return {"role": "user", "content": f"{r}: {text}"}


class HybridMemory:
    """Full history below ``window_tokens``; past it, frozen DSPM memory of the oldest turns plus
    the recent turns verbatim.

    Parameters
    ----------
    llm_client, model:
        Extraction client, as for :class:`DSPMMemory` (ignored when ``memory`` is given).
    window_tokens:
        Most tokens the history (memory block plus recent turns) may take in a prompt.
    keep_tokens:
        Recent turns kept word for word after a checkpoint (default: half the window).
    memory_budget:
        Token budget of the memory block (default: a quarter of the window).
        ``memory_budget + keep_tokens`` must be smaller than ``window_tokens``.
    recall:
        Question-aware recall (default ``None``: off).  ``"memory"``: memory items relevant to the
        next message that the frozen block does not show; ``"turns"``: excerpts of the turns moved
        into the memory, found like a search over them; ``"both"`` (or ``True``): items first, in
        at most half the room, then excerpts.  The section fills the room the window has left and
        goes at the end of the prompt, just before the new message, so everything before it stays
        the same and a prefix cache still covers it.  See :meth:`recall`.
    recall_tokens:
        Room that checkpoints keep free for recall (default 0: recall uses what is free anyway).
        ``keep_tokens + memory_budget + recall_tokens`` must be smaller than ``window_tokens``.
    batch_turns, batch_chars:
        Turns (and characters) per extraction call at a checkpoint.
    min_recent_turns:
        Turns that always stay verbatim, however long (default 2).
    layout:
        Memory layout, ``"grouped"`` (default, denser) or ``"lines"``.
    legend:
        Put a short explanation of the memory format in the block (default True).
    on_extraction_error:
        ``"raise"`` (default): a failed extraction is raised after the turns that did succeed
        were moved; the failed turns stay verbatim and are retried at the next checkpoint.
        ``"keep"``: the same without raising (the history may exceed the window until then).
    memory:
        Use this :class:`DSPMMemory` (its own budget is replaced by ``memory_budget``).
    **memory_kwargs:
        Passed to :class:`DSPMMemory` when it is created here.
    """

    def __init__(self, llm_client: Any = None, model: Optional[str] = None, *, window_tokens: int = 8000,
                 keep_tokens: Optional[int] = None, memory_budget: Optional[int] = None,
                 recall: Union[None, bool, str] = None, recall_tokens: int = 0,
                 batch_turns: int = DEFAULT_BATCH_TURNS, batch_chars: int = DEFAULT_BATCH_CHARS,
                 min_recent_turns: int = 2, layout: str = "grouped", legend: bool = True,
                 header: str = DEFAULT_HEADER, on_extraction_error: str = "raise",
                 token_counter: Optional[TokenCounter] = None, memory: Optional[DSPMMemory] = None,
                 **memory_kwargs: Any):
        window = _positive_int(window_tokens, "window_tokens")
        keep = _positive_int(keep_tokens if keep_tokens is not None else window // 2, "keep_tokens")
        budget = _positive_int(memory_budget if memory_budget is not None else window // 4, "memory_budget")
        mode = _recall_mode(recall)
        if isinstance(recall_tokens, bool) or not isinstance(recall_tokens, int) or recall_tokens < 0:
            raise ValueError(f"recall_tokens must be a non-negative integer, got {recall_tokens!r}")
        if recall_tokens and mode is None:
            raise ValueError("recall_tokens keeps room for recall: set recall to 'memory', 'turns' or 'both'")
        if keep + budget + recall_tokens >= window:
            raise ValueError(f"keep_tokens ({keep}) + memory_budget ({budget}) + recall_tokens ({recall_tokens}) "
                             f"must be smaller than window_tokens ({window}), or every turn would trigger a checkpoint")
        if on_extraction_error not in ("raise", "keep"):
            raise ValueError("on_extraction_error must be 'raise' or 'keep'")
        self.window_tokens, self.keep_tokens, self.memory_budget = window, keep, budget
        self.recall_mode, self.recall_tokens = mode, recall_tokens
        self.batch_turns = max(1, int(batch_turns))
        self.batch_chars = max(1, int(batch_chars))
        self.min_recent_turns = max(1, int(min_recent_turns))
        self.legend = bool(legend)
        self.header = header
        self.on_extraction_error = on_extraction_error
        if memory is None:
            memory_kwargs.setdefault("on_budget_too_small", "prioritize")
            memory = DSPMMemory(budget=budget, llm_client=llm_client, model=model, layout=layout,
                                token_counter=token_counter, **memory_kwargs)
        else:
            memory.set_budget(budget)
        self.memory = memory
        self._count = CachedCounter(token_counter)
        self._lock = threading.RLock()
        self._turns: List[Tuple[str, str]] = []
        self._tok: List[int] = []
        self._cut = 0                 # turns[:cut] are in the memory
        self._block = ""
        self._block_tokens = 0
        self._block_ids: frozenset = frozenset()     # items the frozen block shows
        self._excerpts: List[str] = []    # pieces of turns[:excerpted], for recall
        self._excerpted = 0
        self._checkpoints = 0
        self._failures = 0

    # ------------------------------------------------------------------ turns
    def __len__(self) -> int:
        return len(self._turns)

    def __repr__(self) -> str:
        return (f"HybridMemory(turns={len(self._turns)}, in_memory={self._cut}, "
                f"history_tokens={self.history_tokens()}, window={self.window_tokens})")

    def _turn_tokens(self, role: str, text: str) -> int:
        return self._count(chat_message(role, text)["content"]) + MESSAGE_OVERHEAD

    def _append(self, role: str, text: Any) -> None:
        role = (str(role or "user").strip() or "user")
        text = "" if text is None else str(text)
        self._turns.append((role, text))
        self._tok.append(self._turn_tokens(role, text))

    def add_turn(self, role: str, text: str, *, compact: bool = True) -> int:
        """Record a turn.  When the history no longer fits, run a checkpoint first (an LLM call
        per ``batch_turns`` moved turns) unless ``compact=False``.  Returns the number of turns
        moved into the memory (0 almost always)."""
        with self._lock:
            self._append(role, text)
            if compact and self.needs_checkpoint():
                return self.checkpoint()
            return 0

    def add_turns(self, turns: Sequence[Union[Tuple[str, str], Dict[str, Any]]], *,
                  compact: bool = True) -> int:
        """Record several turns (``(role, text)`` or ``{"role", "content"}``), then checkpoint once
        if needed: cheaper than adding them one by one when loading a long history."""
        with self._lock:
            for t in turns:
                if isinstance(t, dict):
                    self._append(t.get("role") or t.get("speaker") or "user", t.get("content", t.get("text")))
                else:
                    role, text = t
                    self._append(role, text)
            if compact and self.needs_checkpoint():
                return self.checkpoint()
            return 0

    async def add_turn_async(self, role: str, text: str, *, compact: bool = True) -> int:
        """:meth:`add_turn` for asyncio code: a checkpoint runs in a worker thread."""
        with self._lock:
            self._append(role, text)
            due = compact and self.needs_checkpoint()
        if not due:
            return 0
        return await asyncio.to_thread(self.checkpoint)

    # ------------------------------------------------------------ checkpoints
    def history_tokens(self) -> int:
        """Tokens the history takes in a prompt now (memory block, if any, plus verbatim turns)."""
        with self._lock:
            return (self._block_tokens if self._cut else 0) + sum(self._tok[self._cut:])

    def needs_checkpoint(self) -> bool:
        with self._lock:
            return self.history_tokens() > self.window_tokens - self.recall_tokens and \
                len(self._turns) - self._cut > self.min_recent_turns

    def checkpoint(self) -> int:
        """Move the oldest verbatim turns into the memory until the recent ones take at most
        ``keep_tokens``, then render the memory block once.  Returns the number of turns moved."""
        with self._lock:
            end = self._cut
            tail = sum(self._tok[self._cut:])
            last_movable = len(self._turns) - self.min_recent_turns
            while end < last_movable and tail > self.keep_tokens:
                tail -= self._tok[end]
                end += 1
            if end == self._cut:
                return 0
            moving = [(r, t) for r, t in self._turns[self._cut:end]]
            batches = plan_batches(moving, self.batch_turns, self.batch_chars, self.memory._max_turn_chars)
            moved, error = 0, None
            for batch in batches:
                nonempty = [(r, t) for r, t in batch if t.strip()]
                failed_before = len(self.memory.failed_turns)
                try:
                    if nonempty:
                        self.memory.add_turns(nonempty, batch_turns=len(nonempty), batch_chars=10 ** 9)
                except (ExtractionError, BackendError) as exc:
                    error = exc
                if error is None and len(self.memory.failed_turns) > failed_before:
                    error = ExtractionError("extraction failed for a batch of turns")
                if error is not None:
                    # these turns stay verbatim and are extracted again at the next checkpoint
                    del self.memory._failed[failed_before:]
                    self._failures += 1
                    break
                moved += len(batch)
                self._cut += len(batch)
            if moved:
                self._render_block()
                self._checkpoints += 1
            if error is not None and self.on_extraction_error == "raise":
                raise error
            return moved

    def _render_block(self) -> None:
        """Render the block within ``memory_budget`` tokens, header and legend included (the legend
        is left out when it would take more than half of the budget)."""
        head = self.header.format(last=self._cut)
        legend = self.memory.get_tag_legend() if self.legend else ""

        def overhead(with_legend: bool) -> int:
            parts = [head, legend, ""] if with_legend else [head, ""]
            return self._count("\n\n".join(parts)) + MESSAGE_OVERHEAD + 1

        if legend and self.memory_budget - overhead(True) < self.memory_budget // 2:
            legend = ""
        room = self.memory_budget - overhead(bool(legend))
        text, ids = "", frozenset()
        if room > 0:
            self.memory.set_budget(room)
            res = self.memory.select("")
            text, ids = res.text, frozenset(p.patch_id for p in res.selected)
        self._block_ids = ids
        parts = [head] + ([legend] if legend and text else []) + [text or "(nothing that needs remembering)"]
        self._block = "\n\n".join(parts)
        self._block_tokens = self._count(self._block) + MESSAGE_OVERHEAD

    # ----------------------------------------------------------------- output
    @property
    def memory_block(self) -> str:
        """The frozen memory text ("" while every turn is still verbatim)."""
        with self._lock:
            return self._block if self._cut else ""

    @property
    def recent_turns(self) -> List[Tuple[str, str]]:
        """The turns that are still word for word in the prompt."""
        with self._lock:
            return list(self._turns[self._cut:])

    @property
    def turns(self) -> List[Tuple[str, str]]:
        """Every turn recorded, including those now in the memory."""
        with self._lock:
            return list(self._turns)

    def recall(self, query: str) -> str:
        """What the prompt does not show yet that is relevant to ``query`` (the next message), in
        the room the window has left (header included; at least ``recall_tokens``, when the window
        is full): memory items the frozen block left out, best match first (``recall="memory"``),
        excerpts of the turns moved into the memory, best match first, in conversation order
        (``"turns"``), or both (items in at most half the room).  Only current items take part:
        a replaced value comes back with its "(was ...)" note, a cancelled one not at all.
        "" when recall is off, before the first checkpoint, or when nothing matches ``query``."""
        with self._lock:
            if self.recall_mode is None or not self._cut or not (query or "").strip():
                return ""
            room = self.window_tokens - self.history_tokens() - self._count(RECALL_HEADER) - MESSAGE_OVERHEAD - 1
            if room < RECALL_MIN_ROOM:
                return ""
            parts: List[str] = []
            if self.recall_mode in ("memory", "both"):
                text = self._recall_items(query, room if self.recall_mode == "memory" else room // 2)
                if text:
                    parts.append(text)
                    room -= self._count(text) + 1
            if self.recall_mode in ("turns", "both") and room >= RECALL_MIN_ROOM:
                text = self._recall_excerpts(query, room)
                if text:
                    parts.append(text)
            if not parts:
                return ""
            lines = "\n".join([RECALL_HEADER] + parts).split("\n")
            limit = self.window_tokens - self.history_tokens() - MESSAGE_OVERHEAD
            while len(lines) > 1 and self._count("\n".join(lines)) > limit:   # token counts of joined text can drift
                lines.pop()
            return "\n".join(lines) if len(lines) > 1 else ""

    def _recall_items(self, query: str, room: int) -> str:
        eng = self.memory._engine
        pool = [p for p in self.memory.patches() if p.patch_id not in self._block_ids]
        if not pool or room < RECALL_MIN_ROOM:
            return ""
        scores = eng._scorer.scores(query, [p.payload for p in pool])
        order = sorted((i for i, sc in enumerate(scores) if sc > 0), key=lambda i: (-scores[i], -pool[i].turn_index))
        chosen, used = [], 0
        for i in order:                      # best match first: a constraint that shares one word does not
            cost = self._count(pool[i].member_text()) + 3          # push out the item that answers
            if used + cost <= room:
                chosen.append(pool[i])
                used += cost
        if not chosen:
            return ""
        turn = max(p.turn_index for p in pool)
        res = DSPMEngine(room, token_counter=eng._count, lineage=eng.lineage, layout=eng.layout,
                         assistant_rank=eng.assistant_rank, coverage=False, dedupe=True,
                         on_budget_too_small="prioritize").select(chosen, query, turn)
        return res.text.strip()

    def _recall_excerpts(self, query: str, room: int) -> str:
        for i in range(self._excerpted, self._cut):
            role, text = self._turns[i]
            self._excerpts.extend(f"[turn {i + 1}, {role}] {piece}" for piece in _pieces(text, self._count))
        self._excerpted = max(self._excerpted, self._cut)
        if not self._excerpts:
            return ""
        scores = self.memory._engine._scorer.scores(query, self._excerpts)
        order = sorted((i for i, sc in enumerate(scores) if sc > 0), key=lambda i: (-scores[i], -i))
        picked, used = [], 0
        for i in order:
            cost = self._count(self._excerpts[i]) + 1
            if used + cost <= room:
                picked.append(i)
                used += cost
        return "\n".join(self._excerpts[i] for i in sorted(picked))

    def messages(self, system: Optional[str] = None, new_message: Optional[str] = None) -> List[Dict[str, str]]:
        """Chat messages for your next call: ``system`` (if given) and the memory block in one
        system message, then the verbatim turns, then ``new_message`` as a user message.
        Without a checkpoint yet, the turns are returned exactly as recorded.  With ``recall``,
        a system message with :meth:`recall` goes just before ``new_message`` (when it finds
        anything), so all earlier messages stay the same for a prefix cache."""
        with self._lock:
            out: List[Dict[str, str]] = []
            head = [s for s in (system, self.memory_block) if s]
            if head:
                out.append({"role": "system", "content": "\n\n".join(head)})
            out.extend(chat_message(r, t) for r, t in self._turns[self._cut:])
            if new_message is not None:
                extra = self.recall(new_message)
                if extra:
                    out.append({"role": "system", "content": extra})
                out.append({"role": "user", "content": new_message})
            return out

    def as_text(self, line: str = "{role}: {text}", sep: str = "\n", *, query: Optional[str] = None) -> str:
        """The history as plain text: the memory block (if any), one ``line`` per verbatim turn,
        and, given ``query`` and ``recall``, the :meth:`recall` section at the end."""
        with self._lock:
            parts = [self.memory_block] if self._cut else []
            parts.extend(line.format(role=r, text=t) for r, t in self._turns[self._cut:])
            extra = self.recall(query) if query else ""
            if extra:
                parts.append(extra)
            return sep.join(parts)

    @property
    def stats(self) -> Dict[str, Any]:
        with self._lock:
            mem = self.memory.stats
            return {
                "turns": len(self._turns), "turns_in_memory": self._cut,
                "verbatim_turns": len(self._turns) - self._cut, "checkpoints": self._checkpoints,
                "failed_checkpoints": self._failures, "history_tokens": self.history_tokens(),
                "full_history_tokens": sum(self._tok), "memory_block_tokens": self._block_tokens if self._cut else 0,
                "window_tokens": self.window_tokens, "recall": self.recall_mode or "off",
                "recall_tokens": self.recall_tokens,
                "llm_calls": mem["llm_calls"],
                "prompt_tokens": mem["prompt_tokens"], "completion_tokens": mem["completion_tokens"],
                "active_patches": mem["active_patches"],
            }

    # ------------------------------------------------------------ persistence
    def save(self, path: str) -> None:
        """Save turns, checkpoint state, the frozen block and the memory in one JSON file."""
        with self._lock:
            state = {"format": HYBRID_FORMAT, "version": HYBRID_VERSION, "cut": self._cut,
                     "block": self._block, "block_ids": sorted(self._block_ids),
                     "checkpoints": self._checkpoints,
                     "turns": [{"role": r, "text": t} for r, t in self._turns],
                     "settings": {"window_tokens": self.window_tokens, "keep_tokens": self.keep_tokens,
                                  "memory_budget": self.memory_budget, "recall": self.recall_mode,
                                  "recall_tokens": self.recall_tokens},
                     "memory": self.memory.state_dict()}
        atomic_write_text(path, json.dumps(state, ensure_ascii=False, indent=1))

    def load(self, path: str) -> None:
        """Restore a file written by :meth:`save` (the window settings of this instance are kept)."""
        try:
            with open(path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
        except FileNotFoundError:
            raise
        except (OSError, ValueError) as exc:
            raise CorruptMemoryError(f"cannot read {os.fspath(path)}: {exc}") from exc
        if not isinstance(data, dict) or data.get("format") != HYBRID_FORMAT:
            raise CorruptMemoryError("not a dspm hybrid memory file")
        turns = data.get("turns")
        cut = data.get("cut")
        if not isinstance(turns, list) or isinstance(cut, bool) or not isinstance(cut, int) \
                or not 0 <= cut <= len(turns) or not isinstance(data.get("block", ""), str):
            raise CorruptMemoryError("invalid hybrid memory file")
        with self._lock:
            self.memory.load_state_dict(data.get("memory") or {})
            self._turns, self._tok = [], []
            for t in turns:
                if not isinstance(t, dict) or not isinstance(t.get("text"), str):
                    raise CorruptMemoryError("invalid turn in hybrid memory file")
                self._append(t.get("role") or "user", t["text"])
            self._cut = cut
            self._block = data.get("block", "")
            self._block_tokens = self._count(self._block) + MESSAGE_OVERHEAD if self._block else 0
            ids = data.get("block_ids")
            self._block_ids = frozenset(i for i in ids if isinstance(i, str)) if isinstance(ids, list) else frozenset()
            self._excerpts, self._excerpted = [], 0
            self._checkpoints = int(data.get("checkpoints", 0) or 0)


def _recall_mode(value: Any) -> Optional[str]:
    if value is None or value is False:
        return None
    if value is True:
        return "both"
    mode = str(value).strip().lower() if isinstance(value, str) else None
    if mode in ("", "off", "none"):
        return None
    if mode not in RECALL_MODES:
        raise ValueError(f"recall must be None, True, 'memory', 'turns' or 'both', got {value!r}")
    return mode


def _pieces(text: str, count: Any, size: int = EXCERPT_TOKENS) -> List[str]:
    """``text`` in pieces of about ``size`` tokens, cut between sentences (inside a very long
    sentence, between words)."""
    parts: List[str] = []
    for sent in (x.strip() for x in _SENTENCE_RE.split(text or "")):
        if not sent:
            continue
        if count(sent) <= size:
            parts.append(sent)
            continue
        words = sent.split()
        step = max(8, int(size * 0.75))
        parts.extend(" ".join(words[i:i + step]) for i in range(0, len(words), step))
    out: List[str] = []
    cur = ""
    for part in parts:
        cand = f"{cur} {part}" if cur else part
        if cur and count(cand) > size:
            out.append(cur)
            cur = part
        else:
            cur = cand
    if cur:
        out.append(cur)
    return out


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or int(value) < 1 or value != int(value):
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return int(value)
