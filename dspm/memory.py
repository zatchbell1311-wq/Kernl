"""DSPMMemory: the high-level, thread-safe conversation memory."""
from __future__ import annotations

import logging
import threading
from collections import deque
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

from .client import RetryPolicy, ensure_chat_client
from .engine import LAYOUTS, POLICIES, ContextResult, DSPMEngine
from .errors import BackendError, CorruptMemoryError, CorruptNotebookError, ExtractionError  # noqa: F401
from .extractor import (DEFAULT_MAX_TOKENS, DEFAULT_MAX_TURN_CHARS, DEFAULT_MEMORY_ITEMS,
                        DEFAULT_PARSE_RETRIES, PROFILES, ExtractionResult, batch_max_tokens, extract_turn, extract_turns)
from .merge import MemoryIndex, merge_into_memory
from .patch import DEFAULT_MAX_PAYLOAD_CHARS, PATCH_TYPES, SemanticPatch
from .persistence import build_state, parse_state, read_state, reid_patches, save_state
from .tokens import CachedCounter, TokenCounter
from .transcript import parse_transcript

logger = logging.getLogger(__name__)

TAG_LEGEND = """How to read the memory lines below:
[CON] constraint: a rule, limit or fact that must keep holding
[DEC] decision: a choice that was made or an action that was agreed
[SLOT] a requested value or preference, written domain.attribute = value
[ENT] a named person, system, organisation, place or product
[STR] structure: how things relate (architecture, schema, steps)
[CODE] a command, identifier or config value to reproduce exactly
[EQ] a formula or calculation rule
"(was X)" means X is the previous value and has been replaced: do not use X.
"[CONFLICTING STATEMENTS]" means the same turn said two different things: ask before relying on it.
"(name) ..." says who said it, e.g. "(assistant)"; lines without a speaker come from the user.
"[!] ... omitted" means the memory budget was too small to show every constraint/decision."""

GROUPED_LEGEND = """How to read the memory below:
Items are sorted into sections (rules and conditions, decisions, current values, facts, ...).
"- Name: item; item; ..." lists items about Name.
"(was X)" means X is the previous value and has been replaced: do not use X.
"[CONFLICTING STATEMENTS]" means the same turn said two different things: ask before relying on it.
"(name)" says who said the items after it on that line, up to the next "(name)"; items before any "(name)" come from the user.
"[!] ... omitted" means the memory budget was too small to show every rule and decision."""

TurnLike = Union[Tuple[str, str], Tuple[str, str, Any], Dict[str, Any]]
DEFAULT_BATCH_TURNS = 8          # turns per extraction call in batched mode
DEFAULT_BATCH_CHARS = 6000       # most turn text (characters) per batched extraction call


def plan_batches(turns: Sequence[Tuple[str, str]], batch_turns: int = DEFAULT_BATCH_TURNS,
                 batch_chars: int = DEFAULT_BATCH_CHARS,
                 max_turn_chars: int = DEFAULT_MAX_TURN_CHARS) -> List[List[Tuple[str, str]]]:
    """Split turns into consecutive batches of at most ``batch_turns`` turns and about
    ``batch_chars`` characters (a single long turn still gets its own batch)."""
    batches: List[List[Tuple[str, str]]] = []
    cur: List[Tuple[str, str]] = []
    chars = 0
    for role, text in turns:
        size = min(len(text), max_turn_chars) if max_turn_chars and max_turn_chars > 0 else len(text)
        if cur and (len(cur) >= max(1, batch_turns) or chars + size > batch_chars):
            batches.append(cur)
            cur, chars = [], 0
        cur.append((role, text))
        chars += size
    if cur:
        batches.append(cur)
    return batches


def _split_times(turns: Iterable[TurnLike]) -> Tuple[list, List[Optional[str]]]:
    """Turns without their time, and the times: a dict's ``time``/``timestamp``/``date``, or a
    tuple's third element (``(role, text, time)``).  A time is any string, e.g. "8 May 2023"."""
    out, times = [], []
    for t in turns:
        when = None
        if isinstance(t, dict):
            when = t.get("time") or t.get("timestamp") or t.get("date")
        elif isinstance(t, (list, tuple)) and len(t) == 3:
            t, when = (t[0], t[1]), t[2]
        out.append(t)
        times.append(None if when is None or not str(when).strip() else str(when).strip())
    return out, times


def _normalize_turns(turns: Iterable[TurnLike]) -> List[Tuple[str, str]]:
    out: List[Tuple[str, str]] = []
    for i, t in enumerate(turns):
        if isinstance(t, dict):
            role = t.get("role") or t.get("speaker") or "user"
            text = t.get("text", t.get("content"))
        elif isinstance(t, (list, tuple)) and len(t) == 2:
            role, text = t
        else:
            raise ValueError(f"turn #{i} must be (role, text) or {{'role':..., 'text':...}}, got {t!r}")
        out.append((str(role or "user"), "" if text is None else str(text)))
    return out


def _validate_budget(budget: Any) -> Union[int, str]:
    if budget == "auto":
        return "auto"
    if isinstance(budget, bool) or not isinstance(budget, (int, float)) or int(budget) < 1 or budget != int(budget):
        raise ValueError(f"budget must be a positive integer or 'auto', got {budget!r}")
    return int(budget)


class DSPMMemory:
    """Conversation memory that extracts typed patches with an LLM and renders
    them under a hard token budget.

    Example::

        from dspm import DSPMMemory, make_client
        mem = DSPMMemory(budget=400, llm_client=make_client("groq"))
        mem.add_turn("user", "Never store card numbers. Refund window is 14 days.")
        mem.add_turn("user", "Make the refund window 30 days instead.")
        print(mem.get_context("refund policy"))

    ``llm_client`` may be a dspm client (:func:`make_client`), an OpenAI/Groq SDK
    client (sync or async; pass ``model=``), an object with ``.chat(messages=...)``
    or a callable.  If omitted, :func:`make_client` is called on first use with
    keys from the environment (GROQ_API_KEY / OPENROUTER_API_KEY / OPENAI_API_KEY).

    All public methods are thread-safe.  LLM calls run outside the internal lock,
    so several threads can extract turns concurrently; merges are order-aware.
    """

    def __init__(self, budget: Union[int, str] = 400, llm_client: Any = None, model: Optional[str] = None,
                 max_extraction_tokens: int = DEFAULT_MAX_TOKENS, ctx_window: int = 8192,
                 response_reserve: int = 2000, on_budget_too_small: str = "raise", *,
                 token_counter: Optional[TokenCounter] = None, embedder: Any = None,
                 lineage: bool = True, json_mode: Union[str, bool] = "auto",
                 parse_retries: int = DEFAULT_PARSE_RETRIES, memory_items: int = DEFAULT_MEMORY_ITEMS,
                 recent_turns: int = 2, history_limit: Optional[int] = 200,
                 heuristic_merge: bool = True, max_payload_chars: int = DEFAULT_MAX_PAYLOAD_CHARS,
                 on_extraction_error: str = "raise", retry: Optional[RetryPolicy] = None,
                 max_turn_chars: int = DEFAULT_MAX_TURN_CHARS, assistant_rank: str = "weighted",
                 order: str = "type", layout: str = "lines", coverage: bool = True, dedupe: bool = True,
                 profile: str = "memory", template_keep: Optional[int] = None, show_time: bool = False):
        self._budget = _validate_budget(budget)
        if profile not in PROFILES:
            raise ValueError(f"profile must be one of {PROFILES}, got {profile!r}")
        self._profile = profile
        if layout not in LAYOUTS:
            raise ValueError(f"layout must be one of {LAYOUTS}, got {layout!r}")
        if on_budget_too_small not in POLICIES:
            raise ValueError(f"on_budget_too_small must be one of {POLICIES}, got {on_budget_too_small!r}")
        if on_extraction_error not in ("raise", "skip"):
            raise ValueError("on_extraction_error must be 'raise' or 'skip'")
        if int(ctx_window) <= int(response_reserve):
            raise ValueError("ctx_window must be larger than response_reserve")
        self._ctx_window = int(ctx_window)
        self._response_reserve = int(response_reserve)
        self._raw_client = llm_client
        self._model = model
        self._retry = retry
        self._client: Any = None
        self._max_extraction_tokens = int(max_extraction_tokens)
        self._json_mode = json_mode
        self._parse_retries = int(parse_retries)
        self._memory_items = int(memory_items)
        self._recent_turns = max(0, int(recent_turns))
        self._history_limit = history_limit
        self._heuristic = bool(heuristic_merge)
        self._max_payload_chars = int(max_payload_chars)
        self._max_turn_chars = int(max_turn_chars)
        self._on_extraction_error = on_extraction_error
        self._counter = CachedCounter(token_counter)
        self._engine = DSPMEngine(budget=self._budget if self._budget != "auto" else 400,
                                  token_counter=token_counter, embedder=embedder, lineage=lineage,
                                  on_budget_too_small=on_budget_too_small, assistant_rank=assistant_rank,
                                  order=order, layout=layout, coverage=coverage, dedupe=dedupe,
                                  template_keep=template_keep, show_time=show_time)
        self._lock = threading.RLock()
        self._init_state()

    def _init_state(self) -> None:
        self._memory: List[SemanticPatch] = []
        self._index = MemoryIndex(self._memory)
        self._turn_history: List[dict] = []
        self._failed: List[dict] = []
        self._error_log: List[dict] = []
        self._revision_log: List[dict] = []
        self._next_turn = 0
        self._conversation_tokens = 0
        self._llm_calls = 0
        self._llm_errors = 0
        self._prompt_tokens = 0
        self._completion_tokens = 0
        self._budget_expansions = 0
        self._last_result: Optional[ContextResult] = None
        self._load_count = 0
        self._turn_times: Dict[int, str] = {}
        self._time_queue: Optional[deque] = None

    def __repr__(self) -> str:
        with self._lock:
            active = sum(1 for p in self._memory if p.status == "active")
            return f"{type(self).__name__}(turns={self._next_turn}, active_patches={active}, budget={self._budget!r})"

    # ------------------------------------------------------------- client
    def _get_client(self) -> Any:
        with self._lock:
            if self._client is None:
                if self._raw_client is None:
                    from .client import make_client
                    self._client = make_client(model=self._model, retry=self._retry)
                else:
                    self._client = ensure_chat_client(self._raw_client, self._model, retry=self._retry)
            return self._client

    @property
    def llm_client(self) -> Any:
        """The (wrapped) client used for extraction; created on first access if needed."""
        return self._get_client()

    def set_llm_client(self, llm_client: Any, model: Optional[str] = None) -> None:
        """Use another client for future extraction calls (e.g. after :meth:`load`)."""
        with self._lock:
            self._raw_client = llm_client
            if model is not None:
                self._model = model
            self._client = None

    # ------------------------------------------------------------- budget
    @property
    def budget(self) -> Union[int, str]:
        return self._budget

    @budget.setter
    def budget(self, value: Union[int, str]) -> None:
        self.set_budget(value)

    def set_budget(self, budget: Union[int, str]) -> None:
        """Change the token budget (a positive integer or ``"auto"``)."""
        value = _validate_budget(budget)
        with self._lock:
            self._budget = value
            if value != "auto":
                self._engine.budget = value

    def _auto_budget_value(self) -> int:
        upper = max(64, self._ctx_window - self._response_reserve - 500)
        target = max(64, min(int(upper * 0.05), 500))
        required = self._engine.required_budget(self._memory)
        return min(max(target, required), upper)

    def required_budget(self) -> int:
        """Smallest budget that renders every active constraint/decision intact (exact)."""
        with self._lock:
            return self._engine.required_budget(self._memory)

    # ------------------------------------------------------------- turns
    def _record_turn(self, turn_index: int, role: str, text: str) -> None:
        if self._time_queue:
            when = self._time_queue.popleft()
            if when:
                self._turn_times[turn_index] = when
        self._turn_history.append({"turn_index": turn_index, "role": role, "text": text})
        self._conversation_tokens += self._counter(text)
        limit = self._history_limit
        if limit is not None and len(self._turn_history) > max(limit, self._recent_turns):
            del self._turn_history[: len(self._turn_history) - max(limit, self._recent_turns)]

    def _recent_before(self, turn_index: int) -> List[Tuple[int, str, str]]:
        if not self._recent_turns:
            return []
        prior = [t for t in self._turn_history if t["turn_index"] < turn_index]
        prior.sort(key=lambda t: t["turn_index"])
        return [(t["turn_index"], t["role"], t["text"]) for t in prior[-self._recent_turns:]]

    def _extract_kwargs(self, role: str, snapshot: List[SemanticPatch],
                        recent: List[Tuple[int, str, str]], log: list) -> Dict[str, Any]:
        return dict(role=role, memory=snapshot, recent_turns=recent,
                    max_tokens=self._max_extraction_tokens, parse_retries=self._parse_retries,
                    json_mode=self._json_mode, max_payload_chars=self._max_payload_chars,
                    memory_items=self._memory_items, error_log=log,
                    max_turn_chars=self._max_turn_chars, profile=self._profile)

    def _record_failure(self, turn_index: int, role: str, text: str, exc: BaseException) -> dict:
        self._llm_errors += 1
        self._llm_calls += 1
        record = {"turn_index": turn_index, "role": role, "text": text,
                  "error_type": type(exc).__name__, "error": str(exc)[:500], "attempts": 1}
        for f in self._failed:
            if f["turn_index"] == turn_index:
                f.update(error_type=record["error_type"], error=record["error"],
                         attempts=int(f.get("attempts", 1)) + 1)
                break
        else:
            self._failed.append(record)
        self._error_log.append({"type": "turn_failed", "turn_index": turn_index,
                                "error": record["error_type"], "message": record["error"]})
        return record

    def _commit(self, res: ExtractionResult, log: list) -> List[SemanticPatch]:
        """Merge an extraction result (caller holds the lock)."""
        self._error_log.extend(log)
        self._llm_calls += res.attempts
        self._prompt_tokens += int(res.usage.get("prompt_tokens", 0))
        self._completion_tokens += int(res.usage.get("completion_tokens", 0))
        for p in res.patches:
            when = self._turn_times.get(p.turn_index)
            if when and not p.meta.get("time"):
                p.meta["time"] = when
        return merge_into_memory(self._memory, res.patches, self._error_log,
                                 heuristic=self._heuristic, index=self._index,
                                 revision_log=self._revision_log)

    def _begin_turn(self, role: str, text: str) -> Tuple[int, List[SemanticPatch], List[Tuple[int, str, str]]]:
        with self._lock:
            turn_index = self._next_turn
            self._next_turn += 1
            recent = self._recent_before(turn_index)
            snapshot = list(self._memory)
            self._record_turn(turn_index, role, text)
        return turn_index, snapshot, recent

    def add_turn(self, role: str, text: str, *, time: Any = None) -> List[SemanticPatch]:
        """Extract patches from one turn and merge them.  Returns the patches stored.

        ``time`` (any string, e.g. "8 May 2023, 1:56 pm"): when the turn was said.  Every item
        from it keeps it in ``meta["time"]``, and ``show_time=True`` prints it on the item's line.

        On failure (after retries) the turn is recorded in :attr:`failed_turns`
        and the error is raised (or, with ``on_extraction_error="skip"``, logged
        and ``[]`` returned).  Retry later with :meth:`retry_failed_turns`.
        """
        role = (role or "user").strip() or "user"
        if text is None or not str(text).strip():
            with self._lock:
                self._error_log.append({"type": "empty_turn_skipped", "turn_index": self._next_turn})
            return []
        text = str(text)
        client = self._get_client()
        if time is not None and str(time).strip():
            with self._lock:
                self._time_queue = deque([str(time).strip()])
        try:
            turn_index, snapshot, recent = self._begin_turn(role, text)
        finally:
            self._time_queue = None
        log: list = []
        try:
            res = extract_turn(text, turn_index, client, **self._extract_kwargs(role, snapshot, recent, log))
        except (ExtractionError, BackendError) as exc:
            with self._lock:
                self._error_log.extend(log)
                self._record_failure(turn_index, role, text, exc)
            if self._on_extraction_error == "raise":
                raise
            return []
        with self._lock:
            return self._commit(res, log)

    def add_turns(self, turns: Iterable[TurnLike], *, batch_turns: int = 1,
                  batch_chars: int = DEFAULT_BATCH_CHARS) -> List[SemanticPatch]:
        """Add several ``(role, text)`` turns in order.

        ``batch_turns=1`` (default): one extraction call per turn.  ``batch_turns=N``: up to N
        consecutive turns (about ``batch_chars`` characters) per call, each batch seeing the memory
        built from the batches before it.  Batching costs far fewer tokens per turn; revisions inside
        one batch are resolved by the model and by entity/attribute keys.
        """
        turns, times = _split_times(turns)
        if batch_turns <= 1:
            stored: List[SemanticPatch] = []
            for (role, text), when in zip(_normalize_turns(turns), times):
                stored.extend(self.add_turn(role, text, time=when))
            return stored
        kept = [when for (_, text), when in zip(_normalize_turns(turns), times)
                if text is not None and str(text).strip()]
        items = self._clean_turns(turns)
        if not items:
            return []
        client = self._get_client()
        stored = []
        self._time_queue = deque(kept) if any(kept) else None
        try:
            stored = self._add_batches(items, client, batch_turns, batch_chars)
        finally:
            self._time_queue = None
        return stored

    def _add_batches(self, items, client, batch_turns: int, batch_chars: int) -> List[SemanticPatch]:
        stored: List[SemanticPatch] = []
        for batch in plan_batches(items, batch_turns, batch_chars, self._max_turn_chars):
            own, snapshot, recent = self._begin_batch(batch)
            log: list = []
            try:
                res = extract_turns(own, client, **self._batch_kwargs(own, snapshot, recent, log))
            except (ExtractionError, BackendError) as exc:
                with self._lock:
                    self._error_log.extend(log)
                    self._record_batch_failure(own, exc)
                if self._on_extraction_error == "raise":
                    raise
                continue
            with self._lock:
                stored.extend(self._commit(res, log))
        return stored

    # helpers shared with AsyncDSPMMemory
    def _clean_turns(self, turns: Iterable[TurnLike]) -> List[Tuple[str, str]]:
        items = []
        for role, text in _normalize_turns(turns):
            if text is None or not str(text).strip():
                with self._lock:
                    self._error_log.append({"type": "empty_turn_skipped", "turn_index": self._next_turn})
                continue
            items.append(((role or "user").strip() or "user", str(text)))
        return items

    def _begin_batch(self, batch: List[Tuple[str, str]]):
        with self._lock:
            start = self._next_turn
            self._next_turn += len(batch)
            recent = self._recent_before(start)
            snapshot = list(self._memory)
            own = []
            for i, (role, text) in enumerate(batch):
                self._record_turn(start + i, role, text)
                own.append((start + i, role, text))
        return own, snapshot, recent

    def _batch_kwargs(self, own, snapshot, recent, log) -> Dict[str, Any]:
        return dict(memory=snapshot, recent_turns=recent,
                    max_tokens=batch_max_tokens(len(own), self._max_extraction_tokens),
                    parse_retries=self._parse_retries, json_mode=self._json_mode,
                    max_payload_chars=self._max_payload_chars, memory_items=self._memory_items,
                    error_log=log, max_turn_chars=self._max_turn_chars, profile=self._profile)

    def _record_batch_failure(self, own, exc: BaseException) -> None:
        """Record every turn of a failed batch for :meth:`retry_failed_turns` (one failed call)."""
        for k, (idx, role, text) in enumerate(own):
            self._record_failure(idx, role, text, exc)
            if k:                                    # one call failed, not one per turn
                self._llm_calls -= 1
                self._llm_errors -= 1

    def add_transcript(self, text: str, *, speakers: Optional[Iterable[str]] = None,
                       roles: Optional[Dict[str, str]] = None, batch_turns: int = DEFAULT_BATCH_TURNS,
                       batch_chars: int = DEFAULT_BATCH_CHARS) -> List[SemanticPatch]:
        """Add a plain-text dialogue of ``Name: text`` lines, any number of speakers.

        Every speaker keeps their name (``(Caregiver) ...`` in the memory).  See
        :func:`dspm.parse_transcript` for ``speakers`` and ``roles``.  Turns are extracted
        ``batch_turns`` at a time (default 8; ``1`` = one call per turn).
        """
        return self.add_turns(parse_transcript(text, speakers=speakers, roles=roles),
                              batch_turns=batch_turns, batch_chars=batch_chars)

    def add_patches(self, patches: Iterable[SemanticPatch]) -> List[SemanticPatch]:
        """Merge patches you created yourself (no LLM call)."""
        patches = list(patches)
        with self._lock:
            stored = merge_into_memory(self._memory, patches, self._error_log,
                                       heuristic=self._heuristic, index=self._index,
                                       revision_log=self._revision_log)
            if patches:
                self._next_turn = max(self._next_turn, max(p.turn_index for p in patches) + 1)
            return stored

    def retry_failed_turns(self) -> List[SemanticPatch]:
        """Re-extract turns that failed earlier (in turn order).  Returns the patches stored."""
        with self._lock:
            pending = sorted(self._failed, key=lambda f: f["turn_index"])
        if not pending:
            return []
        client = self._get_client()
        added: List[SemanticPatch] = []
        for f in pending:
            with self._lock:
                snapshot = list(self._memory)
                recent = self._recent_before(f["turn_index"])
            log: list = []
            try:
                res = extract_turn(f["text"], f["turn_index"], client,
                                   **self._extract_kwargs(f["role"], snapshot, recent, log))
            except (ExtractionError, BackendError) as exc:
                with self._lock:
                    self._error_log.extend(log)
                    self._record_failure(f["turn_index"], f["role"], f["text"], exc)
                if self._on_extraction_error == "raise":
                    raise
                continue
            with self._lock:
                self._failed = [x for x in self._failed if x["turn_index"] != f["turn_index"]]
                added.extend(self._commit(res, log))
        return added

    # ------------------------------------------------------------- context
    def select(self, query: str = "") -> ContextResult:
        """Build the context and return the full :class:`ContextResult` (text + diagnostics)."""
        with self._lock:
            if self._budget == "auto":
                self._engine.budget = self._auto_budget_value()
            else:
                self._engine.budget = self._budget
            turn = max(self._next_turn - 1, 0)
            res = self._engine.select(self._memory, query or "", turn)
            if res.expanded_from is not None:
                self._budget_expansions += 1
            self._last_result = res
            return res

    def get_context(self, query: str = "", *, with_legend: bool = False) -> str:
        """The memory rendered for your prompt, within the budget.

        ``query`` (e.g. the user's latest message) ranks the optional items;
        constraints and decisions are always included (subject to
        ``on_budget_too_small``).  ``with_legend`` prepends :data:`TAG_LEGEND`
        (the legend is not counted against the budget).
        """
        text = self.select(query).text
        if with_legend and text:
            return self.get_tag_legend() + "\n\n" + text
        return text

    def get_tag_legend(self) -> str:
        """Explanation of the memory format (tags or grouped sections), for your system prompt."""
        return GROUPED_LEGEND if self._engine.layout == "grouped" else TAG_LEGEND

    @property
    def layout(self) -> str:
        return self._engine.layout

    # ------------------------------------------------------------- views
    @property
    def error_log(self) -> List[dict]:
        """Problems and adjustments: parse failures, unknown types, truncated payloads,
        failed turns, conflicts, unknown references ... (dicts with a ``type`` key)."""
        return self._error_log

    @property
    def revision_log(self) -> List[dict]:
        """Normal memory events: which patch superseded/cancelled which, duplicates skipped."""
        return self._revision_log

    @property
    def critical_patches(self) -> List[SemanticPatch]:
        """Active constraints and decisions."""
        with self._lock:
            return [p for p in self._memory if p.status == "active" and p.is_critical]

    @property
    def all_patches(self) -> List[SemanticPatch]:
        """Active patches (current knowledge)."""
        with self._lock:
            return [p for p in self._memory if p.status == "active"]

    @property
    def patch_history(self) -> List[SemanticPatch]:
        """Superseded and cancelled patches, oldest first."""
        with self._lock:
            return [p for p in self._memory if p.status != "active"]

    def patches(self, include_history: bool = False) -> List[SemanticPatch]:
        with self._lock:
            return list(self._memory) if include_history else [p for p in self._memory if p.status == "active"]

    @property
    def turn_history(self) -> List[dict]:
        with self._lock:
            return [dict(t) for t in self._turn_history]

    @property
    def failed_turns(self) -> List[dict]:
        with self._lock:
            return [dict(f) for f in self._failed]

    @property
    def conflicts(self) -> List[Tuple[SemanticPatch, SemanticPatch]]:
        """Pairs of active patches flagged as conflicting (same turn, different values)."""
        with self._lock:
            by_id = {p.patch_id: p for p in self._memory if p.status == "active"}
            pairs, seen = [], set()
            for p in by_id.values():
                for q_id in p.conflict_with:
                    q = by_id.get(q_id)
                    key = tuple(sorted((p.patch_id, q_id)))
                    if q is not None and key not in seen:
                        seen.add(key)
                        pairs.append((p, q))
            return pairs

    @property
    def last_result(self) -> Optional[ContextResult]:
        return self._last_result

    @property
    def stats(self) -> Dict[str, Any]:
        """Metrics.  ``crr`` is the share (%) of active constraints/decisions rendered
        intact in the last context (``None`` before the first :meth:`get_context`)."""
        with self._lock:
            active = [p for p in self._memory if p.status == "active"]
            crit = [p for p in active if self._engine.is_guaranteed(p)]
            res = self._last_result
            coverage = res.critical_coverage if res is not None else None
            trr = 0.0
            if res is not None and self._conversation_tokens > 0:
                trr = round((1 - res.tokens / self._conversation_tokens) * 100, 1)
            return {
                "turns": self._next_turn,
                "total_patches": len(active),
                "active_patches": len(active),
                "superseded_patches": sum(1 for p in self._memory if p.status == "superseded"),
                "cancelled_patches": sum(1 for p in self._memory if p.status == "cancelled"),
                "by_type": {t: sum(1 for p in active if p.patch_type == t) for t in PATCH_TYPES},
                "critical_total": len(crit),
                "critical_selected": res.critical_rendered if res is not None else 0,
                "critical_omitted": len(res.omitted_criticals) if res is not None else 0,
                "crr": coverage,
                "critical_coverage": coverage,
                "trr_by_conversation": trr,
                "budget": self._budget,
                "effective_budget": res.budget if res is not None else None,
                "required_budget": self._engine.required_budget(self._memory),
                "budget_expansions": self._budget_expansions,
                "context_mode": res.mode if res is not None else None,
                "dense_mode": ({"full": "off", "empty": "off"}.get(res.mode, res.mode)
                               if res is not None else "off"),
                "conversation_tokens": self._conversation_tokens,
                "patch_tokens": sum(self._counter(p.render("full")) for p in active),
                "context_tokens": res.tokens if res is not None else 0,
                "context_built": res is not None,
                "llm_calls": self._llm_calls,
                "llm_errors": self._llm_errors,
                "prompt_tokens": self._prompt_tokens,
                "completion_tokens": self._completion_tokens,
                "failed_turns": len(self._failed),
                "conflicts": len(self.conflicts),
                "error_log_entries": len(self._error_log),
                "revisions": sum(1 for e in self._revision_log if e["type"] in ("superseded", "cancelled")),
            }

    # ------------------------------------------------------------- persistence
    def _counters(self) -> Dict[str, Any]:
        return {"conversation_tokens": self._conversation_tokens, "llm_calls": self._llm_calls,
                "llm_errors": self._llm_errors, "prompt_tokens": self._prompt_tokens,
                "completion_tokens": self._completion_tokens, "budget_expansions": self._budget_expansions}

    def save(self, path: str) -> None:
        """Save memory (active + history), turn history and failed turns atomically."""
        save_state(path, self.state_dict())

    def state_dict(self) -> Dict[str, Any]:
        """The saved form of this memory as a JSON-ready dict (what :meth:`save` writes)."""
        with self._lock:
            return build_state(patches=self._memory, next_turn=self._next_turn, budget=self._budget,
                               turn_history=self._turn_history, failed_turns=self._failed,
                               counters=self._counters())

    def load_state_dict(self, data: Dict[str, Any], strict: bool = True) -> List[str]:
        """Replace this memory with a dict from :meth:`state_dict`.  Returns warnings."""
        return self._apply_state(parse_state(data, strict=strict), "replace", False)

    def load(self, path: str, strict: bool = True, mode: str = "replace", *,
             restore_budget: bool = False) -> List[str]:
        """Load a file written by :meth:`save` (or by dspm 0.6.x).  Returns warnings.

        ``mode="replace"`` (default) restores the saved state exactly, replacing
        the current memory.  ``mode="merge"`` adds the saved patches to the current
        memory; where both describe the same fact, the *current* memory wins and
        the saved version is kept as history.  ``strict=True`` (default) raises
        :class:`CorruptMemoryError` on any problem; ``strict=False`` skips
        malformed parts and returns warnings.  An unreadable file always raises.
        ``restore_budget=True`` also applies the budget stored in the file
        (by default the budget this instance was created with is kept).
        """
        if mode not in ("replace", "merge"):
            raise ValueError(f"load mode must be 'replace' or 'merge', got {mode!r}")
        return self._apply_state(read_state(path, strict=strict), mode, restore_budget)

    def _apply_state(self, state, mode: str, restore_budget: bool) -> List[str]:
        warnings = list(state.warnings)
        with self._lock:
            if mode == "replace":
                self._memory = []
                self._index = MemoryIndex(self._memory)
                if state.legacy:
                    merge_into_memory(self._memory, sorted(state.patches, key=lambda p: p.turn_index),
                                      self._error_log, heuristic=self._heuristic, index=self._index,
                                      revision_log=self._revision_log)
                else:
                    for p in state.patches:
                        self._memory.append(p)
                        self._index.add(p)
                self._turn_history = list(state.turn_history)
                self._failed = list(state.failed_turns)
                self._next_turn = state.next_turn
                c = state.counters
                self._conversation_tokens = int(c.get("conversation_tokens", 0))
                self._llm_calls = int(c.get("llm_calls", 0))
                self._llm_errors = int(c.get("llm_errors", 0))
                self._prompt_tokens = int(c.get("prompt_tokens", 0))
                self._completion_tokens = int(c.get("completion_tokens", 0))
                self._budget_expansions = int(c.get("budget_expansions", 0))
                self._last_result = None
                if restore_budget and state.budget is not None:
                    try:
                        self.set_budget(state.budget)
                    except ValueError:
                        warnings.append(f"ignored invalid saved budget {state.budget!r}")
            else:
                self._load_count += 1
                incoming = sorted(state.patches, key=lambda p: p.turn_index)
                reid_patches(incoming, f"m{self._load_count}_")
                active_in = [p for p in incoming if p.status == "active"]
                history_in = [p for p in incoming if p.status != "active"]
                for p in history_in:
                    self._memory.append(p)
                    self._index.add(p)
                merge_into_memory(self._memory, active_in, self._error_log, heuristic=self._heuristic,
                                  index=self._index, prefer_existing=True,
                                  revision_log=self._revision_log)
                self._next_turn = max(self._next_turn, state.next_turn)
                self._conversation_tokens += int(state.counters.get("conversation_tokens", 0))
            for w in warnings:
                self._error_log.append({"type": "load_warning", "message": w})
        return warnings

    def reset(self) -> None:
        """Forget everything (configuration and client are kept)."""
        with self._lock:
            self._init_state()
