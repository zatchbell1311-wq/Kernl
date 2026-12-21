"""AsyncDSPMMemory: DSPMMemory plus asyncio extraction (single turns and concurrent batches)."""
from __future__ import annotations

import asyncio
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

from .errors import BackendError, BatchExtractionError, ExtractionError
from .extractor import DEFAULT_MAX_TOKENS, aextract_turn, aextract_turns
from .memory import (DEFAULT_BATCH_CHARS, DEFAULT_BATCH_TURNS, DSPMMemory, TurnLike, _normalize_turns,
                     plan_batches)
from .patch import SemanticPatch
from .transcript import parse_transcript


class AsyncDSPMMemory(DSPMMemory):
    """Async variant of :class:`DSPMMemory`.

    * ``await mem.add_turn_async(role, text)`` - one turn, with the up-to-date memory.
    * ``await mem.async_add_turns_batch(turns)`` - many turns extracted concurrently
      (bounded by ``max_concurrency``) and merged in turn order.  Turn indices
      continue from earlier batches.  Each turn sees the memory as it was when the
      batch started plus the raw text of the turns just before it; with
      ``max_concurrency=1`` turns are processed one after another, each seeing
      everything extracted before it (most accurate revision tracking).
    * Async SDK clients (``AsyncOpenAI``, ``AsyncGroq``) are awaited natively;
      sync clients run in worker threads.

    All synchronous methods of :class:`DSPMMemory` remain available.
    """

    def __init__(self, budget: Union[int, str] = 400, llm_client: Any = None, model: Optional[str] = None,
                 max_concurrency: int = 4, on_budget_too_small: str = "raise",
                 ctx_window: int = 128_000, response_reserve: int = 4_000,
                 max_extraction_tokens: int = DEFAULT_MAX_TOKENS, **kwargs: Any):
        super().__init__(budget, llm_client, model, max_extraction_tokens, ctx_window, response_reserve,
                         on_budget_too_small, **kwargs)
        self._max_conc = max(1, int(max_concurrency))

    async def _aget_client(self) -> Any:
        if self._client is None and self._raw_client is None:
            return await asyncio.to_thread(self._get_client)   # make_client may do network I/O
        return self._get_client()

    async def add_turn_async(self, role: str, text: str) -> List[SemanticPatch]:
        """Async version of :meth:`DSPMMemory.add_turn`."""
        role = (role or "user").strip() or "user"
        if text is None or not str(text).strip():
            with self._lock:
                self._error_log.append({"type": "empty_turn_skipped", "turn_index": self._next_turn})
            return []
        text = str(text)
        client = await self._aget_client()
        turn_index, snapshot, recent = self._begin_turn(role, text)
        log: list = []
        try:
            res = await aextract_turn(text, turn_index, client,
                                      **self._extract_kwargs(role, snapshot, recent, log))
        except (ExtractionError, BackendError) as exc:
            with self._lock:
                self._error_log.extend(log)
                self._record_failure(turn_index, role, text, exc)
            if self._on_extraction_error == "raise":
                raise
            return []
        with self._lock:
            return self._commit(res, log)

    async def async_add_turns_batch(self, turns: Iterable[TurnLike], on_error: str = "raise") -> List[SemanticPatch]:
        """Extract many turns concurrently and merge them in turn order.

        Returns the patches stored.  If some turns fail, the successful ones are
        merged first; then :class:`BatchExtractionError` is raised (``on_error="raise"``,
        default) or the failures are only recorded (``on_error="skip"``).  Failed
        turns are listed in :attr:`failed_turns` and can be retried with
        :meth:`retry_failed_turns_async`.
        """
        if on_error not in ("raise", "skip"):
            raise ValueError("on_error must be 'raise' or 'skip'")
        items = [(r, t) for r, t in _normalize_turns(turns)]
        items = [((r or "user").strip() or "user", t) for r, t in items if t and t.strip()]
        if not items:
            return []
        client = await self._aget_client()

        if self._max_conc == 1:
            added: List[SemanticPatch] = []
            failed: List[dict] = []
            for role, text in items:
                try:
                    added.extend(await self._add_turn_recorded(client, role, text))
                except (ExtractionError, BackendError) as exc:
                    failed.append(self._failure_dict(exc, role, text))
            return self._finish_batch(added, failed, len(items), on_error)

        with self._lock:
            start = self._next_turn
            self._next_turn += len(items)
            prior = self._recent_before(start)
            snapshot = list(self._memory)
            for i, (role, text) in enumerate(items):
                self._record_turn(start + i, role, text)
        sem = asyncio.Semaphore(self._max_conc)
        own = [(start + i, role, text) for i, (role, text) in enumerate(items)]

        async def one(i: int) -> Tuple[int, Any, list]:
            idx, role, text = own[i]
            recent = (prior + own[:i])[-self._recent_turns:] if self._recent_turns else []
            log: list = []
            async with sem:
                try:
                    res = await aextract_turn(text, idx, client,
                                              **self._extract_kwargs(role, snapshot, recent, log))
                except (ExtractionError, BackendError) as exc:
                    return i, exc, log
            return i, res, log

        results = await asyncio.gather(*(one(i) for i in range(len(own))), return_exceptions=True)
        added = []
        failed = []
        unexpected: Optional[BaseException] = None
        with self._lock:
            ordered = []
            for pos, r in enumerate(results):
                if isinstance(r, BaseException):        # a bug or cancellation, not a provider error
                    unexpected = unexpected or r
                    idx, role, text = own[pos]
                    self._record_failure(idx, role, text, r)
                    failed.append({"turn_index": idx, "role": role, "text": text,
                                   "error_type": type(r).__name__, "error": str(r)[:500]})
                    continue
                ordered.append(r)
            for i, outcome, log in sorted(ordered, key=lambda r: r[0]):
                idx, role, text = own[i]
                if isinstance(outcome, BaseException):
                    self._error_log.extend(log)
                    rec = self._record_failure(idx, role, text, outcome)
                    failed.append({"turn_index": idx, "role": role, "text": text,
                                   "error_type": rec["error_type"], "error": rec["error"]})
                    continue
                added.extend(self._commit(outcome, log))
        if unexpected is not None:
            raise unexpected
        return self._finish_batch(added, failed, len(items), on_error)

    async def add_turns_async(self, turns: Iterable[TurnLike], *, batch_turns: int = DEFAULT_BATCH_TURNS,
                              batch_chars: int = DEFAULT_BATCH_CHARS) -> List[SemanticPatch]:
        """Async :meth:`DSPMMemory.add_turns` with batching: up to ``batch_turns`` turns per call,
        batches one after another (each sees the memory of the batches before it)."""
        if batch_turns <= 1:
            stored: List[SemanticPatch] = []
            for role, text in _normalize_turns(turns):
                stored.extend(await self.add_turn_async(role, text))
            return stored
        items = self._clean_turns(turns)
        if not items:
            return []
        client = await self._aget_client()
        stored = []
        for batch in plan_batches(items, batch_turns, batch_chars, self._max_turn_chars):
            own, snapshot, recent = self._begin_batch(batch)
            log: list = []
            try:
                res = await aextract_turns(own, client, **self._batch_kwargs(own, snapshot, recent, log))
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

    async def async_add_transcript(self, text: str, *, speakers: Optional[Iterable[str]] = None,
                                   roles: Optional[Dict[str, str]] = None, batch_turns: int = DEFAULT_BATCH_TURNS,
                                   batch_chars: int = DEFAULT_BATCH_CHARS,
                                   on_error: str = "raise") -> List[SemanticPatch]:
        """Async :meth:`DSPMMemory.add_transcript`.  With ``batch_turns > 1`` (default 8) turns are
        extracted in batches, one batch after another; with ``batch_turns=1`` through
        :meth:`async_add_turns_batch` (one call per turn, concurrent up to ``max_concurrency``)."""
        turns = parse_transcript(text, speakers=speakers, roles=roles)
        if batch_turns > 1:
            return await self.add_turns_async(turns, batch_turns=batch_turns, batch_chars=batch_chars)
        return await self.async_add_turns_batch(turns, on_error=on_error)

    async def _add_turn_recorded(self, client: Any, role: str, text: str) -> List[SemanticPatch]:
        turn_index, snapshot, recent = self._begin_turn(role, text)
        log: list = []
        try:
            res = await aextract_turn(text, turn_index, client,
                                      **self._extract_kwargs(role, snapshot, recent, log))
        except (ExtractionError, BackendError) as exc:
            with self._lock:
                self._error_log.extend(log)
                self._record_failure(turn_index, role, text, exc)
            exc.dspm_turn_index = turn_index  # type: ignore[attr-defined]
            raise
        with self._lock:
            return self._commit(res, log)

    @staticmethod
    def _failure_dict(exc: BaseException, role: str, text: str) -> dict:
        return {"turn_index": getattr(exc, "dspm_turn_index", getattr(exc, "turn_index", None)),
                "role": role, "text": text, "error_type": type(exc).__name__, "error": str(exc)[:500]}

    @staticmethod
    def _finish_batch(added: List[SemanticPatch], failed: List[dict], total: int,
                      on_error: str) -> List[SemanticPatch]:
        if failed and on_error == "raise":
            raise BatchExtractionError(
                f"{len(failed)} of {total} turn(s) failed; the other turns were merged. "
                f"Retry with retry_failed_turns_async().", failed=failed, added=added)
        return added

    async def retry_failed_turns_async(self) -> List[SemanticPatch]:
        """Re-extract failed turns one by one (each sees the current memory)."""
        with self._lock:
            pending = sorted(self._failed, key=lambda f: f["turn_index"])
        if not pending:
            return []
        client = await self._aget_client()
        added: List[SemanticPatch] = []
        for f in pending:
            with self._lock:
                snapshot = list(self._memory)
                recent = self._recent_before(f["turn_index"])
            log: list = []
            try:
                res = await aextract_turn(f["text"], f["turn_index"], client,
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
