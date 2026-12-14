# dspm/async_memory.py - AsyncDSPMMemory (v0.6.4)
#
# Concurrent batch extraction with auto sync/async client support.
#
# v0.6.4 fix: detects whether llm_client.chat.completions.create is a
# coroutine (AsyncOpenAI) or a regular function (sync OpenAI). Sync clients
# are auto-wrapped with asyncio.to_thread so the call still runs concurrently
# across turns without raising
#   "TypeError: object ChatCompletion can't be used in 'await' expression"
#
# 2-pass design:
#   Pass 1: extract patches from every turn concurrently (semaphore-bounded)
#   Pass 2: merge patches sequentially into memory (order-sensitive within slot_key)
#
# API mirrors DSPMMemory so callers can swap mem <-> amem with minimal change.

import asyncio
import logging
import math
from typing import List, Optional

from .patch     import SemanticPatch, count_tokens
from .engine    import DSPMEngine, CRITICAL_TYPES, BudgetTooSmallError
from .extractor import extract_patches, merge_into_memory, ExtractionError
from .client    import FatalBackendError

logger = logging.getLogger(__name__)


def _is_async_client(client) -> bool:
    """Return True if client.chat.completions.create is a coroutine function."""
    try:
        import inspect
        create = client.chat.completions.create
        return inspect.iscoroutinefunction(create)
    except Exception:
        return False


class _AsyncShim:
    """Wraps any OpenAI-compatible client so .chat(**kw) is always SYNC.

    extract_patches is a sync function — it calls llm_client.chat(**kw) and
    expects a ChatCompletion object back, not a coroutine. So _AsyncShim.chat
    must be a regular sync method.

    If the underlying client is sync (openai.OpenAI), call create() directly.
    If the underlying client is async (openai.AsyncOpenAI), we're running
    inside asyncio.to_thread (no running event loop in this thread), so we
    create a new loop via asyncio.run() and block on the async create().
    """
    def __init__(self, client, model: str):
        self._client  = client
        self._model   = model
        self._async   = _is_async_client(client)
        self.n_calls  = 0
        self.n_errors = 0

    def chat(self, **kwargs):
        kwargs["model"] = self._model
        self.n_calls += 1
        try:
            if self._async:
                # We're in a worker thread (via asyncio.to_thread) with no
                # running event loop. asyncio.run() creates one, runs the
                # coroutine, and closes it. Blocks until done.
                resp = asyncio.run(self._client.chat.completions.create(**kwargs))
            else:
                resp = self._client.chat.completions.create(**kwargs)
        except Exception as e:
            self.n_errors += 1
            status = getattr(e, "status_code", None)
            if status in (400, 401, 403, 404):
                raise FatalBackendError(f"HTTP {status}: {str(e)[:200]}") from e
            raise

        content = (resp.choices[0].message.content or "").strip()
        if not content:
            new_max = int(kwargs.get("max_tokens", 256)) * 2
            kwargs["max_tokens"] = new_max
            self.n_calls += 1
            try:
                if self._async:
                    resp = asyncio.run(self._client.chat.completions.create(**kwargs))
                else:
                    resp = self._client.chat.completions.create(**kwargs)
            except Exception as e:
                self.n_errors += 1
                status = getattr(e, "status_code", None)
                if status in (400, 401, 403, 404):
                    raise FatalBackendError(f"HTTP {status}: {str(e)[:200]}") from e
                raise
            content = (resp.choices[0].message.content or "").strip()
            if not content:
                raise RuntimeError("LLM returned empty content after max_tokens retry")
        return resp


class AsyncDSPMMemory:
    """Async batch-extraction wrapper around DSPMEngine.

    Constructor:
        budget           - token budget for compressed context
        llm_client       - OpenAI-compatible client (sync OR async). Auto-detected.
        model            - model name to pass to create()
        max_concurrency  - semaphore bound for concurrent extraction (default 10)
        on_budget_too_small - "raise" (default) | "expand"
        ctx_window, response_reserve, max_extraction_tokens - same as DSPMMemory
    """
    def __init__(self, budget: int = 400, llm_client=None, model: str = "gpt-4o-mini",
                 max_concurrency: int = 10,
                 on_budget_too_small: str = "raise",
                 ctx_window: int = 128_000, response_reserve: int = 4_000,
                 max_extraction_tokens: int = 4000):
        if llm_client is None:
            raise RuntimeError("AsyncDSPMMemory needs an llm_client")
        if on_budget_too_small not in ("raise", "expand"):
            raise ValueError(
                f"on_budget_too_small must be 'raise' or 'expand', got {on_budget_too_small!r}"
            )
        self.budget        = budget
        self._llm_client   = llm_client
        self._model        = model
        self._max_conc     = max(1, int(max_concurrency))
        self._on_budget_too_small = on_budget_too_small
        self._ctx_window   = ctx_window
        self._response_reserve = response_reserve
        self._max_extraction_tokens = max_extraction_tokens

        self._memory       = []
        self._deleted_patches = []
        self._turn_index   = 0
        self._conversation_tokens = 0
        self._patch_tokens = 0
        self._llm_calls    = 0
        self._llm_errors   = 0
        self._error_log    = []
        self._last_selected = []
        self._context_tokens = 0
        self._budget_expansions = 0
        self._engine       = DSPMEngine(budget=budget)

    # ── public API ────────────────────────────────────────────────
    async def async_add_turns_batch(self, turns) -> List[SemanticPatch]:
        """Pass 1: extract patches from every turn concurrently.
        Pass 2: merge sequentially into memory.
        Returns the list of all patches added this call.
        """
        sem = asyncio.Semaphore(self._max_conc)

        async def extract_one(idx, role_text):
            role, text = role_text
            shim = _AsyncShim(self._llm_client, self._model)
            async with sem:
                try:
                    patches = await asyncio.to_thread(
                        extract_patches,
                        turn_text=text,
                        turn_index=idx,
                        llm_client=shim,
                        recent_context="",
                        dialogue_name="dspm_async",
                        max_tokens=self._max_extraction_tokens,
                    )
                except ExtractionError as e:
                    logger.warning("async extract turn %d failed: %s", idx, e)
                    self._error_log.append({"turn": idx, "error": str(e)})
                    return idx, []
                except FatalBackendError as e:
                    logger.error("async extract turn %d FATAL: %s", idx, e)
                    self._error_log.append({"turn": idx, "fatal": str(e)})
                    return idx, []
                except Exception as e:
                    logger.warning("async extract turn %d: %s: %s",
                                   idx, type(e).__name__, str(e)[:120])
                    self._error_log.append({"turn": idx,
                                            "error": f"{type(e).__name__}: {e}"})
                    return idx, []
            self._llm_calls += shim.n_calls
            self._llm_errors += shim.n_errors
            return idx, patches

        print(f"  Extracting {len(turns)} turns concurrently "
              f"(max_concurrency={self._max_conc})...", flush=True)
        results = await asyncio.gather(
            *[extract_one(i, t) for i, t in enumerate(turns)]
        )

        # Pass 2: sequential merge, turn-index order
        all_new = []
        for idx, patches in sorted(results, key=lambda r: r[0]):
            for p in patches:
                all_new.append(p)
            merge_into_memory(self._memory, patches)
            self._turn_index = max(self._turn_index, idx + 1)
        self._patch_tokens = sum(p.token_cost for p in self._memory)
        return all_new

    def get_context(self, query: str = "") -> str:
        """Compress memory into the context string under budget. Sync call."""
        q = query or "summarise"
        for attempt in (1, 2, 3):
            try:
                selected, _ = self._engine.compress(self._memory, q,
                                                    self._turn_index - 1)
                break
            except BudgetTooSmallError:
                if self._on_budget_too_small != "expand" or attempt == 3:
                    raise
                n_crit = sum(1 for p in self._memory
                             if p.patch_type in CRITICAL_TYPES)
                floor = DSPMEngine.min_budget_for_crr(max(n_crit, 1))
                factor = 1.2 if attempt == 1 else 2.0
                new_budget = max(self.budget + 1, int(math.ceil(floor * factor)))
                logger.warning(
                    "AsyncDSPMMemory budget %d below CRR floor (%d for %d criticals) "
                    "— auto-expanded to %d",
                    self.budget, floor, n_crit, new_budget,
                )
                self.budget = new_budget
                self._engine.budget = new_budget
                self._budget_expansions += 1

        self._last_selected = selected
        self._context_tokens = sum(p.token_cost for p in selected)
        return self._engine.build_context(selected)

    # ── properties mirroring DSPMMemory ────────────────────────────
    @property
    def all_patches(self) -> List[SemanticPatch]:
        return list(self._memory)

    @property
    def critical_patches(self) -> List[SemanticPatch]:
        return [p for p in self._memory if p.patch_type in CRITICAL_TYPES]

    @property
    def error_log(self) -> list:
        return self._error_log

    @property
    def stats(self) -> dict:
        critical_total    = sum(1 for p in self._memory
                                if p.patch_type in {"constraint", "decision"})
        critical_selected = sum(1 for p in self._last_selected
                                if p.patch_type in {"constraint", "decision"})
        crr = 100.0
        if self._last_selected:
            crr = (critical_selected / critical_total * 100
                   if critical_total > 0 else 0.0)
        trr = 0.0
        if self._conversation_tokens > 0:
            trr = round((1 - self._context_tokens / self._conversation_tokens) * 100, 1)
        return {
            "turns": self._turn_index,
            "total_patches": len(self._memory),
            "critical_total": critical_total,
            "critical_selected": critical_selected,
            "crr": round(crr, 1),
            "trr_by_conversation": trr,
            "budget": self.budget,
            "conversation_tokens": self._conversation_tokens,
            "patch_tokens": self._patch_tokens,
            "context_tokens": self._context_tokens,
            "context_built": len(self._last_selected) > 0,
            "llm_calls": self._llm_calls,
            "llm_errors": self._llm_errors,
            "budget_expansions": self._budget_expansions,
            "required_budget": DSPMEngine.min_budget_for_crr(max(critical_total, 1)),
        }

    def reset(self):
        self._memory = []
        self._turn_index = 0
        self._last_selected = []
        self._error_log = []
        self._budget_expansions = 0