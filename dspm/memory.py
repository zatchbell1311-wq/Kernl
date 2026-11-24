# dspm/memory.py - DSPMMemory high-level wrapper (v0.6.3)
import json
import logging
import math
import time
from typing import List, Optional

from .patch     import SemanticPatch, count_tokens
from .engine    import DSPMEngine, CRITICAL_TYPES, BudgetTooSmallError
from .extractor import extract_patches, merge_into_memory, ExtractionError
from .client    import FatalBackendError

logger = logging.getLogger(__name__)


# v0.6.3: ready-to-paste legend so downstream LLMs understand DSPM tags.
# Piotr used this manually via --tag-legend in his benchmark; now it is
# built in: `mem.get_tag_legend()` -> prepend to your system prompt.
TAG_LEGEND = """Legend for memory tags:
[CON]  = hard constraint or rule - treat as a strict requirement
[DEC]  = decision or revision - the latest value is authoritative
[SLOT] = slot-value pair from a user request (e.g. hotel.area = east)
[CODE] = technology / implementation choice
[EQ]   = formula or numerical spec
[ENT]  = named system, tool or organisation
[STR]  = schema, format or workflow pattern"""


class DSPMMemory:
    """
    High-level wrapper around DSPMEngine.

    Simple usage:
        from openai import OpenAI
        from dspm import DSPMMemory

        llm = OpenAI(api_key="sk-...")
        mem = DSPMMemory(budget=400, llm_client=llm, model="gpt-4o-mini")

        mem.add_turn("user", "Always return JSON. Max fee 0.5%.")
        mem.add_turn("user", "Change max fee to 0.3%.")

        print(mem.get_context())
        print(mem.stats)
    """

    def __init__(
        self,
        budget=400,
        llm_client=None,
        model: str = "gpt-4o-mini",
        max_extraction_tokens: int = 2000,
        ctx_window: int = 8192,
        response_reserve: int = 2000,
        on_budget_too_small: str = "raise",   # v0.6.3: "raise" (default) | "expand"
    ):
        if on_budget_too_small not in ("raise", "expand"):
            raise ValueError(
                f"on_budget_too_small must be 'raise' or 'expand', got {on_budget_too_small!r}"
            )
        # v0.6.2: AUTO budget mode
        self._auto_budget = (budget == "auto")
        self._ctx_window = ctx_window
        self._response_reserve = response_reserve
        if self._auto_budget:
            budget = 400  # start with default, will adjust after extraction
        self.budget      = budget
        self._llm_client = llm_client
        self._model      = model
        self._max_extraction_tokens = max_extraction_tokens
        self._on_budget_too_small = on_budget_too_small
        self._engine     = DSPMEngine(budget=budget)
        self._memory: List[SemanticPatch] = []
        self._turn_index = 0
        self._last_selected: List[SemanticPatch] = []
        self._last_query   = ""
        self._error_log: List[dict] = []
        self._deleted_patches: List[SemanticPatch] = []
        self._budget_expansions = 0   # v0.6.3: count of auto-expansions

        # token counters
        self._conversation_tokens = 0
        self._patch_tokens        = 0
        self._context_tokens      = 0

        # llm telemetry
        self._llm_calls   = 0
        self._llm_errors  = 0

    # ── core methods ──────────────────────────────────────────────


    def _calculate_auto_budget(self):
        """v0.6.2: Calculate optimal budget from ctx_window and critical count."""
        from .engine import DSPMEngine
        n_crit = sum(1 for p in self._memory
                     if p.patch_type in {"constraint", "decision"})
        upper = self._ctx_window - self._response_reserve - 500
        floor = DSPMEngine.min_budget_for_crr(max(n_crit, 1))
        # Target: 5% of available context, but at least the floor
        target = max(floor, min(int(upper * 0.05), 500))
        return target

    def required_budget(self) -> int:
        """v0.6.3: Minimum token budget at which CRR=100% is achievable
        for the criticals currently in memory. Call this BEFORE choosing
        a fixed budget in batch pipelines:
            mem.required_budget()  ->  e.g. 281
        """
        n_crit = sum(1 for p in self._memory if p.patch_type in CRITICAL_TYPES)
        return DSPMEngine.min_budget_for_crr(max(n_crit, 1))

    def add_turn(self, role: str, text: str) -> List[SemanticPatch]:
        """
        Add one conversation turn and extract patches from it.
        Returns the list of new patches extracted this turn.
        """
        if self._llm_client is None:
            raise RuntimeError(
                "DSPMMemory needs an llm_client to extract patches. "
                "Pass llm_client=OpenAI(...) when creating DSPMMemory."
            )

        self._conversation_tokens += count_tokens(text)

        # Build a thin LLM client shim that uses self._llm_client
        # but exposes the .chat() interface extractor expects
        shim = _LLMClientShim(self._llm_client, self._model)

        calls_before = shim.n_calls
        new_patches  = extract_patches(
            turn_text      = text,
            turn_index     = self._turn_index,
            llm_client     = shim,
            recent_context = self._build_recent_context(),
            dialogue_name  = "dspm_memory",
            max_tokens     = self._max_extraction_tokens,
        )
        self._llm_calls  += shim.n_calls - calls_before
        self._llm_errors += shim.n_errors

        merge_into_memory(self._memory, new_patches)
        self._patch_tokens = sum(p.token_cost for p in self._memory)
        self._turn_index  += 1

        return new_patches

    def get_context(self, query: str = "") -> str:
        """
        Returns the compressed context string under the token budget.
        Call this when you need to inject memory into an LLM prompt.

        v0.6.3: with on_budget_too_small="expand", a BudgetTooSmallError is
        handled gracefully — the budget is auto-expanded above the CRR floor
        (with a logged warning) and compression is retried, instead of
        raising and breaking batch pipelines.
        """
        self._last_query    = query
        # v0.6.2: recalculate budget if auto mode
        if self._auto_budget:
            self.budget = self._calculate_auto_budget()
        self._engine.budget = self.budget

        q = query or "summarise"
        for attempt in (1, 2, 3):
            try:
                selected, _ = self._engine.compress(self._memory, q, self._turn_index - 1)
                break
            except BudgetTooSmallError:
                if self._on_budget_too_small != "expand" or attempt == 3:
                    raise
                n_crit = sum(1 for p in self._memory if p.patch_type in CRITICAL_TYPES)
                floor  = DSPMEngine.min_budget_for_crr(max(n_crit, 1))
                # 1st retry: 20% above floor; later retries: 2x floor (the
                # floor estimate can underestimate payloads needing >1 token)
                factor = 1.2 if attempt == 1 else 2.0
                new_budget = max(self.budget + 1, int(math.ceil(floor * factor)))
                logger.warning(
                    "DSPM budget %d is below the CRR floor (%d tokens for %d criticals) "
                    "— auto-expanded to %d (on_budget_too_small='expand')",
                    self.budget, floor, n_crit, new_budget,
                )
                self.budget = new_budget
                self._engine.budget = new_budget
                self._budget_expansions += 1

        self._last_selected  = selected
        self._context_tokens = sum(p.token_cost for p in selected)
        return self._engine.build_context(selected)

    def set_budget(self, budget: int) -> None:
        """Update the token budget at any time."""
        self.budget          = budget
        self._engine.budget  = budget

    def reset(self) -> None:
        """Clear all memory and counters."""
        self._memory          = []
        self._turn_index      = 0
        self._last_selected   = []
        self._last_query      = ""
        self._conversation_tokens = 0
        self._patch_tokens        = 0
        self._context_tokens      = 0
        self._llm_calls           = 0
        self._llm_errors          = 0
        self._budget_expansions   = 0
        self._engine.reset_ema()

    # ── persistence ───────────────────────────────────────────────

    def save(self, path: str) -> None:
        """Save memory to a JSON file.

        v0.6.3: also persists engine EMA state so that save -> load ->
        get_context() produces IDENTICAL compression behaviour (clean
        resume of a compressed dialogue).
        """
        data = {
            "version"    : "0.6.3",
            "budget"     : self.budget,
            "turn_index" : self._turn_index,
            "ema_query"  : dict(self._engine.ema_query),
            "patches"    : [_patch_to_dict(p) for p in self._memory],
        }
        # atomic write — write to .tmp then rename
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        import os
        os.replace(tmp, path)

    def load(self, path: str, strict: bool = False, mode: str = "merge") -> None:
        """
        Load memory from a JSON file saved with save().

        mode="merge"  (default, v0.6.2 behaviour):
            merges loaded patches into existing memory (dedup by fingerprint).
        mode="replace" (v0.6.3):
            clears existing memory first — clean resume of a compressed
            dialogue from saved state, exactly what you want when loading
            a compressed history to continue a conversation.

        strict=True raises on corrupt files instead of skipping.
        """
        if mode not in ("merge", "replace"):
            raise ValueError(f"load mode must be 'merge' or 'replace', got {mode!r}")
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (json.JSONDecodeError, OSError) as e:
            if strict:
                raise CorruptNotebookError(f"Failed to load {path}: {e}") from e
            return

        patches = []
        for d in data.get("patches", []):
            try:
                patches.append(_dict_to_patch(d))
            except Exception:
                if strict:
                    raise
                continue

        if mode == "replace":
            self._memory = []

        merge_into_memory(self._memory, patches)
        self._patch_tokens = sum(p.token_cost for p in self._memory)
        if data.get("turn_index", 0) > self._turn_index:
            self._turn_index = data["turn_index"]
        # v0.6.3: restore EMA state for identical resumed behaviour
        ema = data.get("ema_query")
        if isinstance(ema, dict):
            for k, v in ema.items():
                if k in self._engine.ema_query:
                    try:
                        self._engine.ema_query[k] = float(v)
                    except (TypeError, ValueError):
                        continue

    # ── properties ────────────────────────────────────────────────

    @property
    def stats(self) -> dict:
        """
        Returns a dict of key metrics.
        Use trr_by_conversation for real-world compression savings.
        """
        critical_total    = sum(1 for p in self._memory
                                if p.patch_type in {"constraint", "decision"})
        critical_selected = sum(1 for p in self._last_selected
                                if p.patch_type in {"constraint", "decision"})
        critical_deleted = sum(1 for p in getattr(self, '_deleted_patches', [])
                               if p.patch_type in {"constraint", "decision"})

        crr = 100.0
        if self._last_selected:
            denom = critical_total + critical_deleted
            crr = (critical_selected / denom * 100
                   if denom > 0 else 0.0)

        trr_by_conversation = 0.0
        if self._conversation_tokens > 0:
            trr_by_conversation = round(
                (1 - self._context_tokens / self._conversation_tokens) * 100, 1
            )

        return {
            "turns"                : self._turn_index,
            "total_patches"        : len(self._memory),
            "critical_total"       : critical_total,
            "critical_selected"    : critical_selected,
            "critical_deleted"     : critical_deleted,
            "crr"                  : round(crr, 1),
            "trr_by_conversation"  : trr_by_conversation,
            "budget"               : self.budget,
            "conversation_tokens"  : self._conversation_tokens,
            "patch_tokens"         : self._patch_tokens,
            "context_tokens"       : self._context_tokens,
            "context_built"        : len(self._last_selected) > 0,
            "llm_calls"            : self._llm_calls,
            "llm_errors"           : self._llm_errors,
            # v0.6.3 additions:
            "required_budget"      : self.required_budget(),
            "budget_expansions"    : self._budget_expansions,
            "dense_mode"           : getattr(self._engine, "_dense_mode", "off"),
        }

    @property
    def error_log(self) -> list:
        """Per-instance error log. Replaces the global ERROR_LOG."""
        return self._error_log

    @property
    def critical_patches(self) -> List[SemanticPatch]:
        """All critical patches currently in memory."""
        return [p for p in self._memory
                if p.patch_type in {"constraint", "decision"}]

    @property
    def all_patches(self) -> List[SemanticPatch]:
        """All patches currently in memory."""
        return list(self._memory)

    # ── v0.6.3: tag legend ────────────────────────────────────────

    def get_tag_legend(self) -> str:
        """Ready-to-paste legend explaining DSPM tags to a downstream LLM.
        Prepend this to your system prompt (or the compressed context) so
        the reader knows how to interpret [CON]/[DEC]/[SLOT]/... lines."""
        return TAG_LEGEND

    # ── internals ─────────────────────────────────────────────────

    def _build_recent_context(self) -> str:
        recent = self._memory[-8:]
        return "\n".join(p.to_prompt_str() for p in recent)


# ── helpers ───────────────────────────────────────────────────────

class CorruptNotebookError(Exception):
    pass


class _LLMClientShim:
    """
    Thin shim so DSPMMemory can use any OpenAI-compatible client
    (openai.OpenAI, groq.Groq, etc.) with the extract_patches interface.
    """
    def __init__(self, client, model: str):
        self._client  = client
        self._model   = model
        self.n_calls  = 0
        self.n_errors = 0

    def chat(self, **kwargs):
        """
        Thin wrapper — one call, no retry.
        - Auth errors (400/401/403/404) raise FatalBackendError immediately.
        - Other errors (429/5xx/timeout/network) re-raise for extract_patches to retry.
        - Empty content: double max_tokens once, retry once. If still empty, raise.
        """
        kwargs["model"] = self._model
        self.n_calls += 1

        try:
            resp = self._client.chat.completions.create(**kwargs)
        except Exception as e:
            self.n_errors += 1
            status = getattr(e, "status_code", None)
            if status in (400, 401, 403, 404):
                raise FatalBackendError(
                    f"HTTP {status}: {str(e)[:200]}"
                ) from e
            # Transient error — re-raise for extract_patches to handle
            raise

        content = (resp.choices[0].message.content or "").strip()
        if not content:
            # Empty response — try once with doubled max_tokens
            new_max = int(kwargs.get("max_tokens", 256)) * 2
            kwargs["max_tokens"] = new_max
            self.n_calls += 1
            try:
                resp = self._client.chat.completions.create(**kwargs)
            except Exception as e:
                self.n_errors += 1
                status = getattr(e, "status_code", None)
                if status in (400, 401, 403, 404):
                    raise FatalBackendError(
                        f"HTTP {status}: {str(e)[:200]}"
                    ) from e
                raise
            content = (resp.choices[0].message.content or "").strip()
            if not content:
                raise RuntimeError("LLM returned empty content after max_tokens retry")

        return resp

def _patch_to_dict(p: SemanticPatch) -> dict:
    return {
        "patch_id"    : p.patch_id,
        "turn_index"  : p.turn_index,
        "patch_type"  : p.patch_type,
        "payload"     : p.payload,
        "dependencies": p.dependencies,
        "utility"     : p.utility,
        "is_delta"    : p.is_delta,
        "delta_base"  : p.delta_base,
        "causal_depth": p.causal_depth,
    }


def _dict_to_patch(d: dict) -> SemanticPatch:
    return SemanticPatch(
        patch_id     = d["patch_id"],
        turn_index   = d["turn_index"],
        patch_type   = d["patch_type"],
        payload      = d["payload"],
        dependencies = d.get("dependencies", []),
        utility      = d.get("utility", 0.0),
        is_delta     = d.get("is_delta", False),
        delta_base   = d.get("delta_base", ""),
        causal_depth = d.get("causal_depth", 0),
    )