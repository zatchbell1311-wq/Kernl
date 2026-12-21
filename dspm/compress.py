"""Compress a whole dialogue in one pass, and the optional prose rewrite of a memory.

:func:`compress_transcript` turns a ``Name: text`` dialogue into at most ``budget`` tokens:
batched extraction (a few LLM calls for the whole dialogue), then the grouped memory rendered
without a query.  A dialogue that already fits is returned unchanged.

:func:`consolidate` (opt-in, one to three more LLM calls) rewrites the memory as dense prose of at
most ``budget`` tokens.  Models ignore word limits when there is more to say than fits, so the
size is steered through the *input*: it hands the model the best-ranked part of the memory that
should come out near the budget (prose is about 60% of the structured size), measures the result,
and repeats with more or less input until the prose fits and fills most of the budget.  Then it
checks the prose: every number and name of each constraint and decision must appear in it, and
items that lost one are appended as they are.  If nothing fits, or the call fails, the structured
memory (within the budget) is returned instead.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional

from .engine import DSPMEngine
from .errors import BackendError
from .memory import DEFAULT_BATCH_CHARS, DEFAULT_BATCH_TURNS, DSPMMemory
from .patch import SemanticPatch

logger = logging.getLogger(__name__)

PROSE_SYSTEM_PROMPT = """You rewrite structured conversation memory as compact notes in plain prose.
Rules:
- Keep every fact. Copy every number with its unit, every date, time, name and negation exactly.
- Merge the facts about the same person or thing into one short paragraph; no headings, no filler,
  no commentary, nothing that is not in the memory.
- Keep who said, reported or decided something when the memory says it ("(Agent)", "(Caregiver)").
- "(was X)" marks a replaced value: give only the current value, or write "changed from X".
- Use at most {words} words."""

WORDS_PER_TOKEN = 0.75            # English prose: about 0.75 words per cl100k token
PROSE_RATIO = 0.62                # first guess: prose tokens per structured token (0.60 measured on DialogKit)
PROSE_FILL = 0.96                 # aim a little under the budget
PROSE_MIN_FILL = 0.88             # a result below this share of the budget is retried with more input
PROSE_PASSES = 3                  # at most this many rewrite calls
_NUM_RE = re.compile(r"\d+(?:[.,:/]\d+)*")
_NAME_RE = re.compile(r"\b[A-Z][a-zA-ZÀ-ž'’-]{2,}\b")
_POSSESSIVE_RE = re.compile(r"['’]s?$")
_COMMON = frozenset("""The This That These Those There Then When Where What Which While Who Whose Why How
After Before During Never Always Every Each Some Any All None Not And But Also Only Must Should Would Could
Will Can May Might Yes Please Today Tomorrow Yesterday Monday Tuesday Wednesday Thursday Friday Saturday
Sunday January February March April June July August September October November December""".split())


@dataclass
class ConsolidateResult:
    """Outcome of :func:`consolidate`."""

    text: str
    tokens: int
    style: str                          # "prose" | "memory" (structured; the prose was not used)
    appended: List[str] = field(default_factory=list)   # items added back after the prose lost them
    reason: str = ""                    # why the structured memory was used
    usage: Dict[str, int] = field(default_factory=dict)


def anchors(p: SemanticPatch) -> List[str]:
    """Numbers and names in an item that a faithful rewrite must keep ("Harrison's" keeps "Harrison":
    a rewrite may well say "Mr. Harrison" or "his")."""
    found = list(dict.fromkeys(_NUM_RE.findall(p.payload)))
    names = (_POSSESSIVE_RE.sub("", w) for w in _NAME_RE.findall(p.payload))
    found += [w for w in dict.fromkeys(names) if len(w) > 2 and w not in _COMMON]
    return found


def _grouped_engine(memory: DSPMMemory, budget: int) -> DSPMEngine:
    eng = memory._engine
    return DSPMEngine(budget, token_counter=eng._count, lineage=eng.lineage, layout="grouped",
                      assistant_rank=eng.assistant_rank, coverage=True, dedupe=True,
                      on_budget_too_small="prioritize")


def _full_engine(memory: DSPMMemory) -> DSPMEngine:
    return _grouped_engine(memory, 10 ** 9)


def consolidate(memory: DSPMMemory, budget: int, llm_client: Any = None, *, max_tokens: Optional[int] = None,
                extra: Optional[Dict[str, Any]] = None, max_passes: int = PROSE_PASSES) -> ConsolidateResult:
    """Rewrite ``memory`` as prose of at most ``budget`` tokens, checked against its constraints and
    decisions (see the module docstring).  ``llm_client`` defaults to the memory's own client;
    ``extra`` is passed to the client's ``complete`` (e.g. ``{"reasoning_effort": "low"}``);
    ``max_passes`` caps the rewrite calls (default 3)."""
    budget = int(budget)
    if budget < 1:
        raise ValueError("budget must be a positive integer")
    count = memory._engine._count
    patches = memory.patches()
    full = _full_engine(memory).select(patches, "").text
    full_tokens = count(full)
    if full_tokens <= budget:
        return ConsolidateResult(full, full_tokens, "memory", reason="the whole memory fits")

    def structured(reason: str) -> ConsolidateResult:
        old = memory.budget
        memory.set_budget(budget)
        try:
            text = memory.select("").text
        finally:
            memory.set_budget(old)
        return ConsolidateResult(text, count(text), "memory", reason=reason)

    client = llm_client if llm_client is not None else memory._get_client()
    if not callable(getattr(client, "complete", None)):
        from .client import ensure_chat_client
        client = ensure_chat_client(client)
    want = max(10, int(budget * PROSE_FILL))
    words = max(20, int(want * WORDS_PER_TOKEN))
    system = PROSE_SYSTEM_PROMPT.format(words=words)
    usage: Dict[str, int] = {}

    def ask(source: str) -> str:
        res = client.complete([{"role": "system", "content": system},
                               {"role": "user", "content": "MEMORY:\n" + source}],
                              temperature=0.0, max_tokens=max_tokens or max(2048, budget * 3), **(extra or {}))
        for k, v in (res.usage or {}).items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                usage[k] = usage.get(k, 0) + int(v)
        return (res.content or "").strip()

    take = min(full_tokens, max(1, int(want / PROSE_RATIO)))   # structured tokens handed to the model
    best = ""                                                  # the longest rewrite that fits
    last_len = 0
    try:
        for _ in range(max(1, int(max_passes))):
            source = full if take >= full_tokens else _grouped_engine(memory, take).select(patches, "").text
            prose = ask(source)
            if not prose:
                break
            n = count(prose)
            last_len = n
            if n <= budget and n > count(best or ""):
                best = prose
            if (n <= budget and (n >= budget * PROSE_MIN_FILL or take >= full_tokens)) or n == 0:
                break
            ratio = n / max(1, count(source))                  # what this model really did with the input
            nxt = min(full_tokens, max(1, int(want / max(ratio, 0.05))))
            if nxt == take or (n > budget and nxt >= take) or (n <= budget and nxt <= take):
                break                                          # no progress possible
            take = nxt
    except BackendError as exc:
        logger.warning("dspm: prose rewrite failed (%s); using the structured memory", exc)
        return structured(f"rewrite failed: {exc}")
    if not best:
        out = structured("empty rewrite" if not last_len else "rewrite too long")
        out.usage = usage
        return out
    prose = best

    lost = []
    low = prose.lower()
    for p in patches:
        if p.status != "active" or not memory._engine.is_guaranteed(p):
            continue
        if any(a.lower() not in low for a in anchors(p)):
            lost.append(p)
    appended: List[str] = []
    text = prose
    for p in lost:
        line = p.member_text()
        if p.entity and not line.lower().startswith(p.entity.lower()):
            line = f"{p.entity}: {line}"
        candidate = text + ("\nAlso: " if not appended else "; ") + line
        if count(candidate) > budget:
            break
        text = candidate
        appended.append(line)
    if count(text) > budget or len(appended) < len(lost):
        out = structured("rewrite lost items that do not fit back")
        out.usage = usage
        return out
    return ConsolidateResult(text, count(text), "prose", appended=appended, usage=usage)


def compress_transcript(text: str, budget: int, llm_client: Any = None, *, model: Optional[str] = None,
                        speakers: Optional[Iterable[str]] = None, roles: Optional[Dict[str, str]] = None,
                        layout: str = "grouped", style: str = "memory", legend: bool = False,
                        profile: str = "transcript",
                        batch_turns: int = DEFAULT_BATCH_TURNS, batch_chars: int = DEFAULT_BATCH_CHARS,
                        memory: Optional[DSPMMemory] = None, **memory_kwargs: Any) -> str:
    """Compress a ``Name: text`` dialogue into at most ``budget`` tokens.

    ``style="memory"`` (default) returns the DSPM memory (``layout`` grouped or lines);
    ``style="prose"`` adds the checked prose rewrite of :func:`consolidate` (one more call).
    ``profile="transcript"`` (default) keeps narrative details; ``"memory"`` keeps durable items only.
    ``legend=True`` puts the memory legend in front (it is not counted against ``budget``).
    A dialogue that already fits is returned unchanged, with no LLM call.
    """
    if style not in ("memory", "prose"):
        raise ValueError("style must be 'memory' or 'prose'")
    budget = int(budget)
    if memory is None:
        memory_kwargs.setdefault("on_budget_too_small", "prioritize")
        memory = DSPMMemory(budget=budget, llm_client=llm_client, model=model, layout=layout, profile=profile,
                            **memory_kwargs)
    if memory._engine.count_tokens(text.strip()) <= budget:
        return text.strip()
    memory.add_transcript(text, speakers=speakers, roles=roles, batch_turns=batch_turns, batch_chars=batch_chars)
    if style == "prose":
        out = consolidate(memory, budget).text
    else:
        memory.set_budget(budget)
        out = memory.select("").text
    if legend and style == "memory" and out:
        return memory.get_tag_legend() + "\n\n" + out
    return out
