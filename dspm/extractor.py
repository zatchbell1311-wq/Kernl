"""Turning one conversation turn into :class:`SemanticPatch` objects with an LLM.

* The model sees the current turn, the previous turns (for references like
  "make it 30 instead") and a snapshot of *active memory with ids*, so it can
  say which earlier item a revision replaces (``supersedes``).
* Nothing is dropped silently: unknown types are mapped to ``entity``,
  over-long payloads are cut at a word boundary, malformed items are skipped,
  and every such event is written to ``error_log``.
* The parser accepts plain JSON, JSON in code fences, JSON after a
  ``<think>`` block, Python-style dicts, trailing commas, a bare array, a
  single object, and truncated output (complete items are salvaged; if the
  output was cut by ``max_tokens`` the call is retried with more room first).
* JSON mode (``response_format``) is used when the provider supports it and
  switched off automatically when it does not.
"""
from __future__ import annotations

import ast
import json
import logging
import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

from .client import ChatResult, ensure_chat_client
from .errors import (BackendError, ExtractionError, JSONGenerationError, RequestTooLargeError,
                     ResponseFormatUnsupported)
from .merge import merge_into_memory  # noqa: F401  (re-exported for dspm <= 0.6 imports)
from .patch import (DEFAULT_MAX_PAYLOAD_CHARS, SemanticPatch, normalize_key_part, normalize_polarity,
                    normalize_type, parse_slot, truncate_at_word)
from .textutil import content_terms, normalize_text
from .relevance import RelevanceScorer
from .tokens import count_tokens

logger = logging.getLogger(__name__)

DEFAULT_MAX_TOKENS = 1500
MAX_TOKENS_CAP = 8192
DEFAULT_PARSE_RETRIES = 2
DEFAULT_MEMORY_ITEMS = 40
MEMORY_SNAPSHOT_TOKENS = 1500
RECENT_TURN_CHARS = 600
DEFAULT_MAX_TURN_CHARS = 12000                  # about 3K tokens of turn text per extraction call
MIN_TURN_CHARS = 2000
MAX_LLM_CALLS_PER_TURN = 8
EXTRACTION_TEMPERATURE = 0.0
MAX_EXTRACTION_TOKENS = DEFAULT_MAX_TOKENS      # dspm <= 0.6 name

_TYPES_TEXT = """- "type": one of
    "constraint" - a rule, limit, requirement or prohibition that must keep holding, or a lasting condition
                   that rules depend on (e.g. "never log card numbers", "budget is at most $500",
                   "patient is allergic to penicillin", "surgery needs a cardiologist's note first").
                   NOT for plain facts, events, measurements or opinions.
    "decision"   - a choice that was made, or an action someone agreed or committed to
                   (e.g. "we will use PostgreSQL 16", "the nurse will call today").
                   NOT for things that merely happened.
    "slot"       - a current value: a preference, setting, quantity, measurement, date or time, payload written
                   as "domain.attribute = value" (e.g. "hotel.area = east", "patient.weight_on_monday = 83.4 kg")
    "entity"     - a person, system, organisation, place or product, or a fact or event about one
                   (e.g. "Julia is Edward's daughter", "Edward skipped his evening pills on Wednesday")
    "structure"  - how things relate: architecture, schema, ownership, ordered steps
    "code"       - a command, identifier, config value or short snippet that must be reproduced exactly
    "equation"   - a formula or calculation rule"""

_FIELDS_TEXT = """- "payload": ONE short, self-contained sentence that makes sense without the conversation. Keep every number
  with its unit, every date and time, every name and every negation ("not", "never", "no", "without").
  No filler: write "Edward weighed 85.1 kg this morning", not "Julia reports that Edward weighed ...".
- "entity": what the item is about, as a short noun phrase (e.g. "API rate limit", "hotel", "patient")
- "attribute": which property of the entity (e.g. "requests per minute", "area", "allergy")
- "value": the current value, with its unit (e.g. "100 requests/minute", "east", "penicillin")
- "polarity": "must", "must_not" or "cancel" (the item withdraws an earlier item without replacing it);
  leave it out when neutral
- "supersedes": ids of MEMORY items that this item replaces, corrects or cancels; leave it out if none
- "dependencies": ids of MEMORY items this item depends on; leave it out if none"""

SYSTEM_PROMPT = """You extract durable memory items from ONE conversation turn.
Reply with JSON only, in exactly this shape: {"items": [ ... ]}
Use {"items": []} when the turn contains nothing worth remembering.

Each item is an object with these fields:
""" + _TYPES_TEXT + "\n" + _FIELDS_TEXT + """
- "speaker": who said it (normally the speaker of the turn); leave it out when it is the speaker of the turn

Rules:
1. Extract EVERY distinct fact. One turn can produce many items; never merge separate rules into one item.
2. When the turn changes, corrects or withdraws something listed in MEMORY, put that item's id in
   "supersedes" and reuse its exact entity and attribute wording.
3. When an item is about the same thing as a MEMORY item, reuse that item's entity and attribute wording.
4. Only use ids that appear in MEMORY. Never invent facts. Skip greetings, thanks and filler.
5. Use RECENT TURNS only to understand references (e.g. "make it 30 instead", "yes, book that");
   extract only what the CURRENT TURN states or confirms."""

BATCH_SYSTEM_PROMPT = """You extract durable memory items from SEVERAL consecutive conversation turns.
Reply with JSON only, in exactly this shape: {"items": [ ... ]}
Use {"items": []} when the turns contain nothing worth remembering.

Each item is an object with these fields:
- "turn": the number of the NEW TURN that states or confirms the item (e.g. 12)
""" + _TYPES_TEXT + "\n" + _FIELDS_TEXT + """

Rules:
1. Extract EVERY distinct fact from the NEW TURNS. One turn can produce many items; never merge separate rules
   into one item.
2. When a new turn changes, corrects or withdraws something listed in MEMORY, put that item's id in
   "supersedes" and reuse its exact entity and attribute wording.
3. When a later new turn changes something an earlier new turn said, output BOTH items, each with its own
   "turn", with the same entity and attribute wording: the later one replaces the earlier one.
4. When an item is about the same thing as a MEMORY item, reuse that item's entity and attribute wording.
5. Only use ids that appear in MEMORY. Never invent facts. Skip greetings, thanks and filler.
6. Use EARLIER TURNS only to understand references (e.g. "make it 30 instead", "yes, book that");
   extract only what the NEW TURNS state or confirm."""

PROFILES = ("memory", "transcript")
# "transcript": compress a recorded dialogue for a reader who will be asked detailed questions about it
TRANSCRIPT_RULES = """

This is a recorded conversation that will be compressed for a reader who must later answer detailed questions
about it: who did or said what, why, when, how many, what exactly. So keep narrative detail as well: events,
symptoms and measurements, the reasons and explanations people gave, opinions about specific things, plans,
names, places, quantities and times. Use "entity" items for facts and events, one short sentence each; many
items per turn is normal. Skip only greetings, thanks and filler. When in doubt, keep the item."""


def system_prompt(profile: str = "memory", batch: bool = False) -> str:
    """The extraction instructions for ``profile`` ("memory": durable items of an assistant chat;
    "transcript": also the narrative details of a recorded dialogue)."""
    if profile not in PROFILES:
        raise ValueError(f"profile must be one of {PROFILES}, got {profile!r}")
    base = BATCH_SYSTEM_PROMPT if batch else SYSTEM_PROMPT
    return base + (TRANSCRIPT_RULES if profile == "transcript" else "")


JSON_REMINDER = ("\n\nIMPORTANT: your previous reply could not be parsed. Reply with ONLY one JSON object "
                 'of the form {"items": [...]} - no prose, no code fences, no comments.')


# =========================================================================== parsing
_LEADING_REASONING = re.compile(r"^\s*<(think|thinking|reasoning|reflection)>.*?</\1>\s*",
                                re.DOTALL | re.IGNORECASE)
_OPEN_REASONING = re.compile(r"^\s*<(think|thinking|reasoning|reflection)>", re.IGNORECASE)
_FENCE = re.compile(r"```[ \t]*(?:json5?|javascript|js|python)?[ \t]*\r?\n?(.*?)```",
                    re.DOTALL | re.IGNORECASE)
_TRAILING_COMMA = re.compile(r",(\s*[}\]])")
_ITEMS_KEY = re.compile(r"""["']?(?:items|patches|data|memory_items|results|facts)["']?\s*:\s*\[""",
                        re.IGNORECASE)
_LIST_KEYS = ("items", "patches", "data", "memory_items", "results", "facts", "memory", "output")
_ITEM_HINT_KEYS = ("type", "patch_type", "payload", "text", "content", "statement")


def _strip_leading_reasoning(text: str) -> str:
    previous = None
    while previous != text:
        previous = text
        text = _LEADING_REASONING.sub("", text, count=1)
    return text


def _match_close(text: str, start: int) -> Optional[int]:
    """Index of the bracket closing the one at ``start`` (string-aware), or None."""
    stack: List[str] = []
    quote: Optional[str] = None
    escaped = False
    pairs = {"{": "}", "[": "]"}
    for i in range(start, len(text)):
        ch = text[i]
        if quote:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == quote:
                quote = None
            continue
        if ch in "\"'":
            quote = ch
        elif ch in pairs:
            stack.append(pairs[ch])
        elif ch in "}]":
            if not stack or stack[-1] != ch:
                return None
            stack.pop()
            if not stack:
                return i
    return None


def _balanced_spans(text: str, limit: int = 20) -> List[str]:
    spans: List[str] = []
    i = 0
    while i < len(text) and len(spans) < limit:
        if text[i] in "{[":
            end = _match_close(text, i)
            if end is None:
                break                 # unbalanced from here on: truncated output, salvage later
            spans.append(text[i:end + 1])
            i = end + 1
            continue
        i += 1
    return spans


def _loads_lenient(text: str) -> Any:
    """json.loads, then common repairs, then Python-literal syntax.  Raises ValueError."""
    text = text.strip()
    if not text:
        raise ValueError("empty")
    try:
        return json.loads(text)
    except ValueError:
        pass
    repaired = _TRAILING_COMMA.sub(r"\1", text)
    repaired = (repaired.replace("“", '"').replace("”", '"')
                .replace("‘", "'").replace("’", "'"))
    if repaired != text:
        try:
            return json.loads(repaired)
        except ValueError:
            pass
    if len(repaired) <= 200_000 and repaired[:1] in "{[":
        try:
            py = re.sub(r"\btrue\b", "True", re.sub(r"\bfalse\b", "False",
                        re.sub(r"\bnull\b", "None", repaired)))
            return ast.literal_eval(py)
        except (ValueError, SyntaxError, MemoryError, RecursionError, TypeError):
            pass
    raise ValueError("not valid JSON")


def _items_from_parsed(obj: Any) -> Optional[List[Any]]:
    if isinstance(obj, list):
        # a list counts only if it is empty or holds objects ("[2]" in prose is not an item list)
        return obj if not obj or any(isinstance(x, dict) for x in obj) else None
    if isinstance(obj, dict):
        lowered = {str(k).lower(): v for k, v in obj.items()}
        for key in _LIST_KEYS:
            value = lowered.get(key)
            if isinstance(value, list):
                return value
            if isinstance(value, dict):          # {"items": {...one item...}}
                if any(k in {str(x).lower() for x in value} for k in _ITEM_HINT_KEYS):
                    return [value]
        if any(k in lowered for k in _ITEM_HINT_KEYS):
            return [obj]                          # a single bare item
        lists = [v for v in obj.values() if isinstance(v, list)]
        if len(lists) == 1 and all(isinstance(x, dict) for x in lists[0]):
            return lists[0]
        if not obj:
            return []
    return None


def _salvage(text: str) -> List[dict]:
    """Complete item objects from a truncated ``{"items": [ ... `` reply."""
    m = _ITEMS_KEY.search(text)
    if m:
        start = m.end()
    else:
        start = text.find("[") + 1
        if start <= 0:
            return []
    out: List[dict] = []
    i = start
    while i < len(text):
        ch = text[i]
        if ch == "{":
            end = _match_close(text, i)
            if end is None:
                break
            try:
                obj = _loads_lenient(text[i:end + 1])
            except ValueError:
                obj = None
            if isinstance(obj, dict):
                out.append(obj)
            i = end + 1
            continue
        if ch == "]":
            break
        i += 1
    return out


def parse_items(raw: Optional[str]) -> Tuple[List[Any], Dict[str, Any]]:
    """Parse an extraction reply into a list of raw item dicts.

    Returns ``(items, info)``; ``info["salvaged"]`` is True when items were
    recovered from incomplete output.  Raises ``ValueError`` when nothing usable
    is found.  Text inside JSON strings is never modified (a literal
    ``<reasoning>`` tag inside a payload survives).
    """
    if raw is None or not str(raw).strip():
        raise ValueError("empty reply")
    raw = str(raw)
    stripped = _strip_leading_reasoning(raw)
    candidates: List[str] = [raw.strip()]
    if stripped is not raw and stripped.strip() != raw.strip():
        candidates.append(stripped.strip())
    candidates.extend(block.strip() for block in _FENCE.findall(stripped))
    candidates.extend(_balanced_spans(stripped))
    seen = set()
    for cand in candidates:
        if not cand or cand in seen:
            continue
        seen.add(cand)
        try:
            obj = _loads_lenient(cand)
        except ValueError:
            continue
        items = _items_from_parsed(obj)
        if items is not None:
            return items, {"salvaged": False}
    if _OPEN_REASONING.match(stripped):
        raise ValueError("reply ended inside a reasoning block (no JSON)")
    salvaged = _salvage(stripped)
    if salvaged:
        return salvaged, {"salvaged": True}
    raise ValueError("no JSON items found in reply")


def _looks_truncated(raw: str) -> bool:
    text = _strip_leading_reasoning(raw or "").strip()
    if not text:
        return True
    if _OPEN_REASONING.match(text):
        return True
    start = min([i for i in (text.find("{"), text.find("[")) if i >= 0], default=-1)
    return start >= 0 and _match_close(text, start) is None


# ===================================================================== item -> patch
def _first(item: Dict[str, Any], *keys: str) -> Any:
    for k in keys:
        if k in item and item[k] not in (None, ""):
            return item[k]
    return None


def _text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    return " ".join(str(value).split())


def _id_list(value: Any) -> List[str]:
    if value is None or value == "":
        return []
    if isinstance(value, (list, tuple, set)):
        return [str(v).strip() for v in value if str(v).strip()]
    return [s.strip() for s in re.split(r"[,\s]+", str(value)) if s.strip()]


def _log(log: Optional[list], kind: str, turn_index: int, **info: Any) -> None:
    entry = {"type": kind, "turn_index": turn_index}
    entry.update(info)
    if log is not None:
        log.append(entry)
    logger.debug("dspm extract: %s", entry)


def items_to_patches(items: Sequence[Any], turn_index: int, role: str = "user", *,
                     known_ids: Iterable[str] = (), max_payload_chars: int = DEFAULT_MAX_PAYLOAD_CHARS,
                     error_log: Optional[list] = None, id_prefix: str = "p") -> List[SemanticPatch]:
    """Validate raw items and convert them into patches (ids ``p{turn}_{n}``)."""
    known = set(known_ids)
    patches: List[SemanticPatch] = []
    local_ids: Dict[str, str] = {}
    for n, item in enumerate(items):
        if not isinstance(item, dict):
            _log(error_log, "item_not_object", turn_index, position=n, item=_text(item)[:200])
            continue
        item = {str(k).strip().lower(): v for k, v in item.items()}
        raw_type = _first(item, "type", "patch_type", "kind", "category")
        ptype = normalize_type(raw_type)
        if ptype is None:
            _log(error_log, "unknown_type_mapped", turn_index, raw_type=_text(raw_type), mapped_to="entity")
            ptype = "entity"
        payload = _text(_first(item, "payload", "text", "content", "statement", "fact", "description"))
        entity = _text(_first(item, "entity", "subject", "topic"))
        attribute = _text(_first(item, "attribute", "property", "field", "aspect"))
        value = _text(_first(item, "value", "current_value"))
        if ptype == "slot" and entity and attribute and value and parse_slot(payload)[0] is None:
            dom = normalize_key_part(entity).replace(" ", "_")
            att = normalize_key_part(attribute).replace(" ", "_")
            if dom and att:
                payload = f"{dom}.{att} = {value}"
        if not payload and not (entity and attribute and value):
            _log(error_log, "empty_payload", turn_index, position=n, item=_text(item)[:200])
            continue
        if payload:
            payload, cut = truncate_at_word(payload, max_payload_chars)
            if cut:
                _log(error_log, "payload_truncated", turn_index, position=n, max_chars=max_payload_chars)
        polarity = normalize_polarity(_first(item, "polarity", "modality"))
        supersedes = _id_list(_first(item, "supersedes", "replaces", "overrides", "updates", "revises"))
        cancels = _id_list(_first(item, "cancels", "revokes", "withdraws"))
        deps = _id_list(_first(item, "dependencies", "depends_on", "deps"))
        speaker = _text(_first(item, "speaker", "said_by", "source")) or role
        pid = f"{id_prefix}{turn_index}_{len(patches)}"
        try:
            patch = SemanticPatch(pid, turn_index, ptype, payload, deps, entity=entity,
                                  attribute=attribute, value=value, polarity=polarity, speaker=speaker)
        except (ValueError, TypeError) as exc:
            _log(error_log, "invalid_item", turn_index, position=n, error=str(exc))
            continue
        if patch.polarity == "cancel":
            cancels, supersedes = cancels + supersedes, []
        elif cancels and not supersedes:
            patch.polarity = "cancel"
        patch.meta["refs_supersede"] = supersedes
        patch.meta["refs_cancel"] = cancels
        llm_id = _text(_first(item, "id", "patch_id"))
        if llm_id and llm_id not in known:
            local_ids[llm_id] = pid
        patches.append(patch)
    for p in patches:
        deps = [local_ids.get(d, d) for d in p.dependencies]
        p.dependencies = [d for d in dict.fromkeys(deps) if d != p.patch_id]
        for key in ("refs_supersede", "refs_cancel"):
            refs = [local_ids.get(r, r) for r in p.meta[key]]
            p.meta[key] = [r for r in dict.fromkeys(refs) if r != p.patch_id]
    return patches


# ==================================================================== prompt building
def select_memory_snapshot(memory: Sequence[SemanticPatch], turn_text: str, turn_index: int,
                           limit: int = DEFAULT_MEMORY_ITEMS,
                           token_cap: int = MEMORY_SNAPSHOT_TOKENS) -> List[SemanticPatch]:
    """Active items most likely to be referenced by this turn (relevance + recency)."""
    active = [p for p in memory if p.status == "active"]
    if not active or limit <= 0:
        return []
    if len(active) > limit or sum(count_tokens(p.to_prompt_str()) for p in active) > token_cap:
        rel = RelevanceScorer().scores(turn_text, [p.payload for p in active])
        def score(i: int) -> float:
            p = active[i]
            recency = 0.5 ** (max(turn_index - p.turn_index, 0) / 6.0)
            return 0.6 * rel[i] + 0.25 * recency + 0.15 * p.is_critical
        ranked = sorted(range(len(active)), key=score, reverse=True)
        chosen, used = [], 0
        for i in ranked:
            cost = count_tokens(active[i].to_prompt_str()) + 1
            if len(chosen) >= limit or (chosen and used + cost > token_cap):
                continue
            chosen.append(i)
            used += cost
        active = [active[i] for i in sorted(chosen)]
    return sorted(active, key=lambda p: (p.turn_index, p.patch_id))


def clip_turn(text: str, max_chars: int) -> Tuple[str, int]:
    """Shorten an over-long turn for the extraction prompt.  Returns ``(text, omitted_chars)``.

    Keeps the beginning (2/3) and the end (1/3), cut at whitespace, with a marker
    in between: instructions tend to come first and conclusions last.
    """
    text = str(text)
    if max_chars <= 0 or len(text) <= max_chars:
        return text, 0
    budget = max(200, max_chars - 60)
    head_n, tail_n = (budget * 2) // 3, budget // 3
    head, tail = text[:head_n], text[len(text) - tail_n:]
    sp = head.rfind(" ")
    if sp > head_n // 2:
        head = head[:sp]
    sp = tail.find(" ")
    if 0 <= sp < tail_n // 2:
        tail = tail[sp + 1:]
    omitted = len(text) - len(head) - len(tail)
    return f"{head.rstrip()}\n[... {omitted} characters omitted ...]\n{tail.lstrip()}", omitted


def _clip(text: str, limit: int) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: max(0, limit - 1)] + "…"


def build_user_message(turn_text: str, turn_index: int, role: str,
                       memory: Sequence[SemanticPatch] = (),
                       recent_turns: Sequence[Tuple[int, str, str]] = (),
                       recent_context: str = "", recent_chars: int = RECENT_TURN_CHARS) -> str:
    lines = ["MEMORY (active items: id | type | payload | entity; attribute):"]
    lines.extend(p.to_prompt_str() for p in memory)
    if not memory:
        lines.append("(empty)")
    lines.append("")
    if recent_turns or recent_context:
        lines.append("RECENT TURNS (context only - do not extract from these):")
        for idx, r, text in recent_turns:
            lines.append(f"[turn {idx}] {r}: {_clip(text, recent_chars)}")
        if recent_context:
            lines.append(_clip(recent_context, recent_chars * 3))
        lines.append("")
    lines.append(f"CURRENT TURN (turn {turn_index}, speaker: {role}):")
    lines.append(str(turn_text))
    return "\n".join(lines)


def build_batch_user_message(turns: Sequence[Tuple[int, str, str]],
                             memory: Sequence[SemanticPatch] = (),
                             recent_turns: Sequence[Tuple[int, str, str]] = (),
                             recent_context: str = "", recent_chars: int = RECENT_TURN_CHARS) -> str:
    """User message for :data:`BATCH_SYSTEM_PROMPT`: memory, earlier turns, then the new turns."""
    lines = ["MEMORY (active items: id | type | payload | entity; attribute):"]
    lines.extend(p.to_prompt_str() for p in memory)
    if not memory:
        lines.append("(empty)")
    lines.append("")
    if recent_turns or recent_context:
        lines.append("EARLIER TURNS (context only - do not extract from these):")
        for idx, r, text in recent_turns:
            lines.append(f"[turn {idx}] {r}: {_clip(text, recent_chars)}")
        if recent_context:
            lines.append(_clip(recent_context, recent_chars * 3))
        lines.append("")
    first, last = turns[0][0], turns[-1][0]
    lines.append(f"NEW TURNS (turns {first} to {last}; extract from these):")
    for idx, r, text in turns:
        lines.append(f"[turn {idx}] {r}: {text}")
    return "\n".join(lines)


# ======================================================================= extraction
@dataclass
class ExtractionResult:
    patches: List[SemanticPatch]
    raw: str = ""
    attempts: int = 0
    usage: Dict[str, int] = field(default_factory=dict)
    json_mode: bool = False
    salvaged: bool = False


class _Session:
    """State machine shared by the sync and async extraction loops."""

    def __init__(self, client: Any, turn_text: str, turn_index: int, role: str,
                 memory: Sequence[SemanticPatch], recent_turns: Sequence[Tuple[int, str, str]],
                 recent_context: str, max_tokens: int, parse_retries: int, json_mode: Union[str, bool],
                 max_payload_chars: int, memory_items: int, error_log: Optional[list],
                 max_turn_chars: int = DEFAULT_MAX_TURN_CHARS):
        if turn_text is None or not str(turn_text).strip():
            raise ValueError("turn_text is empty")
        self.client = client
        self.profile = "memory"
        self.full_text = str(turn_text)
        self.turn_index = int(turn_index)
        self.error_log = error_log
        self.max_turn_chars = int(max_turn_chars or 0)
        self._clip_turn()
        self.role = role or "user"
        self.memory_all = list(memory)
        self.recent_turns = list(recent_turns)
        self.recent_context = recent_context or ""
        self.max_tokens = max(256, int(max_tokens or DEFAULT_MAX_TOKENS))
        self.max_parse_failures = max(0, int(parse_retries)) + 1
        if json_mode == "auto":
            self.json_mode = getattr(client, "supports_json_mode", None) is not False
        else:
            self.json_mode = bool(json_mode) and getattr(client, "supports_json_mode", None) is not False
        self.max_payload_chars = max_payload_chars
        self.memory_items = memory_items
        self.recent_chars = RECENT_TURN_CHARS
        self.parse_failures = 0
        self.shrinks = 0
        self.calls = 0
        self.reminder = False
        self.last_raw = ""
        self.usage: Dict[str, int] = {}
        self.result: Optional[ExtractionResult] = None
        self._snapshot_for(memory_items)

    def _clip_turn(self) -> None:
        self.turn_text, omitted = clip_turn(self.full_text, self.max_turn_chars)
        if omitted:
            _log(self.error_log, "turn_truncated", self.turn_index, original_chars=len(self.full_text),
                 omitted_chars=omitted, max_chars=self.max_turn_chars)

    def _snapshot_for(self, limit: int) -> None:
        self.memory = select_memory_snapshot(self.memory_all, self.turn_text, self.turn_index, limit)
        self.known_ids = {p.patch_id for p in self.memory_all}

    def request(self) -> Dict[str, Any]:
        if self.calls >= MAX_LLM_CALLS_PER_TURN:
            self._fail(f"gave up after {self.calls} LLM calls")
        self.calls += 1
        system = system_prompt(self.profile, False) + (JSON_REMINDER if self.reminder else "")
        user = build_user_message(self.turn_text, self.turn_index, self.role, self.memory,
                                  self.recent_turns, self.recent_context, self.recent_chars)
        return {"messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "temperature": EXTRACTION_TEMPERATURE, "max_tokens": self.max_tokens,
                "json_mode": self.json_mode}

    def _fail(self, why: str) -> None:
        _log(self.error_log, "extraction_failed", self.turn_index, error=why, raw=self.last_raw[:500])
        raise ExtractionError(f"turn {self.turn_index}: {why}", turn_index=self.turn_index,
                              raw_output=self.last_raw)

    def _parse_failed(self, why: str, truncated: bool) -> None:
        self.parse_failures += 1
        _log(self.error_log, "parse_failed", self.turn_index, attempt=self.parse_failures,
             error=why, truncated=truncated, raw=self.last_raw[:300])
        if self.parse_failures >= self.max_parse_failures:
            self._fail(f"could not parse the model's reply after {self.parse_failures} attempt(s): {why}")
        if truncated and self.max_tokens < MAX_TOKENS_CAP:
            self.max_tokens = min(MAX_TOKENS_CAP, self.max_tokens * 2)
        else:
            self.reminder = True

    def _accept(self, items: List[Any], salvaged: bool) -> None:
        patches = items_to_patches(items, self.turn_index, self.role, known_ids=self.known_ids,
                                   max_payload_chars=self.max_payload_chars, error_log=self.error_log)
        if salvaged:
            _log(self.error_log, "truncated_output_salvaged", self.turn_index, items=len(patches))
        self.result = ExtractionResult(patches=patches, raw=self.last_raw, attempts=self.calls,
                                       usage=dict(self.usage), json_mode=self.json_mode,
                                       salvaged=salvaged)

    def on_result(self, res: ChatResult) -> bool:
        """Process a reply; True when extraction is finished."""
        for k, v in (res.usage or {}).items():
            self.usage[k] = self.usage.get(k, 0) + int(v or 0)
        self.last_raw = res.content or ""
        truncated = res.finish_reason == "length" or _looks_truncated(self.last_raw)
        try:
            items, info = parse_items(self.last_raw)
        except ValueError as exc:
            self._parse_failed(str(exc), truncated)
            return False
        if info["salvaged"] and truncated and self.max_tokens < MAX_TOKENS_CAP \
                and self.parse_failures + 1 < self.max_parse_failures:
            self.parse_failures += 1
            _log(self.error_log, "truncated_retry", self.turn_index, max_tokens=self.max_tokens)
            self.max_tokens = min(MAX_TOKENS_CAP, self.max_tokens * 2)
            return False
        self._accept(items, info["salvaged"])
        return True

    def on_error(self, exc: BackendError) -> bool:
        """Handle a backend error; True when extraction is finished.  Re-raises fatal errors."""
        if isinstance(exc, ResponseFormatUnsupported) and self.json_mode:
            self.json_mode = False
            try:
                self.client.supports_json_mode = False
            except AttributeError:
                pass
            _log(self.error_log, "json_mode_disabled", self.turn_index, reason=str(exc)[:200])
            return False
        if isinstance(exc, JSONGenerationError):
            self.last_raw = exc.failed_generation or ""
            try:
                items, info = parse_items(self.last_raw)
            except ValueError:
                items, info = None, {"salvaged": False}
            if items is not None:
                out_of_retries = (self.max_tokens >= MAX_TOKENS_CAP
                                  or self.parse_failures + 1 >= self.max_parse_failures)
                if not info["salvaged"] or out_of_retries:
                    self._accept(items, info["salvaged"])
                    return True
            self.json_mode = False          # let the model answer without the validator
            self._parse_failed("provider JSON validation failed",
                               truncated=items is not None or _looks_truncated(self.last_raw))
            return False
        if isinstance(exc, RequestTooLargeError) and self.shrinks < 2:
            self.shrinks += 1
            self.memory_items = max(5, self.memory_items // 3)
            self._snapshot_for(self.memory_items)
            self.recent_chars = max(150, self.recent_chars // 2)
            self.max_tokens = max(512, self.max_tokens // 2)
            if len(self.turn_text) > MIN_TURN_CHARS:
                limit = self.max_turn_chars if self.max_turn_chars > 0 else len(self.full_text)
                self.max_turn_chars = max(MIN_TURN_CHARS, min(limit, len(self.turn_text)) // 2)
                self._clip_turn()
            _log(self.error_log, "request_shrunk", self.turn_index, memory_items=self.memory_items,
                 max_tokens=self.max_tokens, max_turn_chars=self.max_turn_chars)
            return False
        _log(self.error_log, "backend_error", self.turn_index, error=type(exc).__name__,
             message=str(exc)[:300])
        raise exc


class _BatchSession(_Session):
    """Extraction of several consecutive turns in one call (items carry their ``turn``)."""

    def __init__(self, client: Any, turns: Sequence[Tuple[int, str, str]],
                 memory: Sequence[SemanticPatch], recent_turns: Sequence[Tuple[int, str, str]],
                 recent_context: str, max_tokens: int, parse_retries: int, json_mode: Union[str, bool],
                 max_payload_chars: int, memory_items: int, error_log: Optional[list],
                 max_turn_chars: int = DEFAULT_MAX_TURN_CHARS):
        turns = [(int(i), (r or "user"), str(t)) for i, r, t in turns if t is not None and str(t).strip()]
        if not turns:
            raise ValueError("no turn text to extract")
        self.batch = turns
        self.roles = {i: r for i, r, _ in turns}
        joined = "\n".join(t for _, _, t in turns)
        super().__init__(client, joined, turns[0][0], turns[0][1], memory, recent_turns, recent_context,
                         max_tokens, parse_retries, json_mode, max_payload_chars, memory_items, error_log,
                         max_turn_chars=0)
        self.max_turn_chars = int(max_turn_chars or 0)
        self._clip_batch()

    def _clip_batch(self) -> None:
        clipped = []
        for i, r, t in self.batch:
            text, omitted = clip_turn(t, self.max_turn_chars)
            if omitted:
                _log(self.error_log, "turn_truncated", i, original_chars=len(t), omitted_chars=omitted,
                     max_chars=self.max_turn_chars)
            clipped.append((i, r, text))
        self.batch_clipped = clipped

    def _clip_turn(self) -> None:          # the joined text is only used to pick the memory snapshot
        self.turn_text = self.full_text

    def request(self) -> Dict[str, Any]:
        if self.calls >= MAX_LLM_CALLS_PER_TURN:
            self._fail(f"gave up after {self.calls} LLM calls")
        self.calls += 1
        system = system_prompt(self.profile, True) + (JSON_REMINDER if self.reminder else "")
        user = build_batch_user_message(self.batch_clipped, self.memory, self.recent_turns,
                                        self.recent_context, self.recent_chars)
        return {"messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "temperature": EXTRACTION_TEMPERATURE, "max_tokens": self.max_tokens,
                "json_mode": self.json_mode}

    def on_error(self, exc: BackendError) -> bool:
        if isinstance(exc, RequestTooLargeError) and self.shrinks < 2:
            self.shrinks += 1
            self.memory_items = max(5, self.memory_items // 3)
            self._snapshot_for(self.memory_items)
            self.recent_chars = max(150, self.recent_chars // 2)
            self.max_tokens = max(512, self.max_tokens // 2)
            longest = max(len(t) for _, _, t in self.batch_clipped)
            self.max_turn_chars = max(MIN_TURN_CHARS // 2, longest // 2)
            self._clip_batch()
            _log(self.error_log, "request_shrunk", self.turn_index, memory_items=self.memory_items,
                 max_tokens=self.max_tokens, max_turn_chars=self.max_turn_chars)
            return False
        return super().on_error(exc)

    def _ground(self, item: Any) -> Optional[int]:
        """The latest new turn that states ``item``: its value and at least 3/4 of its content words.

        A model sometimes labels an item with a wrong turn, e.g. a number from the text ("447." in a
        numbered list).  Such an item goes to the turn that really says it, so two values of one thing
        keep their order instead of meeting in one turn as a conflict.  One with an earlier label that
        no new turn states (a restated old fact, which could bring back a replaced value) is skipped."""
        if not isinstance(item, dict):
            return None
        payload = _text(_first(item, "payload", "text", "content", "statement", "fact", "description"))
        value = _text(_first(item, "value", "current_value"))
        terms = set(content_terms(payload))
        if len(terms) < 2:
            return None
        need = set(content_terms(value)) if value else set()
        for idx, _, text in reversed(self.batch):
            have = set(content_terms(text))
            if need <= have and len(terms & have) >= 0.75 * len(terms):
                return idx
        return None

    def _accept(self, items: List[Any], salvaged: bool) -> None:
        first, last = self.batch[0][0], self.batch[-1][0]
        groups: Dict[int, List[Any]] = {}
        for n, item in enumerate(items):
            turn = None
            if isinstance(item, dict):
                raw = next((item[k] for k in item if str(k).strip().lower() in ("turn", "turn_index", "turn_number")),
                           None)
                try:
                    turn = int(str(raw).strip().lstrip("#").split()[-1]) if raw is not None else None
                except (TypeError, ValueError, IndexError):
                    turn = None
            if turn is not None and turn < first:
                found = self._ground(item)
                if found is None:
                    _log(self.error_log, "item_from_earlier_turn_skipped", turn, position=n)
                    continue
                _log(self.error_log, "item_turn_corrected", found, position=n, given=turn)
                turn = found
            if turn not in self.roles:
                found = self._ground(item)
                if found is None:
                    _log(self.error_log, "item_turn_missing", last, position=n, given=_text(turn))
                    turn = last
                else:
                    _log(self.error_log, "item_turn_corrected", found, position=n, given=_text(turn))
                    turn = found
            groups.setdefault(turn, []).append(item)
        patches: List[SemanticPatch] = []
        for turn in sorted(groups):
            role = self.roles[turn]
            for p in items_to_patches(groups[turn], turn, role, known_ids=self.known_ids,
                                      max_payload_chars=self.max_payload_chars, error_log=self.error_log):
                p.speaker = normalize_text(role)
                patches.append(p)
        if salvaged:
            _log(self.error_log, "truncated_output_salvaged", first, items=len(patches))
        self.result = ExtractionResult(patches=patches, raw=self.last_raw, attempts=self.calls,
                                       usage=dict(self.usage), json_mode=self.json_mode,
                                       salvaged=salvaged)


def batch_max_tokens(n_turns: int, base: int = DEFAULT_MAX_TOKENS) -> int:
    """Output room for a batch of ``n_turns`` turns."""
    return max(int(base), min(MAX_TOKENS_CAP, 1000 + 500 * max(1, int(n_turns))))


def _batch_session(llm_client: Any, turns: Any, *, memory: Any, recent_turns: Any, recent_context: str,
                   model: Optional[str], max_tokens: Optional[int], parse_retries: int,
                   json_mode: Union[str, bool], max_payload_chars: int, memory_items: int,
                   error_log: Optional[list], max_turn_chars: int, profile: str = "memory") -> _BatchSession:
    client = ensure_chat_client(llm_client, model)
    system_prompt(profile)                                    # validates the profile
    turns = _normalize_recent(turns)
    if max_tokens is None:
        max_tokens = batch_max_tokens(len(turns))
    s = _BatchSession(client, turns, list(memory or ()), _normalize_recent(recent_turns), recent_context,
                      max_tokens, parse_retries, json_mode, max_payload_chars, memory_items, error_log,
                      max_turn_chars)
    s.profile = profile
    return s


def extract_turns(turns: Sequence[Any], llm_client: Any, *, memory: Optional[Sequence[SemanticPatch]] = None,
                  recent_turns: Any = None, recent_context: str = "", model: Optional[str] = None,
                  max_tokens: Optional[int] = None, parse_retries: int = DEFAULT_PARSE_RETRIES,
                  json_mode: Union[str, bool] = "auto", max_payload_chars: int = DEFAULT_MAX_PAYLOAD_CHARS,
                  memory_items: int = DEFAULT_MEMORY_ITEMS, error_log: Optional[list] = None,
                  max_turn_chars: int = DEFAULT_MAX_TURN_CHARS, profile: str = "memory") -> ExtractionResult:
    """Extract patches from several consecutive turns in ONE call (synchronous).

    ``turns`` are ``(turn_index, role, text)`` triples.  Every patch gets the turn index and speaker
    of the turn the model says it came from.  Same errors as :func:`extract_turn`."""
    s = _batch_session(llm_client, turns, memory=memory, recent_turns=recent_turns,
                       recent_context=recent_context, model=model, max_tokens=max_tokens,
                       parse_retries=parse_retries, json_mode=json_mode, max_payload_chars=max_payload_chars,
                       memory_items=memory_items, error_log=error_log, max_turn_chars=max_turn_chars,
                       profile=profile)
    while True:
        req = s.request()
        try:
            res = s.client.complete(req["messages"], temperature=req["temperature"],
                                    max_tokens=req["max_tokens"], json_mode=req["json_mode"])
        except BackendError as exc:
            if s.on_error(exc):
                break
            continue
        if s.on_result(res):
            break
    assert s.result is not None
    return s.result


async def aextract_turns(turns: Sequence[Any], llm_client: Any, *,
                         memory: Optional[Sequence[SemanticPatch]] = None, recent_turns: Any = None,
                         recent_context: str = "", model: Optional[str] = None,
                         max_tokens: Optional[int] = None, parse_retries: int = DEFAULT_PARSE_RETRIES,
                         json_mode: Union[str, bool] = "auto",
                         max_payload_chars: int = DEFAULT_MAX_PAYLOAD_CHARS,
                         memory_items: int = DEFAULT_MEMORY_ITEMS, error_log: Optional[list] = None,
                         max_turn_chars: int = DEFAULT_MAX_TURN_CHARS,
                         profile: str = "memory") -> ExtractionResult:
    """Async version of :func:`extract_turns`."""
    s = _batch_session(llm_client, turns, memory=memory, recent_turns=recent_turns,
                       recent_context=recent_context, model=model, max_tokens=max_tokens,
                       parse_retries=parse_retries, json_mode=json_mode, max_payload_chars=max_payload_chars,
                       memory_items=memory_items, error_log=error_log, max_turn_chars=max_turn_chars,
                       profile=profile)
    while True:
        req = s.request()
        try:
            res = await s.client.acomplete(req["messages"], temperature=req["temperature"],
                                           max_tokens=req["max_tokens"], json_mode=req["json_mode"])
        except BackendError as exc:
            if s.on_error(exc):
                break
            continue
        if s.on_result(res):
            break
    assert s.result is not None
    return s.result


def _normalize_recent(recent_turns: Any) -> List[Tuple[int, str, str]]:
    out: List[Tuple[int, str, str]] = []
    for i, t in enumerate(recent_turns or ()):
        if isinstance(t, dict):
            out.append((int(t.get("turn_index", i)), str(t.get("role", "user")),
                        str(t.get("text", t.get("content", "")))))
        elif isinstance(t, (list, tuple)) and len(t) == 3:
            out.append((int(t[0]), str(t[1]), str(t[2])))
        elif isinstance(t, (list, tuple)) and len(t) == 2:
            out.append((i, str(t[0]), str(t[1])))
    return out


def _session(llm_client: Any, turn_text: str, turn_index: int, *, role: str, memory: Any,
             recent_turns: Any, recent_context: str, model: Optional[str], max_tokens: int,
             parse_retries: int, json_mode: Union[str, bool], max_payload_chars: int,
             memory_items: int, error_log: Optional[list],
             max_turn_chars: int = DEFAULT_MAX_TURN_CHARS, profile: str = "memory") -> _Session:
    client = ensure_chat_client(llm_client, model)
    system_prompt(profile)                                    # validates the profile
    s = _Session(client, turn_text, turn_index, role, list(memory or ()),
                 _normalize_recent(recent_turns), recent_context, max_tokens, parse_retries,
                 json_mode, max_payload_chars, memory_items, error_log, max_turn_chars)
    s.profile = profile
    return s


def extract_turn(turn_text: str, turn_index: int, llm_client: Any, *, role: str = "user",
                 memory: Optional[Sequence[SemanticPatch]] = None,
                 recent_turns: Any = None, recent_context: str = "", model: Optional[str] = None,
                 max_tokens: int = DEFAULT_MAX_TOKENS, parse_retries: int = DEFAULT_PARSE_RETRIES,
                 json_mode: Union[str, bool] = "auto",
                 max_payload_chars: int = DEFAULT_MAX_PAYLOAD_CHARS,
                 memory_items: int = DEFAULT_MEMORY_ITEMS,
                 error_log: Optional[list] = None,
                 max_turn_chars: int = DEFAULT_MAX_TURN_CHARS, profile: str = "memory") -> ExtractionResult:
    """Extract patches from one turn (synchronous).  Raises :class:`ExtractionError`
    when the reply cannot be parsed after retries, or a :class:`BackendError`
    subclass when the provider call itself fails."""
    s = _session(llm_client, turn_text, turn_index, role=role, memory=memory, recent_turns=recent_turns,
                 recent_context=recent_context, model=model, max_tokens=max_tokens,
                 parse_retries=parse_retries, json_mode=json_mode, max_payload_chars=max_payload_chars,
                 memory_items=memory_items, error_log=error_log, max_turn_chars=max_turn_chars,
                 profile=profile)
    while True:
        req = s.request()
        try:
            res = s.client.complete(req["messages"], temperature=req["temperature"],
                                    max_tokens=req["max_tokens"], json_mode=req["json_mode"])
        except BackendError as exc:
            if s.on_error(exc):
                break
            continue
        if s.on_result(res):
            break
    assert s.result is not None
    return s.result


async def aextract_turn(turn_text: str, turn_index: int, llm_client: Any, *, role: str = "user",
                        memory: Optional[Sequence[SemanticPatch]] = None,
                        recent_turns: Any = None, recent_context: str = "", model: Optional[str] = None,
                        max_tokens: int = DEFAULT_MAX_TOKENS, parse_retries: int = DEFAULT_PARSE_RETRIES,
                        json_mode: Union[str, bool] = "auto",
                        max_payload_chars: int = DEFAULT_MAX_PAYLOAD_CHARS,
                        memory_items: int = DEFAULT_MEMORY_ITEMS,
                        error_log: Optional[list] = None,
                        max_turn_chars: int = DEFAULT_MAX_TURN_CHARS,
                        profile: str = "memory") -> ExtractionResult:
    """Async version of :func:`extract_turn` (native ``await`` for async clients)."""
    s = _session(llm_client, turn_text, turn_index, role=role, memory=memory, recent_turns=recent_turns,
                 recent_context=recent_context, model=model, max_tokens=max_tokens,
                 parse_retries=parse_retries, json_mode=json_mode, max_payload_chars=max_payload_chars,
                 memory_items=memory_items, error_log=error_log, max_turn_chars=max_turn_chars,
                 profile=profile)
    while True:
        req = s.request()
        try:
            res = await s.client.acomplete(req["messages"], temperature=req["temperature"],
                                           max_tokens=req["max_tokens"], json_mode=req["json_mode"])
        except BackendError as exc:
            if s.on_error(exc):
                break
            continue
        if s.on_result(res):
            break
    assert s.result is not None
    return s.result


def extract_patches(turn_text: str, turn_index: int, llm_client: Any, recent_context: str = "",
                    dialogue_name: str = "unknown", max_tokens: int = DEFAULT_MAX_TOKENS,
                    error_log: Optional[list] = None, *, role: str = "user",
                    memory: Optional[Sequence[SemanticPatch]] = None, recent_turns: Any = None,
                    model: Optional[str] = None, json_mode: Union[str, bool] = "auto",
                    parse_retries: int = DEFAULT_PARSE_RETRIES,
                    max_payload_chars: int = DEFAULT_MAX_PAYLOAD_CHARS,
                    memory_items: int = DEFAULT_MEMORY_ITEMS,
                    max_turn_chars: int = DEFAULT_MAX_TURN_CHARS) -> List[SemanticPatch]:
    """dspm <= 0.6 signature.  Pass ``memory=`` (the current memory list) so the
    model can link revisions to existing items; ``dialogue_name`` is ignored."""
    return extract_turn(turn_text, turn_index, llm_client, role=role, memory=memory,
                        recent_turns=recent_turns, recent_context=recent_context, model=model,
                        max_tokens=max_tokens, parse_retries=parse_retries, json_mode=json_mode,
                        max_payload_chars=max_payload_chars, memory_items=memory_items,
                        error_log=error_log, max_turn_chars=max_turn_chars).patches


async def aextract_patches(turn_text: str, turn_index: int, llm_client: Any, recent_context: str = "",
                           dialogue_name: str = "unknown", max_tokens: int = DEFAULT_MAX_TOKENS,
                           error_log: Optional[list] = None, **kwargs: Any) -> List[SemanticPatch]:
    """Async version of :func:`extract_patches`."""
    res = await aextract_turn(turn_text, turn_index, llm_client, recent_context=recent_context,
                              max_tokens=max_tokens, error_log=error_log, **kwargs)
    return res.patches
