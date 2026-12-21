"""SemanticPatch: one typed, self-contained unit of conversation memory."""
from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .textutil import (has_negation, normalize_text, subject_tokens, units_preserved)
from .tokens import count_tokens

PATCH_TYPES = ("constraint", "decision", "slot", "entity", "structure", "code", "equation")
CRITICAL_TYPES = frozenset({"constraint", "decision"})
TYPE_TAGS = {"constraint": "CON", "decision": "DEC", "slot": "SLOT", "entity": "ENT",
             "structure": "STR", "code": "CODE", "equation": "EQ"}
POLARITIES = ("neutral", "must", "must_not", "cancel")
STATUSES = ("active", "superseded", "cancelled")
DEFAULT_MAX_PAYLOAD_CHARS = 2000

_TYPE_ALIASES = {
    "constraint": "constraint", "rule": "constraint", "requirement": "constraint",
    "limit": "constraint", "policy": "constraint", "threshold": "constraint",
    "restriction": "constraint", "fact": "constraint", "condition": "constraint",
    "con": "constraint", "hard constraint": "constraint", "medical fact": "constraint",
    "decision": "decision", "choice": "decision", "action": "decision", "action item": "decision",
    "todo": "decision", "task": "decision", "plan": "decision", "revision": "decision",
    "change": "decision", "update": "decision", "dec": "decision", "cancellation": "decision",
    "slot": "slot", "request": "slot", "preference": "slot", "slot value": "slot",
    "entity": "entity", "entitie": "entity", "person": "entity", "people": "entity",
    "organization": "entity", "organisation": "entity", "system": "entity", "tool": "entity",
    "name": "entity", "ent": "entity", "service": "entity", "named entity": "entity",
    "structure": "structure", "architecture": "structure", "schema": "structure",
    "relationship": "structure", "relation": "structure", "str": "structure",
    "code": "code", "snippet": "code", "command": "code", "config": "code",
    "configuration": "code", "code snippet": "code",
    "equation": "equation", "formula": "equation", "math": "equation", "eq": "equation",
}

_POLARITY_ALIASES = {
    "must_not": "must_not", "must not": "must_not", "mustnot": "must_not", "negative": "must_not",
    "prohibited": "must_not", "forbidden": "must_not", "never": "must_not", "not": "must_not",
    "no": "must_not", "dont": "must_not", "don't": "must_not", "prohibition": "must_not",
    "must": "must", "required": "must", "positive": "must", "mandatory": "must", "should": "must",
    "cancel": "cancel", "cancelled": "cancel", "canceled": "cancel", "cancellation": "cancel",
    "revoke": "cancel", "revoked": "cancel", "withdrawn": "cancel", "remove": "cancel",
    "neutral": "neutral", "": "neutral", "none": "neutral", "info": "neutral",
}

# Words that are negative by their prefix ("unavailable", "non-smoking", "disallowed", "impossible").
# Over-matching ("install") only means the shorter form is not used, which is always safe.
_NEGATIVE_AFFIX = re.compile(r"\b(?:un|non|dis|in|im|il|ir)-?[a-z]{3,}|\w+less\b|\btoo\b", re.IGNORECASE)
_PAREN_RE = re.compile(r"\s*\([^)]*\)")
_SLOT_RE = re.compile(r"^\s*([^\s=:]+)\s*[=:]\s*(.+?)\s*$")
_ARTICLES = frozenset({"the", "a", "an"})


def normalize_type(raw: Any) -> Optional[str]:
    """Map a free-form type label to one of PATCH_TYPES, or ``None`` if unknown."""
    if raw is None:
        return None
    s = " ".join(str(raw).strip().lower().replace("_", " ").replace("-", " ").split())
    if s in _TYPE_ALIASES:
        return _TYPE_ALIASES[s]
    if s.endswith("s") and s[:-1] in _TYPE_ALIASES:
        return _TYPE_ALIASES[s[:-1]]
    if s.endswith("ies") and (s[:-3] + "y") in _TYPE_ALIASES:
        return _TYPE_ALIASES[s[:-3] + "y"]
    return None


def normalize_polarity(raw: Any) -> str:
    s = " ".join(str(raw or "").strip().lower().replace("-", " ").replace("_", " ").split())
    return _POLARITY_ALIASES.get(s, _POLARITY_ALIASES.get(s.replace(" ", "_"), "neutral"))


def normalize_key_part(text: str) -> str:
    """Case/punctuation-insensitive form used in identity keys."""
    chars = []
    for ch in unicodedata.normalize("NFKC", text or "").lower():
        cat = unicodedata.category(ch)[0]
        chars.append(ch if cat in "LNM" or ch in ".-/" else " ")
    parts = [w.strip(".-/") for w in "".join(chars).split()]
    return " ".join(w for w in parts if w and w not in _ARTICLES)


def parse_slot(payload: str):
    """``"hotel.area = east"`` -> ``("hotel.area", "east")``; otherwise ``(None, None)``."""
    m = _SLOT_RE.match(payload or "")
    if not m:
        return None, None
    name, value = m.group(1).strip().lower(), m.group(2).strip()
    if not name or not value:
        return None, None
    return name, value


def derive_key(patch_type: str, payload: str, entity: str, attribute: str) -> str:
    """Identity of the fact a patch describes ('' when unknown).

    * slots: ``slot::<domain.attribute>`` parsed from ``"domain.attribute = value"``
    * anything with entity + attribute: ``<entity>::<attribute>`` (type- and value-independent,
      so a decision can replace a constraint and a new number replaces an old one)
    """
    if patch_type == "slot":
        name, _ = parse_slot(payload)
        if name:
            return f"slot::{name}"
    e, a = normalize_key_part(entity), normalize_key_part(attribute)
    if e and a:
        return f"{e}::{a}"
    return ""


def truncate_at_word(text: str, max_chars: int):
    """Cut ``text`` to at most ``max_chars`` at a word boundary. Returns (text, truncated)."""
    if max_chars <= 0 or len(text) <= max_chars:
        return text, False
    cut = text[: max_chars - 1]
    space = cut.rfind(" ")
    if space > max_chars // 2:
        cut = cut[:space]
    return cut.rstrip(" ,;:") + "…", True


@dataclass(eq=False)
class SemanticPatch:
    """A typed unit of memory.

    The first six fields keep the dspm <= 0.6 positional signature
    (patch_id, turn_index, patch_type, payload, dependencies, utility).
    ``entity``/``attribute``/``value`` describe *what* the patch is about; they
    drive revision tracking and the compact rendering used under budget pressure.
    Superseded patches are kept (``status`` != "active") as history, never deleted.
    """

    patch_id: str
    turn_index: int
    patch_type: str
    payload: str
    dependencies: List[str] = field(default_factory=list)
    utility: float = 0.0
    entity: str = ""
    attribute: str = ""
    value: str = ""
    polarity: str = "neutral"
    speaker: str = ""
    status: str = "active"
    superseded_by: Optional[str] = None
    supersedes: List[str] = field(default_factory=list)
    conflict_with: List[str] = field(default_factory=list)
    meta: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        canonical = normalize_type(self.patch_type)
        if canonical is None:
            raise ValueError(f"unknown patch type {self.patch_type!r}; expected one of {PATCH_TYPES}")
        self.patch_type = canonical
        self.patch_id = str(self.patch_id)
        self.turn_index = int(self.turn_index)
        self.payload = normalize_text(self.payload)
        self.entity = normalize_text(self.entity)
        self.attribute = normalize_text(self.attribute)
        self.value = normalize_text(self.value)
        self.speaker = normalize_text(self.speaker)
        self.polarity = normalize_polarity(self.polarity)
        if self.status not in STATUSES:
            raise ValueError(f"invalid status {self.status!r}")
        self.dependencies = [str(d) for d in (self.dependencies or []) if str(d).strip()]
        self.supersedes = [str(d) for d in (self.supersedes or [])]
        self.conflict_with = [str(d) for d in (self.conflict_with or [])]
        self.meta = dict(self.meta or {})
        if self.patch_type == "slot" and not self.value:
            _, v = parse_slot(self.payload)
            if v:
                self.value = v
        if not self.payload:
            if self.entity and self.attribute and self.value:
                self.payload = f"{self.entity} {self.attribute}: {self.value}"
            else:
                raise ValueError("patch payload is empty")
        self._fingerprint = hashlib.md5(
            f"{self.patch_type}|{self.payload.lower()}".encode("utf-8")).hexdigest()[:16]
        self._key = derive_key(self.patch_type, self.payload, self.entity, self.attribute)
        self._subject = subject_tokens(self.payload)

    # -- identity ---------------------------------------------------------
    @property
    def fingerprint(self) -> str:
        """Exact-duplicate detector: type + case-insensitive payload."""
        return self._fingerprint

    @property
    def slot_key(self) -> str:
        """Identity key of the described fact ('' if unknown). See :func:`derive_key`."""
        return self._key

    @property
    def subject(self):
        return self._subject

    @property
    def is_critical(self) -> bool:
        return self.patch_type in CRITICAL_TYPES

    @property
    def is_active(self) -> bool:
        return self.status == "active"

    @property
    def tag(self) -> str:
        return TYPE_TAGS[self.patch_type]

    # -- rendering --------------------------------------------------------
    def compact_form(self) -> Optional[str]:
        """Shorter lossless-by-construction form built from entity/attribute/value.

        Returns ``None`` when it would not be shorter or could lose meaning
        (missing fields, a negation not carried by polarity/value, a "must_not"
        value that is negative already, e.g. "unavailable", a number losing its unit).
        """
        if not (self.entity and self.attribute and self.value):
            return None
        value = self.value
        neg_payload, neg_value = has_negation(self.payload), has_negation(value)
        if self.polarity == "must_not":
            if not neg_value:
                # "NOT <value>" only when the sentence itself negates and the value is a plain positive
                # phrase: "NOT unavailable due to work" would say the opposite of what was meant.
                if not neg_payload or _NEGATIVE_AFFIX.search(value):
                    return None
                value = "NOT " + value
        elif neg_payload and not neg_value:
            return None
        text = f"{self.entity} {self.attribute}: {value}"
        if not units_preserved(self.payload, text):
            return None
        return text if len(text) < len(self.payload) else None

    def render(self, form: str = "full", lineage: bool = False) -> str:
        body = self.payload
        if form == "compact":
            body = self.compact_form() or self.payload
        speaker = self.speaker
        if speaker and speaker.lower() != "user":
            body = f"({speaker}) {body}"
        if self.conflict_with:
            body += " [CONFLICTING STATEMENTS]"
        was = self.meta.get("was")
        if lineage and was:
            body += f" (was {was})"
        return f"[{self.tag}] {body}"

    def member_text(self, form: str = "full", lineage: bool = False,
                    names: Optional[List[str]] = None) -> str:
        """The item as one entry of a grouped line (``layout="grouped"``): no tag and no speaker,
        and without its subject at the start, because the line starts with it.

        ``names`` are the spellings of the subject to strip ("Mr. Nowak (Edward)", "Mr. Nowak");
        by default the entity with and without a parenthesis.  A slot becomes "attribute: value".
        """
        body = None
        if self.patch_type == "slot" and self.attribute and self.value:
            body = f"{self.attribute.replace('_', ' ')}: {self.value}"
            if not units_preserved(self.payload, body):
                body = None
        if body is None and form == "compact":
            cf = self.compact_form()
            if cf and self.entity and cf.lower().startswith(self.entity.lower() + " "):
                body = cf[len(self.entity) + 1:].replace("_", " ") if "_" in self.attribute else cf[len(self.entity) + 1:]
        if body is None:
            body = self.payload.rstrip(".")
            if names is None:
                names = [self.entity, _PAREN_RE.sub("", self.entity).strip()]
            lead = re.match(r"(?:the|a|an)\s+", body, re.IGNORECASE)
            head = body[lead.end():] if lead else body
            for name in sorted({n.replace("_", " ").strip() for n in names if n and n.strip()}, key=len, reverse=True):
                if not head.lower().startswith(name.lower()):
                    continue
                rest = head[len(name):]
                if rest.lstrip().startswith("("):
                    rest = _PAREN_RE.sub("", rest, count=1)
                m = re.match(r"^(?:'s|’s)?[\s,:;-]+(\S.*)$", rest)
                if m and len(m.group(1)) >= 3:
                    body = m.group(1)
                break
        if self.conflict_with:
            body += " [CONFLICTING STATEMENTS]"
        was = self.meta.get("was")
        if lineage and was:
            body += f" (was {was})"
        return body

    def to_prompt_str(self) -> str:
        s = f"{self.patch_id} | {self.patch_type} | {self.payload}"
        if self.entity and self.attribute:
            s += f" | entity={self.entity}; attribute={self.attribute}"
        return s

    @property
    def token_cost(self) -> int:
        """Tokens of the full rendered line with the default counter."""
        return count_tokens(self.render("full"))

    # -- serialisation ----------------------------------------------------
    def to_dict(self) -> Dict[str, Any]:
        return {
            "patch_id": self.patch_id, "turn_index": self.turn_index,
            "patch_type": self.patch_type, "payload": self.payload,
            "dependencies": list(self.dependencies), "entity": self.entity,
            "attribute": self.attribute, "value": self.value, "polarity": self.polarity,
            "speaker": self.speaker, "status": self.status, "superseded_by": self.superseded_by,
            "supersedes": list(self.supersedes), "conflict_with": list(self.conflict_with),
            "meta": {k: v for k, v in self.meta.items() if not str(k).startswith("_")},
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "SemanticPatch":
        if not isinstance(d, dict):
            raise ValueError("patch must be an object")
        for k in ("patch_id", "turn_index", "patch_type", "payload"):
            if k not in d:
                raise ValueError(f"patch missing field {k!r}")
        turn = d["turn_index"]
        if isinstance(turn, bool) or not isinstance(turn, (int, float, str)):
            raise ValueError("turn_index must be an integer")
        try:
            turn = int(turn)
        except (TypeError, ValueError):
            raise ValueError(f"turn_index must be an integer, got {d['turn_index']!r}") from None
        if not isinstance(d["payload"], str) or not isinstance(d["patch_type"], str):
            raise ValueError("payload and patch_type must be strings")
        pid = d["patch_id"]
        if isinstance(pid, bool) or not isinstance(pid, (str, int)) or not str(pid).strip():
            raise ValueError("patch_id must be a non-empty string")
        meta = d.get("meta")
        if meta is None:
            meta = {}
        elif not isinstance(meta, dict):
            raise ValueError("meta must be an object")
        lists = {}
        for key in ("dependencies", "supersedes", "conflict_with"):
            value = d.get(key)
            if value is None:
                value = []
            elif not isinstance(value, list):
                raise ValueError(f"{key} must be a list")
            lists[key] = [str(v) for v in value]
        superseded_by = d.get("superseded_by")
        if superseded_by is not None and not isinstance(superseded_by, str):
            raise ValueError("superseded_by must be a string or null")
        for key in ("entity", "attribute", "value", "polarity", "speaker", "status"):
            if d.get(key) is not None and not isinstance(d.get(key), str):
                raise ValueError(f"{key} must be a string")
        return cls(
            patch_id=d["patch_id"], turn_index=turn, patch_type=d["patch_type"],
            payload=d["payload"], dependencies=lists["dependencies"],
            entity=d.get("entity") or "", attribute=d.get("attribute") or "", value=d.get("value") or "",
            polarity=d.get("polarity") or "neutral", speaker=d.get("speaker") or "",
            status=d.get("status") or "active", superseded_by=superseded_by,
            supersedes=lists["supersedes"], conflict_with=lists["conflict_with"],
            meta=meta,
        )

    def __repr__(self) -> str:
        flag = "" if self.status == "active" else f", status={self.status}"
        return f"SemanticPatch({self.patch_id}, t{self.turn_index}, {self.patch_type}, {self.payload!r}{flag})"
