"""Merging new patches into memory with explicit versioning.

Nothing is ever deleted.  When a new patch describes the same fact as an
active one, the *older* of the two (by turn index) becomes ``superseded``
(or ``cancelled``) and stays in memory as history.  Same-turn disagreements
are kept and flagged as conflicts instead of being resolved silently.

A new patch is linked to an existing one in three ways, strongest first:

1. **explicit** - the extractor listed the old patch id in ``supersedes``
   (it sees active memory with ids), or a ``cancel`` patch shares its key;
2. **key** - same identity key (``entity::attribute`` or ``slot::domain.attribute``),
   independent of patch type and value;
3. **heuristic** (critical patches only, optional) - identical subject words
   (at least two) with only values / negations / revision words differing.
   Deliberately conservative: "EU refunds" and "US refunds" never match.

The merge is order-aware: if an *older* turn arrives after a newer one (async
batches, merged saves), the older patch is stored as history instead of
overriding the newer value.
"""
from __future__ import annotations

import re

import logging
from typing import Dict, Iterable, List, Optional

from .patch import SemanticPatch
from .textutil import has_negation

logger = logging.getLogger(__name__)


def _note(log: Optional[list], kind: str, **info) -> None:
    entry = {"type": kind}
    entry.update(info)
    if log is not None:
        log.append(entry)
    logger.debug("dspm merge: %s %s", kind, info)


def _short_value(p: SemanticPatch) -> str:
    if p.value:
        return p.value
    if len(p.payload) <= 80:
        return p.payload
    cut = p.payload[:77]
    return (cut.rsplit(" ", 1)[0] if " " in cut else cut) + "…"


class MemoryIndex:
    """Indexes over a memory list (active + history)."""

    def __init__(self, memory: List[SemanticPatch]):
        self.by_id: Dict[str, SemanticPatch] = {}
        self.seq: Dict[int, int] = {}
        self.active_by_fp: Dict[str, SemanticPatch] = {}
        self.active_by_key: Dict[str, List[SemanticPatch]] = {}
        self.active_by_subject: Dict[frozenset, List[SemanticPatch]] = {}
        self._counter = 0
        for p in memory:
            self.add(p)

    def add(self, p: SemanticPatch) -> None:
        self.by_id[p.patch_id] = p
        self.seq[id(p)] = self._counter
        self._counter += 1
        if p.status == "active":
            self.active_by_fp.setdefault(p.fingerprint, p)
            if p.slot_key:
                self.active_by_key.setdefault(p.slot_key, []).append(p)
            if p.is_critical and len(p.subject) >= 2:
                self.active_by_subject.setdefault(p.subject, []).append(p)

    def deactivate(self, p: SemanticPatch) -> None:
        if self.active_by_fp.get(p.fingerprint) is p:
            del self.active_by_fp[p.fingerprint]
        for index, key in ((self.active_by_key, p.slot_key), (self.active_by_subject, p.subject)):
            group = index.get(key)
            if group:
                group[:] = [q for q in group if q is not p]
                if not group:
                    del index[key]

    def order(self, p: SemanticPatch):
        return (p.turn_index, self.seq.get(id(p), 0))

    def unique_id(self, base: str) -> str:
        i = 1
        while f"{base}_{i}" in self.by_id:
            i += 1
        return f"{base}_{i}"


_FILLER = frozenset("""the and for with that this from was were are has have had his her their its they them
she him not but who what when where which into over under than then also about after before during will would
should could can may might must been being does did done each very more most some such only own same other
just any all""".split())


def _same_matter(a: SemanticPatch, b: SemanticPatch) -> bool:
    """Whether two items state the same kind of thing ("budget is $50" / "budget is $80"), so that two
    different values in one turn are a conflict.  Distinct statements that only share an entity and
    attribute label (two different rules about one subject) are not."""
    def words(p: SemanticPatch) -> set:
        return {w for w in re.findall(r"[^\W\d_]{3,}", p.payload.lower()) if w not in _FILLER}
    wa, wb = words(a), words(b)
    if not wa or not wb:
        return True
    return len(wa & wb) / min(len(wa), len(wb)) >= 0.5


_COMPARE_RE = re.compile(r"\b(?:exceed\w*|more|less|fewer|greater|above|below|over|under|than|least|most|"
                         r"longer|shorter|higher|lower|before|after|until)\b", re.IGNORECASE)


def _excludes(p: SemanticPatch) -> bool:
    """A negated statement that rules something out ("must not be Warsaw", "we don't use Redis"),
    as opposed to a negated limit ("must not exceed 30 s")."""
    return has_negation(p.payload) and not _COMPARE_RE.search(p.payload)


def _compatible(a: SemanticPatch, b: SemanticPatch) -> bool:
    """"X is not Warsaw" and "X is Gdansk" in one turn agree: one rules out a value, the other names a
    different one.  "X is Warsaw" / "X is not Warsaw" do not (nothing differs but the negation)."""
    if _excludes(a) == _excludes(b) or has_negation(a.payload) == has_negation(b.payload):
        return False
    def words(p: SemanticPatch) -> set:
        return {w for w in re.findall(r"[^\W_]{2,}", p.payload.lower()) if w not in _FILLER
                and not has_negation(w)}
    wa, wb = words(a), words(b)
    return bool(wa - wb) and bool(wb - wa)


def _resolve(idx: MemoryIndex, a: SemanticPatch, b: SemanticPatch, log: Optional[list],
             reason: str, explicit: bool = False, prefer_existing: bool = False,
             revision_log: Optional[list] = None) -> None:
    """``a`` and ``b`` describe the same fact: the newer one wins.

    ``b`` is the incoming patch.  With ``explicit`` the incoming patch wins even
    within the same turn (a correction like "actually 20, not 30").  With
    ``prefer_existing`` the existing patch ``a`` always wins (used when merging
    an older saved file into live memory).
    """
    if a is b or a.status != "active" or b.status != "active":
        return
    if prefer_existing:
        older, newer = b, a
    elif explicit:
        if a.turn_index > b.turn_index:
            _note(log, "reference_to_newer_ignored", patch=b.patch_id, ref=a.patch_id)
            return
        older, newer = a, b
    else:
        if a.turn_index == b.turn_index:
            same_value = bool(a.value) and a.value.lower() == b.value.lower()
            if same_value or a.payload.lower() == b.payload.lower():
                older, newer = a, b                      # same-turn restatement
            elif not _same_matter(a, b) or _compatible(a, b):
                return                                   # two separate facts that share a key: keep both
            else:
                if b.patch_id not in a.conflict_with:
                    a.conflict_with.append(b.patch_id)
                if a.patch_id not in b.conflict_with:
                    b.conflict_with.append(a.patch_id)
                _note(log, "conflict", patches=[a.patch_id, b.patch_id], reason=reason,
                      text=[a.payload, b.payload])
                return
        else:
            older, newer = (a, b) if idx.order(a) < idx.order(b) else (b, a)

    older.status = "cancelled" if newer.polarity == "cancel" else "superseded"
    older.superseded_by = newer.patch_id
    if older.patch_id not in newer.supersedes:
        newer.supersedes.append(older.patch_id)
    if newer.polarity != "cancel" and not prefer_existing:
        prev_turn = newer.meta.get("was_turn")
        old_value = _short_value(older)
        restated = old_value.strip().lower() in (_short_value(newer).strip().lower(), newer.payload.strip().lower())
        if (prev_turn is None or older.turn_index >= prev_turn) and not restated:
            newer.meta["was"] = old_value       # a restatement of the same value is not a change
            newer.meta["was_turn"] = older.turn_index
    # an item that was in conflict with the loser is no longer in conflict
    for pid in list(older.conflict_with):
        other = idx.by_id.get(pid)
        if other is not None and older.patch_id in other.conflict_with:
            other.conflict_with.remove(older.patch_id)
    idx.deactivate(older)
    _note(revision_log, older.status, patch=older.patch_id, by=newer.patch_id, reason=reason,
          old=older.payload, new=newer.payload)


def merge_into_memory(memory: List[SemanticPatch], new_patches: Iterable[SemanticPatch],
                      error_log: Optional[list] = None, *, heuristic: bool = True,
                      index: Optional[MemoryIndex] = None,
                      prefer_existing: bool = False,
                      revision_log: Optional[list] = None) -> List[SemanticPatch]:
    """Merge ``new_patches`` into ``memory`` in place; returns the patches that were stored.

    Exact duplicates of an *active* patch are skipped.  Stored patches may be
    history already (when an older turn arrives late).  With ``prefer_existing``
    every incoming patch that describes the same fact as an active patch is
    stored as history instead (used to merge an older save into live memory).

    ``error_log`` receives anomalies (conflicts, unknown references, renamed
    duplicate ids); ``revision_log`` receives normal events (superseded,
    cancelled, duplicate skipped).
    """
    idx = index or MemoryIndex(memory)
    stored: List[SemanticPatch] = []
    for p in new_patches:
        if p.patch_id in idx.by_id:
            new_id = idx.unique_id(p.patch_id)
            _note(error_log, "duplicate_id_renamed", old=p.patch_id, new=new_id)
            p.patch_id = new_id
        if p.status == "active" and p.fingerprint in idx.active_by_fp:
            same = idx.active_by_fp[p.fingerprint]
            if p.polarity == "cancel" and same.polarity != "cancel" and not prefer_existing:
                # a withdrawal that restates the item it withdraws ("hotel.type = guesthouse",
                # polarity cancel) is not a duplicate: it cancels that item
                refs = list(p.meta.get("refs_cancel") or [])
                if same.patch_id not in refs:
                    refs.append(same.patch_id)
                p.meta["refs_cancel"] = refs
            else:
                _note(revision_log, "duplicate_skipped", patch=p.patch_id,
                      existing=same.patch_id, text=p.payload)
                continue
        refs_supersede = [str(r) for r in p.meta.pop("refs_supersede", []) or []]
        refs_cancel = [str(r) for r in p.meta.pop("refs_cancel", []) or []]
        memory.append(p)
        idx.add(p)
        stored.append(p)
        if p.status != "active":
            continue

        if prefer_existing:
            refs_cancel, refs_supersede = [], []

        # 1. explicit references from the extractor
        for rid in refs_cancel + refs_supersede:
            q = idx.by_id.get(rid)
            if q is None or q is p:
                _note(error_log, "unknown_reference", patch=p.patch_id, ref=rid)
                continue
            if rid in refs_cancel and p.polarity != "cancel":
                p.polarity = "cancel"
            _resolve(idx, q, p, error_log, "explicit", explicit=True, revision_log=revision_log)
            if p.status != "active":
                break
        if p.status != "active":
            continue
        if p.polarity == "cancel" and p.slot_key:
            for q in list(idx.active_by_key.get(p.slot_key, [])):
                if q is not p:
                    _resolve(idx, q, p, error_log, "cancel", explicit=True,
                             prefer_existing=prefer_existing, revision_log=revision_log)
                    if p.status != "active":
                        break

        # 2. same identity key
        if p.slot_key and p.status == "active":
            for q in list(idx.active_by_key.get(p.slot_key, [])):
                if q is not p:
                    _resolve(idx, q, p, error_log, "key", prefer_existing=prefer_existing,
                             revision_log=revision_log)
                    if p.status != "active":
                        break

        # 3. conservative subject heuristic for constraints/decisions
        if heuristic and p.status == "active" and p.is_critical and len(p.subject) >= 2:
            for q in list(idx.active_by_subject.get(p.subject, [])):
                if q is not p and q.is_critical:
                    _resolve(idx, q, p, error_log, "heuristic", prefer_existing=prefer_existing,
                             revision_log=revision_log)
                    if p.status != "active":
                        break

        # 4. a cancel that only restates what it withdrew carries no current fact:
        #    keep it as history so the withdrawn value is not rendered as current
        if p.status == "active" and p.polarity == "cancel":
            _retire_withdrawal(idx, p, revision_log)
    return stored


def _restates(cancel: SemanticPatch, target: SemanticPatch) -> bool:
    if cancel.fingerprint == target.fingerprint:
        return True
    return (cancel.patch_type == "slot" and target.patch_type == "slot" and bool(cancel.slot_key)
            and cancel.slot_key == target.slot_key and bool(cancel.value)
            and cancel.value.lower() == target.value.lower())


def _retire_withdrawal(idx: MemoryIndex, p: SemanticPatch, revision_log: Optional[list]) -> None:
    targets = [idx.by_id.get(t) for t in p.supersedes]
    hit = next((t for t in targets if t is not None and t.status == "cancelled"
                and t.superseded_by == p.patch_id and _restates(p, t)), None)
    if hit is None:
        return
    p.status = "cancelled"
    p.meta["withdrawal"] = True
    idx.deactivate(p)
    _note(revision_log, "withdrawal_recorded", patch=p.patch_id, withdrew=hit.patch_id, text=p.payload)


def active_patches(memory: Iterable[SemanticPatch]) -> List[SemanticPatch]:
    return [p for p in memory if p.status == "active"]
