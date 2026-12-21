"""A local, searchable copy of a conversation's turns, cut into short excerpts.

The memory keeps facts; the archive keeps the words.  When a question needs more than facts
("summarize the call with Marta", "why did we drop Redis?"), the best-matching excerpts of the
original turns can be quoted back, found by BM25 with no LLM call.

The archive is an append-only JSON Lines file: one line per excerpt, with its search terms stored,
so a new process (one per Claude Code hook call) loads it without tokenizing again.  It holds
conversation text: keep it private.  Secrets should be redacted before :meth:`TurnArchive.add`
(the Claude Code hook does).
"""
from __future__ import annotations

import json
import math
import os
import re
from collections import Counter
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

from .textutil import content_terms
from .tokens import count_tokens

EXCERPT_TOKENS = 120
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+|\n{2,}|\n(?=\s*(?:[-*•]|\d+[.)])\s)")


def split_excerpts(text: str, size: int = EXCERPT_TOKENS) -> List[str]:
    """``text`` in pieces of about ``size`` tokens, cut between sentences or lines (inside a very
    long sentence, between words)."""
    parts: List[str] = []
    for sent in (x.strip() for x in _SENTENCE_RE.split(text or "")):
        if not sent:
            continue
        if count_tokens(sent) <= size:
            parts.append(sent)
            continue
        words = sent.split()
        step = max(8, int(size * 0.7))
        parts.extend(" ".join(words[i:i + step]) for i in range(0, len(words), step))
    out: List[str] = []
    cur = ""
    for part in parts:
        cand = f"{cur} {part}" if cur else part
        if cur and count_tokens(cand) > size:
            out.append(cur)
            cur = part
        else:
            cur = cand
    if cur:
        out.append(cur)
    return out


class TurnArchive:
    """Excerpts of conversation turns on disk, searchable by BM25.

    Each excerpt records its session, the byte offset that ends its turn in that session's
    transcript (``offset``), the role, the turn's position and the piece number, so a caller can
    leave out what is still in the model's context.
    """

    def __init__(self, path: str, k1: float = 1.2, b: float = 0.75):
        self.path = path
        self.k1, self.b = k1, b
        self.entries: List[Dict[str, Any]] = []
        self._index: Optional[Dict[str, List[tuple]]] = None
        if path and os.path.exists(path):
            with open(path, encoding="utf-8") as fh:
                for line in fh:
                    try:
                        e = json.loads(line)
                    except ValueError:
                        continue                         # a torn last line: skip it
                    if isinstance(e, dict) and isinstance(e.get("x"), str) and isinstance(e.get("k"), list):
                        self.entries.append(e)

    def __len__(self) -> int:
        return len(self.entries)

    def add(self, session: str, role: str, text: str, offset: int, when: str = "") -> int:
        """Append ``text`` (one turn) as excerpts; returns how many were written."""
        rows = []
        for i, piece in enumerate(split_excerpts(text)):
            terms = content_terms(piece)
            if not terms:
                continue
            rows.append({"id": f"{session[:12]}:{offset}:{i}", "s": session, "o": int(offset), "r": role,
                         "w": when, "x": piece, "k": terms, "n": count_tokens(piece)})
        if not rows:
            return 0
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        self.entries.extend(rows)
        self._index = None
        return len(rows)

    def trim(self, keep: int) -> int:
        """Keep the newest ``keep`` excerpts on disk (an atomic rewrite); returns how many were dropped.
        Leaves the file as it is when it cannot be replaced right now (Windows: a reader has it open)."""
        drop = len(self.entries) - max(0, int(keep))
        if drop <= 0:
            return 0
        kept = self.entries[drop:]
        tmp = f"{self.path}.{os.getpid()}.tmp"
        try:
            with open(tmp, "w", encoding="utf-8") as fh:
                for row in kept:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            os.replace(tmp, self.path)
        except OSError:
            try:
                os.remove(tmp)
            except OSError:
                pass
            return 0
        self.entries = kept
        self._index = None
        return drop

    def _build(self) -> Dict[str, List[tuple]]:
        index: Dict[str, List[tuple]] = {}
        for i, e in enumerate(self.entries):
            for term, tf in Counter(e["k"]).items():
                index.setdefault(term, []).append((i, tf))
        self._index = index
        return index

    def search(self, query: str, budget: int, *, eligible: Callable[[Dict[str, Any]], bool] = lambda e: True,
               exclude: Iterable[str] = (), min_terms: int = 1, need_rare: bool = False,
               rare_frac: float = 0.03) -> List[Dict[str, Any]]:
        """Best-matching excerpts that fit in ``budget`` tokens, returned in conversation order.

        ``eligible`` filters entries (e.g. only text no longer in the model's context), ``exclude``
        skips ids already shown, and ``min_terms`` asks each excerpt to match that many distinct
        query terms (fewer if the query has fewer).  With ``need_rare`` one of them must be a distinctive
        word (in at most ``rare_frac`` of the excerpts), so a prompt of common words quotes nothing.
        An excerpt with no word beyond the query's (an echo of it) is never returned."""
        q_terms = list(dict.fromkeys(content_terms(query or "")))
        if not q_terms or budget <= 0 or not self.entries:
            return []
        index = self._index if self._index is not None else self._build()
        n = len(self.entries)
        avg = sum(len(e["k"]) for e in self.entries) / n or 1.0
        skip = set(exclude)
        scores: Dict[int, float] = {}
        matched: Dict[int, int] = {}
        rare: Dict[int, int] = {}
        rare_df = max(2, int(rare_frac * n))
        for term in q_terms:
            posting = index.get(term)
            if not posting:
                continue
            idf = math.log(1 + (n - len(posting) + 0.5) / (len(posting) + 0.5))
            for i, tf in posting:
                dl = len(self.entries[i]["k"])
                scores[i] = scores.get(i, 0.0) + idf * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * dl / avg))
                matched[i] = matched.get(i, 0) + 1
                if len(posting) <= rare_df:
                    rare[i] = rare.get(i, 0) + 1
        need = max(1, min(min_terms, len(q_terms)))
        q_set = set(q_terms)
        ranked = sorted((i for i in scores if matched[i] >= need and (rare.get(i) or not need_rare)
                         and set(self.entries[i]["k"]) - q_set),
                        key=lambda i: (-scores[i], -i))
        chosen: List[int] = []
        used = 0
        for i in ranked:
            e = self.entries[i]
            if e["id"] in skip or not eligible(e):
                continue
            cost = int(e.get("n") or count_tokens(e["x"])) + 8
            if used + cost > budget:
                continue
            chosen.append(i)
            used += cost
            if used >= budget - 20:
                break
        return [self.entries[i] for i in sorted(chosen)]


def render_excerpts(entries: Sequence[Dict[str, Any]], label: Callable[[Dict[str, Any]], str]) -> List[str]:
    """One line per excerpt: ``[label] text``; consecutive pieces of one turn share a line."""
    lines: List[str] = []
    last_turn = None
    for e in entries:
        turn = (e.get("s"), e.get("o"))
        if turn == last_turn and lines:
            lines[-1] += " … " + e["x"]
        else:
            lines.append(f"[{label(e)}] {e['x']}")
        last_turn = turn
    return lines
