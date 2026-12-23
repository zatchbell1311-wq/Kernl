"""DSPMEngine: choose and render memory under a hard token budget.

Guarantees (with respect to the engine's token counter):

* The returned context never exceeds the budget.  If the active constraints
  and decisions cannot fit, the engine raises :class:`BudgetTooSmallError`
  (policy ``"raise"``), grows the budget (``"expand"``), or keeps the most
  relevant ones and appends an explicit omission line (``"prioritize"``).
* With ``"expand"`` the larger budget applies to that call only (see
  ``ContextResult.expanded_from``); the configured budget is not changed.
* Constraints and decisions are never cut into fragments.  Under pressure the
  engine first drops "(was X)" lineage, then switches individual items to a
  compact ``entity attribute: value`` form, which is only used when it keeps
  the value, its unit and any negation.
* Only active patches are rendered; superseded values never appear as current.

Layouts: ``"lines"`` (default) renders one tagged line per item; ``"grouped"`` renders sections
("Rules and conditions:", "Facts:", ...) with one line per subject ("- Mr. Nowak: item; item"),
which says the same in fewer tokens.  The budget is enforced the same way for both.
"""
from __future__ import annotations

import heapq
import logging
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Tuple

from .errors import BudgetTooSmallError
from .patch import CRITICAL_TYPES, PATCH_TYPES, SemanticPatch  # noqa: F401 (CRITICAL_TYPES re-exported)
from .relevance import Embedder, RelevanceScorer
from .textutil import has_negation
from .tokens import CachedCounter, TokenCounter

logger = logging.getLogger(__name__)

TYPE_ORDER = {t: i for i, t in enumerate(PATCH_TYPES)}
TYPE_PRIOR = {"constraint": 1.0, "decision": 0.9, "slot": 0.7, "code": 0.6, "equation": 0.6,
              "entity": 0.45, "structure": 0.45}
POLICIES = ("raise", "expand", "prioritize")
# How items the assistant said are ranked against the user's (see DSPMEngine):
#   after_user    the user's items first; the assistant's constraints/decisions are not guaranteed a place
#   weighted      the assistant's items count ASSISTANT_WEIGHT of their utility and are not guaranteed
#   unguaranteed  the assistant's constraints/decisions are not guaranteed; no other speaker preference
#   legacy        speaker ignored (dspm <= 0.7.0)
ASSISTANT_RANKS = ("after_user", "weighted", "unguaranteed", "legacy")
ASSISTANT_WEIGHT = 0.5
# Line order of the rendered memory:
#   type    grouped by type (constraints, decisions, slots, ...), oldest first inside a group
#   stable  guaranteed items (constraints/decisions) oldest first, then the others oldest first.
#           New items land at the end of their block, so consecutive contexts share a longer
#           common beginning: better for provider prompt caches (vLLM prefix cache, OpenAI/Groq caching).
ORDERS = ("type", "stable")
LAYOUTS = ("lines", "grouped")
SECTION_TITLES = {"constraint": "Rules and conditions:", "decision": "Decisions and agreed actions:",
                  "slot": "Current values:", "entity": "Facts:", "structure": "Structure:",
                  "code": "Code (reproduce exactly):", "equation": "Formulas:"}
GROUP_CHUNK = 8                                   # most items on one grouped line
_UNGROUPED = frozenset({"code", "equation"})      # always one item per line (may hold ";")
W_RELEVANCE, W_RECENCY, W_TYPE, W_DEPS = 0.55, 0.25, 0.10, 0.10
# Selection without a query (no question to rank by): spread over subjects and over the
# conversation, with a weaker recency preference.  An item's score is divided by
# (1 + ALPHA * items already chosen about the same subject) * (1 + BETA * items from the same part).
COVERAGE_ALPHA, COVERAGE_BETA, COVERAGE_PARTS = 0.5, 0.3, 8

_PAREN_RE = re.compile(r"\s*\([^)]*\)")
_NUM_RE = re.compile(r"\d+(?:[.,:/]\d+)*")
_WORD_RE = re.compile(r"[a-z][a-z'’-]{2,}")
_STOP = frozenset("""the and for with that this from was were are has have had his her their its they them
she him not but who what when where which into onto over under than then also about after before during
will would should could can may might must been being does did done each very more most some such only
own same other just""".split())


def entity_key(entity: str) -> str:
    """Grouping key of an entity: "Mr. Nowak (Edward)", "mr. nowak" and "the Mr. Nowak's" match."""
    e = _PAREN_RE.sub("", (entity or "").replace("_", " ")).strip()
    e = re.sub(r"(?:'s|’s)$", "", e)
    e = re.sub(r"^(?:the|a|an)\s+", "", e, flags=re.IGNORECASE)
    return " ".join(e.lower().split())


def _signature(text: str):
    low = text.lower()
    return (has_negation(text), frozenset(_NUM_RE.findall(low)),
            frozenset(w for w in _WORD_RE.findall(low) if w not in _STOP))


def _covered_by(c, s) -> bool:
    """Whether an item with signature ``c`` adds nothing to one with signature ``s``: same negation,
    no new number and (almost) no new word."""
    if c[0] != s[0] or not c[1] <= s[1] or not c[2]:
        return False
    share = len(c[2] & s[2]) / len(c[2])
    return share >= (1.0 if len(c[2]) <= 3 else 0.85)

_TEMPLATE_TYPES = frozenset({"entity", "structure"})


def _template(p) -> Optional[str]:
    """A plain fact with its numbers masked ("Vendor note item # discussed shipping"), so a pasted list
    of near-identical lines cannot fill the memory; None for types where numbers carry the meaning."""
    if p.patch_type not in _TEMPLATE_TYPES or not _NUM_RE.search(p.payload):
        return None
    return " ".join(_NUM_RE.sub("#", p.payload.lower()).split())


_State = Tuple[str, bool, str, int]   # (form, lineage, rendered text, tokens)


@dataclass
class ContextItem:
    patch: SemanticPatch
    form: str
    lineage: bool
    text: str
    tokens: int


@dataclass
class ContextResult:
    """Outcome of one :meth:`DSPMEngine.select` call."""

    text: str
    items: List[ContextItem]
    tokens: int
    budget: int
    omitted_criticals: List[SemanticPatch] = field(default_factory=list)
    skipped_noncriticals: int = 0
    mode: str = "full"                 # full | compact | prioritized | empty
    expanded_from: Optional[int] = None
    active_criticals: int = 0
    guaranteed_ids: Optional[frozenset] = None   # ids of the items the budget had to hold (None: all criticals)
    skipped_duplicates: int = 0        # optional items left out because a chosen item already says them
    layout: str = "lines"

    @property
    def selected(self) -> List[SemanticPatch]:
        return [it.patch for it in self.items]

    @property
    def critical_rendered(self) -> int:
        if self.guaranteed_ids is not None:
            return sum(1 for it in self.items if it.patch.patch_id in self.guaranteed_ids)
        return sum(1 for it in self.items if it.patch.is_critical)

    @property
    def critical_coverage(self) -> float:
        """Share (%) of active constraints/decisions present in the context (each rendered intact)."""
        if not self.active_criticals:
            return 100.0
        return round(100.0 * self.critical_rendered / self.active_criticals, 1)


class _LineCost:
    """Token accounting for ``layout="lines"``: one line per item."""

    def __init__(self, sep: int):
        self.sep, self.n, self.total = sep, 0, 0
        self._cur: Dict[int, int] = {}

    def cost(self, p: SemanticPatch, text: str, tokens: int) -> int:
        return tokens + (self.sep if self.n else 0)

    def add(self, p: SemanticPatch, text: str, tokens: int) -> int:
        c = self.cost(p, text, tokens)
        self.n += 1
        self.total += c
        self._cur[id(p)] = tokens
        return c

    def change(self, p: SemanticPatch, text: str, tokens: int) -> int:
        d = tokens - self._cur[id(p)]
        self._cur[id(p)] = tokens
        self.total += d
        return d


class _GroupCost:
    """Token accounting for ``layout="grouped"``: a section title per type and one line per
    subject (re-rendered and counted whenever a member is added or changes)."""

    def __init__(self, engine: "DSPMEngine", headers: Dict[tuple, str], okey, sep: int):
        self.e, self.headers, self.okey, self.sep = engine, headers, okey, sep
        self.n, self.total = 0, 0
        self.groups: Dict[tuple, List[list]] = {}
        self.gcost: Dict[tuple, int] = {}
        self.sections: Counter = Counter()

    def _tokens(self, g: tuple, members: List[list]) -> int:
        lines = self.e._group_lines(self.headers.get(g), [(m[1], m[2]) for m in members])
        return sum(self.e._count(line) + self.sep for line in lines)

    def _section(self, p: SemanticPatch) -> int:
        if self.sections[p.patch_type]:
            return 0
        return self.e._count(SECTION_TITLES[p.patch_type]) + self.sep

    def cost(self, p: SemanticPatch, text: str, tokens: int) -> int:
        g = self.e._gkey(p, self.headers)
        members = sorted(self.groups.get(g, []) + [[self.okey(p), p, text]], key=lambda m: m[0])
        return self._tokens(g, members) - self.gcost.get(g, 0) + self._section(p)

    def add(self, p: SemanticPatch, text: str, tokens: int) -> int:
        g = self.e._gkey(p, self.headers)
        c = self.cost(p, text, tokens)
        if g not in self.groups:
            self.sections[p.patch_type] += 1
        members = self.groups.setdefault(g, [])
        members.append([self.okey(p), p, text])
        members.sort(key=lambda m: m[0])
        self.gcost[g] = self._tokens(g, members)
        self.n += 1
        self.total += c
        return c

    def change(self, p: SemanticPatch, text: str, tokens: int) -> int:
        g = self.e._gkey(p, self.headers)
        members = self.groups[g]
        for m in members:
            if m[1] is p:
                m[2] = text
        new = self._tokens(g, members)
        d = new - self.gcost[g]
        self.gcost[g] = new
        self.total += d
        return d


class _Queue:
    """Candidates in priority order.  ``key(p)`` gives the fixed part of the sort key and
    ``score(p)`` the score (higher first).  With coverage, a score is divided by how often its
    subject and its part of the conversation were already chosen (see :data:`COVERAGE_ALPHA`);
    scores only fall, so a lazily re-scored heap gives the exact greedy order."""

    def __init__(self, items, key, score, cover=None):
        self._key, self._score, self._cover = key, score, cover
        self._subj: Counter = Counter()
        self._part: Counter = Counter()
        self._heap = [(key(p), -self._current(p), i, p) for i, p in enumerate(items)]
        heapq.heapify(self._heap)

    def _current(self, p) -> float:
        base = self._score(p)
        if self._cover is None:
            return base
        subj, part = self._cover(p)
        return base / ((1 + COVERAGE_ALPHA * self._subj[subj] if subj else 1)
                       * (1 + COVERAGE_BETA * self._part[part]))

    def __iter__(self):
        while self._heap:
            k, neg, i, p = heapq.heappop(self._heap)
            cur = -self._current(p)
            if self._cover is not None and cur > neg + 1e-12 and self._heap and \
                    (k, cur, i) > self._heap[0][:3]:
                heapq.heappush(self._heap, (k, cur, i, p))
                continue
            yield p

    def chosen(self, p) -> None:
        if self._cover is not None:
            subj, part = self._cover(p)
            if subj:
                self._subj[subj] += 1
            self._part[part] += 1


def _split_sentences(text: str) -> List[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    return [p.strip() for p in parts if p and p.strip()]


class DSPMEngine:
    """Selects and renders active patches within ``budget`` tokens."""

    def __init__(self, budget: int = 400, *, token_counter: Optional[TokenCounter] = None,
                 embedder: Optional[Embedder] = None, lineage: bool = True,
                 on_budget_too_small: str = "raise", recency_half_life: float = 8.0,
                 allow_compact: bool = True, assistant_rank: str = "weighted", order: str = "type",
                 layout: str = "lines", coverage: bool = True, dedupe: bool = True,
                 template_keep: Optional[int] = None, show_time: bool = False):
        if on_budget_too_small not in POLICIES:
            raise ValueError(f"on_budget_too_small must be one of {POLICIES}, got {on_budget_too_small!r}")
        if assistant_rank not in ASSISTANT_RANKS:
            raise ValueError(f"assistant_rank must be one of {ASSISTANT_RANKS}, got {assistant_rank!r}")
        if order not in ORDERS:
            raise ValueError(f"order must be one of {ORDERS}, got {order!r}")
        if layout not in LAYOUTS:
            raise ValueError(f"layout must be one of {LAYOUTS}, got {layout!r}")
        self.assistant_rank = assistant_rank
        self.order = order
        self.layout = layout
        self.coverage = bool(coverage)
        self.dedupe = bool(dedupe)
        self.template_keep = None if template_keep is None else max(1, int(template_keep))
        self.show_time = bool(show_time)       # "(time)" of the turn an item came from, counted in the budget
        self.budget = budget
        self.lineage = lineage
        self.on_budget_too_small = on_budget_too_small
        self.recency_half_life = float(recency_half_life)
        self.allow_compact = allow_compact
        self._count = CachedCounter(token_counter)
        self._scorer = RelevanceScorer(embedder)
        self.last_result: Optional[ContextResult] = None

    # ------------------------------------------------------------------ utils
    def count_tokens(self, text: str) -> int:
        return self._count(text)

    def _budget(self) -> int:
        b = self.budget
        if isinstance(b, bool) or not isinstance(b, (int, float)) or int(b) < 1:
            raise ValueError(f"budget must be a positive integer, got {b!r}")
        return int(b)

    def _sep(self) -> int:
        return max(1, self._count("\n"))

    @staticmethod
    def _from_assistant(p: SemanticPatch) -> bool:
        return (p.speaker or "").strip().lower() == "assistant"

    def is_guaranteed(self, p: SemanticPatch) -> bool:
        """Whether the budget must hold ``p`` (a constraint/decision; with ``assistant_rank`` other than
        ``legacy``, only one the assistant did not say)."""
        if not p.is_critical:
            return False
        return self.assistant_rank == "legacy" or not self._from_assistant(p)

    def score(self, patches: List[SemanticPatch], query: str, turn_index: int) -> None:
        """Set ``utility`` on each patch: relevance, recency, type prior, dependants.

        Without a query and with ``coverage``, recency is weaker: its half-life is at least half
        the span of the conversation."""
        has_query = bool(query and query.strip())
        docs = [p.payload for p in patches]
        rel = self._scorer.scores(query, docs) if has_query else [0.0] * len(patches)
        ids = {p.patch_id for p in patches}
        indeg = Counter(d for p in patches for d in p.dependencies if d in ids)
        hl = self.recency_half_life
        if not has_query and self.coverage and hl > 0 and patches:
            span = turn_index - min(p.turn_index for p in patches)
            hl = max(hl, span / 2.0)
        for p, r in zip(patches, rel):
            age = max(turn_index - p.turn_index, 0)
            recency = 0.5 ** (age / hl) if hl > 0 else 1.0
            deps = min(indeg.get(p.patch_id, 0), 3) / 3.0
            p.utility = (W_RELEVANCE * r + W_RECENCY * recency
                         + W_TYPE * TYPE_PRIOR[p.patch_type] + W_DEPS * deps)
            if self.assistant_rank == "weighted" and self._from_assistant(p):
                p.utility *= ASSISTANT_WEIGHT

    # -------------------------------------------------------------- rendering
    def _text(self, p: SemanticPatch, form: str = "full", lineage: bool = False) -> str:
        when = str(p.meta.get("time") or "").strip() if self.show_time else ""
        if self.layout == "grouped":
            # code and formulas stay exact: their subject goes in the line header, never cut from the text
            text = p.member_text(form, lineage, names=[] if p.patch_type in _UNGROUPED else None)
            return f"({when}) {text}" if when else text
        text = p.render(form, lineage)
        return text.replace("] ", f"] ({when}) ", 1) if when else text

    def _states(self, p: SemanticPatch) -> List[_State]:
        """Renderings of a critical patch from richest to smallest (strictly cheaper)."""
        has_lineage = self.lineage and bool(p.meta.get("was"))
        compact_ok = self.allow_compact and p.compact_form() is not None
        candidates = []
        if has_lineage:
            candidates.append(("full", True))
        candidates.append(("full", False))
        if compact_ok:
            if has_lineage:
                candidates.append(("compact", True))
            candidates.append(("compact", False))
        states: List[_State] = []
        for form, lineage in candidates:
            text = self._text(p, form, lineage)
            tokens = self._count(text)
            if not states or tokens < states[-1][3]:
                states.append((form, lineage, text, tokens))
        return states

    @staticmethod
    def _group_headers(patches: Iterable[SemanticPatch]) -> Dict[tuple, str]:
        """Line header of each (type, subject) group: its most frequent spelling, preferring one with
        a parenthesis ("Mr. Nowak (Edward)"), whose extra name members lose when the subject is cut."""
        forms: Dict[tuple, Counter] = {}
        single: Dict[tuple, str] = {}
        for p in patches:
            k = entity_key(p.entity)
            if not k:
                continue
            name = p.entity.replace("_", " ").strip()
            if p.patch_type in _UNGROUPED:
                single[(p.patch_type, "#" + p.patch_id)] = name
            else:
                forms.setdefault((p.patch_type, k), Counter())[name] += 1
        headers = {g: max(c.items(), key=lambda kv: ("(" in kv[0], kv[1], len(kv[0])))[0] for g, c in forms.items()}
        headers.update(single)
        return headers

    @staticmethod
    def _gkey(p: SemanticPatch, headers: Dict[tuple, str]) -> tuple:
        g = (p.patch_type, entity_key(p.entity)) if p.patch_type not in _UNGROUPED else None
        return g if g in headers else (p.patch_type, "#" + p.patch_id)

    @staticmethod
    def _group_lines(header: Optional[str], members: List[Tuple[SemanticPatch, str]]) -> List[str]:
        """Lines of one group: "- header: a; b; (Agent) c", at most GROUP_CHUNK items a line.
        "(name)" marks a change of speaker inside the line; the user needs no mark until then."""
        size = GROUP_CHUNK if header else 1      # an item without a subject gets its own line
        lines = []
        for start in range(0, len(members), size):
            parts, prev = [], None
            for p, text in members[start:start + size]:
                spk = p.speaker if p.speaker and p.speaker.lower() != "user" else None
                parts.append(text if spk == prev else f"({spk or 'user'}) {text}")
                prev = spk
            body = "; ".join(parts)
            lines.append(f"- {header}: {body}" if header else f"- {body}")
        return lines

    def _render_grouped(self, items: List[ContextItem], headers: Dict[tuple, str], okey) -> List[str]:
        by_type: Dict[str, Dict[tuple, List[ContextItem]]] = {}
        for it in items:
            by_type.setdefault(it.patch.patch_type, {}).setdefault(self._gkey(it.patch, headers), []).append(it)
        lines: List[str] = []
        for t in PATCH_TYPES:
            groups = by_type.get(t)
            if not groups:
                continue
            lines.append(SECTION_TITLES[t])
            for g, its in sorted(groups.items(), key=lambda kv: min(okey(i.patch) for i in kv[1])):
                its.sort(key=lambda i: okey(i.patch))
                lines.extend(self._group_lines(headers.get(g), [(i.patch, i.text) for i in its]))
        return lines

    @staticmethod
    def _note(k: int, budget: int, required: int) -> str:
        return f"[!] {k} more constraint/decision item(s) omitted (need {required} tokens)"

    def _accounting(self, headers: Optional[Dict[tuple, str]], okey):
        if self.layout == "grouped":
            return _GroupCost(self, headers or {}, okey, self._sep())
        return _LineCost(self._sep())

    def required_budget(self, patches: Iterable[SemanticPatch]) -> int:
        """Smallest budget that renders every active constraint/decision intact."""
        patches = [p for p in patches if p.status == "active"]
        crit = [p for p in patches if self.is_guaranteed(p)]
        if not crit:
            return 1
        if self.layout == "lines":
            return sum(self._states(p)[-1][3] for p in crit) + self._sep() * (len(crit) - 1)
        acct = self._accounting(self._group_headers(patches), lambda p: (p.turn_index, p.patch_id))
        for p in crit:
            st = self._states(p)[-1]
            acct.add(p, st[2], st[3])
        return max(1, acct.total - self._sep())

    @staticmethod
    def min_budget_for_crr(n_criticals: int) -> int:
        """Rough static estimate (12 tokens per critical).  Prefer :meth:`required_budget`."""
        return max(1, 12 * int(n_criticals))

    # ------------------------------------------------------------------ main
    def select(self, patches: Iterable[SemanticPatch], query: str = "",
               turn_index: Optional[int] = None) -> ContextResult:
        budget = self._budget()
        active = [p for p in patches if p.status == "active"]
        if turn_index is None:
            turn_index = max((p.turn_index for p in active), default=0)
        if not active:
            res = ContextResult("", [], 0, budget, mode="empty", layout=self.layout)
            self.last_result = res
            return res

        self.score(active, query, turn_index)
        seq = {id(p): i for i, p in enumerate(active)}
        grouped = self.layout == "grouped"
        headers = self._group_headers(active) if grouped else {}

        def order_key(p: SemanticPatch):
            if self.order == "stable":
                return (0 if self.is_guaranteed(p) else 1, p.turn_index, seq[id(p)])
            return (TYPE_ORDER[p.patch_type], p.turn_index, seq[id(p)])

        def member_key(p: SemanticPatch):          # order inside a grouped line
            return (p.turn_index, seq[id(p)])

        cover = None
        if self.coverage and not (query and query.strip()):
            first = min(p.turn_index for p in active)
            span = max(turn_index - first, 1)

            def cover(p: SemanticPatch):
                part = min(COVERAGE_PARTS - 1, (p.turn_index - first) * COVERAGE_PARTS // (span + 1))
                return entity_key(p.entity), part

        crit = [p for p in active if self.is_guaranteed(p)]
        others = [p for p in active if not self.is_guaranteed(p)]
        assistant_last = self.assistant_rank == "after_user"
        sep = self._sep()
        states: Dict[int, List[_State]] = {id(p): self._states(p) for p in crit}
        level: Dict[int, int] = {id(p): 0 for p in crit}

        def account(group: List[SemanticPatch]):
            acct = self._accounting(headers, member_key)
            for p in group:
                st = states[id(p)][level[id(p)]]
                acct.add(p, st[2], st[3])
            return acct

        def set_level(acct, p: SemanticPatch, j: int) -> int:
            level[id(p)] = j
            st = states[id(p)][j]
            return acct.change(p, st[2], st[3])

        kept = list(crit)
        omitted: List[SemanticPatch] = []
        mode = "full"
        expanded_from: Optional[int] = None
        original_budget = budget
        required = 0
        acct = account(kept)
        total = acct.total - (sep if kept else 0) if grouped else acct.total

        if crit and total > budget:
            low_first = sorted(crit, key=lambda p: (p.utility, p.turn_index))
            for p in low_first:                               # stage A: drop lineage
                st, i = states[id(p)], level[id(p)]
                if st[i][1]:
                    j = next((k for k in range(i + 1, len(st)) if not st[k][1]), i)
                    total += set_level(acct, p, j)
                    if total <= budget:
                        break
            if total > budget:                                # stage B: compact forms
                for p in low_first:
                    st, i = states[id(p)], level[id(p)]
                    j = len(st) - 1
                    if j > i:
                        total += set_level(acct, p, j)
                        mode = "compact"
                        if total <= budget:
                            break
            if total > budget:
                for p in crit:
                    level[id(p)] = len(states[id(p)]) - 1
                acct = account(crit)
                required = acct.total - (sep if grouped else 0)
                policy = self.on_budget_too_small
                if policy == "raise":
                    raise BudgetTooSmallError(
                        f"Budget {budget} cannot hold the {len(crit)} active constraints/decisions "
                        f"intact; at least {required} tokens are needed.  Increase the budget or use "
                        f"on_budget_too_small='expand' or 'prioritize'.",
                        required=required, budget=budget, n_criticals=len(crit))
                if policy == "expand":
                    logger.warning("dspm: budget %d too small for %d constraints/decisions; expanded to %d",
                                   budget, len(crit), required)
                    expanded_from = budget
                    budget = required          # this call only; the configured budget is unchanged
                    total = required
                    mode = "compact"
                else:                                         # prioritize
                    mode = "prioritized"
                    queue = _Queue(crit, key=lambda p: (0,), cover=cover,
                                   score=lambda p: p.utility + 1e-9 * (p.turn_index + seq[id(p)] / 1e6))
                    note_cost = self._count(self._note(len(crit), budget, required)) + sep
                    acct = self._accounting(headers, member_key)
                    chosen_ids, used_c, reserve = set(), 0, 0
                    for p in queue:
                        if len(chosen_ids) == 1 and not reserve and used_c + note_cost <= budget:
                            reserve = note_cost   # the omission note outranks all but the top item
                        st = states[id(p)][-1]
                        c = acct.cost(p, st[2], st[3])
                        if used_c + c + reserve <= budget:
                            acct.add(p, st[2], st[3])
                            chosen_ids.add(id(p))
                            used_c += c
                            queue.chosen(p)
                    kept = [p for p in crit if id(p) in chosen_ids]
                    omitted = [p for p in crit if id(p) not in chosen_ids]
                    total = acct.total

        used = total
        want_note = bool(omitted)
        if want_note:
            note_cost = self._count(self._note(len(omitted), original_budget, required)) + (sep if kept else 0)
            if used + note_cost <= budget:
                used += note_cost
            else:
                want_note = False

        # optional items: dependencies of rendered criticals first, then score per token
        needed = {d for p in kept for d in p.dependencies}
        text_of: Dict[int, Tuple[str, int]] = {}
        for p in others:
            t = self._text(p, "full")
            text_of[id(p)] = (t, self._count(t))
        sigs = [_signature(p.payload) for p in kept] if self.dedupe else []
        queue = _Queue(others, cover=cover,
                       key=lambda p: (p.patch_id not in needed, assistant_last and self._from_assistant(p)),
                       score=lambda p: (p.utility / max(text_of[id(p)][1], 1)
                                        + 1e-9 * p.utility + 1e-12 * p.turn_index))
        if cover is not None:
            for p in kept:
                queue.chosen(p)
        chosen_others: List[ContextItem] = []
        skipped = duplicates = 0
        templates: Counter = Counter()
        for p in queue:
            text, tok = text_of[id(p)]
            if self.dedupe:
                sig = _signature(p.payload)
                if any(_covered_by(sig, s) for s in sigs):
                    duplicates += 1
                    continue
                tpl = _template(p) if self.template_keep else None
                if tpl is not None and templates[tpl] >= self.template_keep:
                    duplicates += 1
                    continue
            c = acct.cost(p, text, tok)
            if used + c <= budget:
                acct.add(p, text, tok)
                chosen_others.append(ContextItem(p, "full", False, text, tok))
                used += c
                queue.chosen(p)
                if self.dedupe:
                    sigs.append(sig)
                    if tpl is not None:
                        templates[tpl] += 1
            else:
                skipped += 1

        # "(was X)" on revised non-critical items, only with budget left over, in fill order:
        # the marker never displaces an item (the final check below removes markers first)
        plain_of: Dict[int, ContextItem] = {}
        if self.lineage:
            for i, it in enumerate(chosen_others):
                if not it.patch.meta.get("was"):
                    continue
                text = self._text(it.patch, "full", True)
                tok = self._count(text)
                before = acct.total
                d = acct.change(it.patch, text, tok)
                if used + d <= budget:
                    used += d
                    chosen_others[i] = ContextItem(it.patch, "full", True, text, tok)
                    plain_of[id(chosen_others[i])] = it
                else:
                    acct.change(it.patch, it.text, it.tokens)
                    acct.total = before

        items = [ContextItem(p, *states[id(p)][level[id(p)]]) for p in kept] + chosen_others
        items.sort(key=lambda it: order_key(it.patch))

        def assemble() -> str:
            lines = self._render_grouped(items, headers, member_key) if grouped else [it.text for it in items]
            if want_note and omitted:
                lines.append(self._note(len(omitted), original_budget, required))
            return "\n".join(lines)

        text = assemble()
        tokens = self._count(text)
        while tokens > budget:       # exact final check against the joined string
            removable = [it for it in items if not self.is_guaranteed(it.patch)]
            marked = [it for it in items if id(it) in plain_of]
            if marked:
                victim = min(marked, key=lambda it: it.patch.utility)
                items[items.index(victim)] = plain_of.pop(id(victim))
            elif removable:
                victim = min(removable, key=lambda it: it.patch.utility)
                items.remove(victim)
                skipped += 1
            elif want_note:
                want_note = False
            elif self.on_budget_too_small == "prioritize" and items:
                victim = min(items, key=lambda it: it.patch.utility)
                items.remove(victim)
                omitted.append(victim.patch)
                mode = "prioritized"
            elif self.on_budget_too_small == "expand":
                expanded_from = expanded_from if expanded_from is not None else original_budget
                budget = tokens
                mode = "compact"
                break
            else:
                raise BudgetTooSmallError(
                    f"Budget {budget} cannot hold the active constraints/decisions intact "
                    f"({tokens} tokens needed).", required=tokens, budget=budget,
                    n_criticals=len(crit))
            text = assemble()
            tokens = self._count(text)

        res = ContextResult(text=text, items=items, tokens=tokens, budget=budget,
                            omitted_criticals=omitted, skipped_noncriticals=skipped, mode=mode,
                            expanded_from=expanded_from, active_criticals=len(crit),
                            guaranteed_ids=frozenset(p.patch_id for p in crit),
                            skipped_duplicates=duplicates, layout=self.layout)
        self.last_result = res
        return res

    # ------------------------------------------------------------ compat API
    def compress(self, patches: Iterable[SemanticPatch], query: str = "",
                 turn_index: Optional[int] = None):
        """dspm <= 0.6 API: returns ``(selected_patches, diagnostics)``."""
        res = self.select(patches, query, turn_index)
        diag = {
            "mode": res.mode,
            "dense_mode": {"full": "off", "empty": "off"}.get(res.mode, res.mode),
            "context_tokens": res.tokens, "budget": res.budget, "n_selected": len(res.items),
            "critical_rendered": res.critical_rendered, "active_criticals": res.active_criticals,
            "critical_coverage": res.critical_coverage,
            "omitted_criticals": [p.patch_id for p in res.omitted_criticals],
            "skipped_noncriticals": res.skipped_noncriticals,
            "expanded_from": res.expanded_from, "context": res.text,
        }
        return res.selected, diag

    def build_context(self, selected: Optional[Iterable[SemanticPatch]] = None) -> str:
        """Render ``selected`` (defaults to the last selection, exactly as chosen)."""
        last = self.last_result
        if selected is None:
            return last.text if last else ""
        selected = list(selected)
        if last is not None and [id(p) for p in selected] == [id(it.patch) for it in last.items]:
            return last.text
        ordered = sorted(selected, key=lambda p: (TYPE_ORDER[p.patch_type], p.turn_index))
        return "\n".join(p.render("full") for p in ordered)

    def reset_ema(self) -> None:
        """Kept for dspm <= 0.6 compatibility (no adaptive state any more)."""
        return None

    # ------------------------------------------------------ passage utility
    def compress_passage(self, full_text: str, target_tokens: int, query: str = "") -> str:
        """Extractive compression of a passage to at most ``target_tokens`` (no LLM call).

        Keeps whole sentences in original order, preferring query-relevant ones
        and ones carrying numbers, names or negations.
        """
        if isinstance(target_tokens, bool) or int(target_tokens) < 1:
            raise ValueError("target_tokens must be a positive integer")
        target = int(target_tokens)
        text = (full_text or "").strip()
        if not text:
            return ""
        if self._count(text) <= target:
            return text
        sents = _split_sentences(text)
        rel = self._scorer.scores(query, sents) if query.strip() else [0.0] * len(sents)
        n = len(sents)
        scored = []
        for i, s in enumerate(sents):
            salience = (0.5 * rel[i] + 0.2 * bool(re.search(r"\d", s))
                        + 0.1 * min(len(re.findall(r"\b[A-Z][A-Za-z0-9]+", s)), 3) / 3
                        + 0.1 * has_negation(s) + 0.1 * (i == 0 or i == n - 1))
            tok = self._count(s)
            scored.append((salience / max(tok, 1) ** 0.5, i, tok))
        chosen: List[int] = []
        used = 0
        for _, i, tok in sorted(scored, reverse=True):
            c = tok + (1 if chosen else 0)
            if used + c <= target:
                chosen.append(i)
                used += c
        rank = {i: r for r, (_, i, _) in enumerate(sorted(scored, reverse=True))}
        out = " ".join(sents[i] for i in sorted(chosen))
        while chosen and self._count(out) > target:
            chosen.remove(max(chosen, key=lambda i: rank[i]))
            out = " ".join(sents[i] for i in sorted(chosen))
        if not chosen:
            words_out: List[str] = []
            for w in sents[0].split():
                if self._count(" ".join(words_out + [w])) > target:
                    break
                words_out.append(w)
            out = " ".join(words_out)
        return out
