"""Language-agnostic text helpers shared by patch, merge, relevance and the engine."""
from __future__ import annotations

import re
import unicodedata
from typing import FrozenSet, List

_JOINERS = frozenset(".-:/%")   # kept inside tokens: 18:00, 0.5%, pci-dss, 2026-12-16

STOPWORDS = frozenset("""
a an the and or but if then else of in on at by for with from to into onto over under about as
is are was were be been being am do does did done doing have has had having will would shall
should can could may might must need needs needed it its this that these those there here their
them they we you your yours our ours my mine me i he him his she her hers so too very just also
please ok okay let lets what which who whom whose when where why how all any both each few more
most other some such only own same than s t ll ve re d m via per after before within until till
during between each every up
""".split())

NEGATIONS = frozenset("""
not no never without cannot nor none neither don doesn didn won wouldn shouldn mustn isn aren
wasn weren couldn hasn haven hadn forbidden prohibited avoid ban banned disallow disallowed
""".split())

REVISION_MARKERS = frozenset("""
change changed changes changing update updated updates updating revise revised revision now new
instead actually move moved moving set reset increase increased raise raised reduce reduced lower
lowered bump bumped extend extended shorten shortened switch switched replace replaced make made
final finally correction corrected adjust adjusted modify modified rather going go keep current
cancel cancelled canceled cancelling drop dropped scrap scrapped revert reverted longer anymore
""".split())

_MONTHS = """january february march april may june july august september october november december
jan feb mar apr jun jul aug sep sept oct nov dec""".split()
_WEEKDAYS = """monday tuesday wednesday thursday friday saturday sunday mon tue tues wed thu thur
thurs fri sat sun weekday weekdays weekend weekends""".split()
_UNITS = """ms msec millisecond milliseconds s sec secs second seconds min mins minute minutes h hr hrs
hour hours day days week weeks month months year years kb mb gb tb pb kib mib gib tib bytes byte
percent pct usd eur gbp inr jpy cny dollar dollars euro euros pound pounds rupee rupees cents cent
kg kgs kilo kilos kilogram kilograms g gram grams mg mcg ug ml l liter liters litre litres km m cm mm
mi mile miles ft feet inch inches lb lbs req reqs request requests rpm rps qps tpm tpd x times
am pm utc gmt ist pst pdt est edt cet cest bst jst aest""".split()
_TIME_WORDS = """today tomorrow yesterday tonight morning afternoon evening night noon midnight daily
weekly monthly yearly annually hourly asap eod eow""".split()
_BOOLEAN = """true false yes on off enabled disabled enable disable allowed required optional
mandatory""".split()

VALUE_WORDS = frozenset(_MONTHS + _WEEKDAYS + _UNITS + _TIME_WORDS + _BOOLEAN)
UNIT_SUFFIXES = frozenset("""ms s sec m min h hr d w y k kb mb gb tb x am pm st nd rd th usd eur gbp
inr kg g mg mcg ml l km cm mm rpm rps qps""".split())

# Nouns whose following number is an identifier ("phase 2", "room 101"), not a value.
ID_NOUNS = frozenset("""phase step stage version v room case ticket issue order floor level tier
item part chapter section page sprint team group batch round gate terminal platform line lot unit
zone region node cluster server pr bug task project patient bed ward account invoice table
article clause option plan module service shard replica pool""".split())

_NUM_RE = re.compile(r"^[+\-]?\d+(?:[.,:/\-]\d+)*(%|[a-zµ°]{1,5})?$")
_BARE_INT_RE = re.compile(r"^\d+$")

NEGATION_RE = re.compile(
    r"\b(?:not|no|never|without|cannot|nor|none|neither|forbidden|prohibited|avoid|banned?|"
    r"disallow(?:ed)?)\b|\b\w+n['’]t\b",
    re.IGNORECASE,
)


def normalize_text(value) -> str:
    """Collapse whitespace; ``None`` becomes ``""``."""
    if value is None:
        return ""
    return " ".join(str(value).split())


def words(text: str) -> List[str]:
    """Lower-cased tokens.

    Letters, digits and combining marks stay together (Devanagari and other
    scripts are not split at vowel signs); ``. - : / %`` are kept *inside*
    tokens so ``18:00``, ``0.5%`` and ``pci-dss`` survive.
    """
    out: List[str] = []
    cur: List[str] = []
    for ch in unicodedata.normalize("NFKC", text or "").lower():
        if unicodedata.category(ch)[0] in "LNM" or ch in _JOINERS:
            cur.append(ch)
        elif cur:
            out.append("".join(cur))
            cur = []
    if cur:
        out.append("".join(cur))
    result = []
    for w in out:
        w = w.strip(".-:/")
        if w:
            result.append(w)
    return result


def stem(w: str) -> str:
    """Tiny plural stemmer (enough to match 'refunds' with 'refund')."""
    if not w.isalpha() or len(w) <= 3:
        return w
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def is_value_token(w: str) -> bool:
    """Numbers, numbers with units, dates/weekdays, units and booleans."""
    if w in VALUE_WORDS:
        return True
    m = _NUM_RE.match(w)
    if not m:
        return False
    suffix = m.group(1)
    return suffix is None or suffix == "%" or suffix in UNIT_SUFFIXES


def subject_tokens(text: str) -> FrozenSet[str]:
    """What a statement is *about*: content words minus values, negations and revision words.

    Two critical statements with identical subject sets (of size >= 2) but
    different values are treated as versions of the same fact.  To stay on the
    safe side (never hide a rule that still holds), a number is treated as an
    *identifier*, not a value, when it follows an identifier noun ("phase 2",
    "room 101") or is a bare integer right after a content word without a unit
    after it ("rule 5", "turn 3", "port 8080").  Numbers with units, after verbs
    or prepositions ("is 30", "to 25 MB", "after 15 minutes") stay values.
    """
    ws = words(text)
    out = set()
    prev: str = ""
    prev_content = False
    for i, w in enumerate(ws):
        nxt = ws[i + 1] if i + 1 < len(ws) else ""
        if prev and _NUM_RE.match(w) and not w.endswith("%") and (
                prev in ID_NOUNS
                or (prev_content and _BARE_INT_RE.match(w) and not is_value_token(nxt))):
            out.discard(stem(prev))
            out.add(f"{prev}#{w}")
            prev, prev_content = w, False
            continue
        content = not (w in STOPWORDS or w in REVISION_MARKERS or w in NEGATIONS or is_value_token(w))
        if content:
            out.add(stem(w))
        prev, prev_content = w, content
    return frozenset(out)


def content_terms(text: str) -> List[str]:
    """Terms used for lexical relevance (stopwords removed, light stemming)."""
    return [stem(w) for w in words(text) if w not in STOPWORDS]


def has_negation(text: str) -> bool:
    return bool(NEGATION_RE.search(text or ""))


_NUM_UNIT_RE = re.compile(r"(\d+(?:[.,]\d+)?)\s*(%|[^\W\d_]+)", re.UNICODE)


def units_preserved(source: str, candidate: str) -> bool:
    """Every number that appears in ``candidate`` keeps the unit it had in ``source``."""
    cand_low = candidate.lower()
    cand_numbers = set(re.findall(r"\d+(?:[.,]\d+)?", candidate))
    for num, unit in _NUM_UNIT_RE.findall(source):
        if num in cand_numbers:
            unit_low = unit.lower()
            if unit_low in STOPWORDS:          # "30 to", "5 and" are not units
                continue
            if unit_low not in cand_low:
                return False
    return True


# --------------------------------------------------------------------------- secrets
REDACTED = "[redacted secret]"

# Credentials that must not be sent to an extraction model or kept in a memory: provider API keys,
# access tokens, private keys, and long random values assigned to names like API_KEY or PASSWORD.
_SECRET_RE = re.compile(
    r"(?P<pem>-----BEGIN [A-Z0-9 ]{0,40}PRIVATE KEY-----(?:\s+[A-Za-z0-9+/=]{4,})*"
    r"(?:\s*-----END [A-Z0-9 ]{0,40}PRIVATE KEY-----)?)"
    r"|(?P<jwt>\beyJ[A-Za-z0-9_\-]{8,}\.eyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,})"
    r"|(?P<pre>\b(?:gsk_|sk-(?:ant-|or-|proj-|svcacct-|admin-)?|[sr]k_(?:live|test)_|hf_|gh[pousr]_|"
    r"github_pat_|glpat-|xox[abposr]-|AIza))(?P<tail>[A-Za-z0-9_\-]{16,})"
    r"|(?P<aws>\b(?:AKIA|ASIA)[0-9A-Z]{16}\b)"
    r"|(?P<lead>(?i:\bbearer\s+|\b[a-z0-9_]*(?:api_?key|secret|token|password|passwd)[a-z0-9_]*"
    r"[\"']?\s*[:=]\s*[\"']?))(?P<value>[A-Za-z0-9_\-+/=.~]{16,})"
)


def _looks_random(s: str) -> bool:
    """A digit and a letter, or 30+ characters of mixed case: keys are, hyphenated words are not."""
    digit = any(c.isdigit() for c in s)
    upper = any(c.isupper() for c in s)
    lower = any(c.islower() for c in s)
    return (digit and (upper or lower)) or (upper and lower and len(s) >= 30)


def _redact_match(m: "re.Match[str]") -> str:
    if m.group("pem") or m.group("jwt"):
        return REDACTED
    if m.group("pre"):
        return REDACTED if _looks_random(m.group("tail")) else m.group(0)
    if m.group("aws"):
        return REDACTED if _looks_random(m.group("aws")) else m.group(0)
    value = m.group("value")
    return m.group("lead") + REDACTED if _looks_random(value) else m.group(0)


def redact_secrets(text: str) -> str:
    """``text`` with API keys, access tokens and private keys replaced by ``[redacted secret]``.

    Covers the common key formats (Groq, OpenAI, Anthropic, OpenRouter, GitHub, GitLab, AWS access
    key ids, Google, Slack, Stripe, Hugging Face), JWTs, PEM private keys, ``Bearer`` tokens and
    long random values assigned to names such as ``API_KEY``, ``SECRET``, ``TOKEN`` or ``PASSWORD``.
    It is a filter for accidents, not a guarantee: a short password in plain prose is not found.
    """
    if not text:
        return text
    return _SECRET_RE.sub(_redact_match, text)
