# dspm/extractor.py - Patch extraction + memory merge (v0.6.3)
import re
import json
import time
import logging
from typing import List

from .patch  import SemanticPatch
from .engine import PATCH_TYPES
from .client import FatalBackendError


class ExtractionError(RuntimeError):
    """Raised when all extraction attempts fail. Caller must know the turn was dropped."""
    pass

EXTRACTION_TEMPERATURE  = 0.0
MAX_EXTRACTION_TOKENS   = 4000  # v0.6.4: was 2000; reasoning models burn tokens on thinking
API_SLEEP_BETWEEN_CALLS = 0  # v0.2.3: was 2s, now 0 by default
EXTRACT_DEBUG           = False
REVISION_OVERLAP = 0.40

EXTRACTION_SYSTEM_PROMPT = """You are a precision semantic extraction engine for long-context LLM memory management.
Extract load-bearing semantic units from the turn as a JSON array (max 15 items).

Each object MUST have exactly these keys:
"type" : one of [constraint, decision, slot, code, equation, entity, structure]
"payload" : 8-20 word note. ALWAYS include every number, version, threshold, percentage, unit and named tool VERBATIM.
"dependencies" : list of patch_ids this patch logically depends on (can be empty)
"patch_id" : unique string "p{turn}_{index}" using the CURRENT TURN INDEX given below

TWO-TIER EXTRACTION RULES:

TIER 1 - CRITICAL (protected by CRR guarantee, never dropped by compression):
- constraint : a hard requirement, limit, threshold, safety rule, medical fact,
               care instruction, scheduled event, or compliance requirement.
               Max 3 per turn — extract ALL that are load-bearing, not just the "best" one.
               Examples: "weight gain 1.7kg in 4 days", "max fee 0.5%", "JWT expires 15min",
               "echocardiogram scheduled Wednesday 10:30", "patient skipped evening pills Wednesday".
- decision   : a choice, revision, action item, care decision, medication change,
               or scheduling decision made during this turn.
               Max 3 per turn — extract ALL that are load-bearing.
               If a turn REVISES an earlier value, extract ONLY the NEW value, never the old.
               Examples: "move diuretic to morning", "nurse to call today",
               "postpone cataract surgery until fluid levels stabilize".

TIER 2 - NON-CRITICAL (extract ALL that apply):
- slot       : slot-value pairs from user requests. Format: "service.slot = value"
               Extract EVERY slot-value pair the user mentions, even if there are many.
- code       : technology stack, libraries, APIs, implementation choices
- equation   : formulas, thresholds, numerical specs (keep every operand and unit)
- entity     : named systems, tools, organisations, acronyms, named people
- structure  : schemas, data formats, workflow steps, architectural patterns

IMPORTANT: Do NOT cap constraints+decisions at an arbitrary total. The compression
engine handles deduplication and budget management automatically. Your job is to
extract every load-bearing fact; the engine decides what fits in the budget.

SLOT EXTRACTION EXAMPLES:

Restaurant slots:
  "I want chinese food in the centre" -> [SLOT] restaurant.food = chinese, [SLOT] restaurant.area = centre

Attraction slots — ALWAYS extract the type and area:
  "I'm looking for a museum in the centre" -> [SLOT] attraction.type = museum, [SLOT] attraction.area = centre
  "Are there any boat rides?" -> [SLOT] attraction.type = boat
  "I want to visit a college" -> [SLOT] attraction.type = college
  "Multiple sports in the south" -> [SLOT] attraction.type = multiple sports, [SLOT] attraction.area = south

Hotel slots:
  "I need a 4-star hotel in the east" -> [SLOT] hotel.stars = 4, [SLOT] hotel.area = east

Train slots:
  "Train to Cambridge arriving by 21:15" -> [SLOT] train.destination = cambridge, [SLOT] train.arriveBy = 21:15

Taxi slots:
  "Taxi from Ashley Hotel to Dojo Noodle Bar" -> [SLOT] taxi.departure = ashley hotel, [SLOT] taxi.destination = dojo noodle bar

MULTI-PARTY DIALOGUES (3+ speakers):
When a turn involves multiple speakers (e.g., Agent, Caregiver, Patient in healthcare;
Doctor, Nurse, Patient in clinical settings; or any 3+ party conversation):
  1. Prefix each payload with the speaker's name when they state or report a fact:
     "Julia: weight gain flagged 1.7kg in 4 days"
     "Marta: cataract surgery postponed to the 24th"
     "Edward: skipped evening pills Wednesday due to fatigue"
  2. Attribute caregiver-reported patient facts to the CAREGIVER (they observed it):
     "Julia: Edward gained 1.7kg, now 85.1kg, deep sock marks on ankles"
     NOT "Edward: gained 1.7kg" (he didn't report it himself)
  3. Extract constraints and decisions from ALL speakers, not just "the user":
     A caregiver reporting a symptom = a constraint.
     An agent proposing a medication change = a decision.
     A patient refusing a treatment = a decision.
  4. Keep speaker names VERBATIM so every fact stays attributable in group conversations.
  5. For two-party dialogues (user/assistant), the speaker prefix is NOT needed.

CONSTRAINT vs DECISION vs SLOT — classification guide:
  - constraint = a FACT, RULE, LIMIT, or THRESHOLD that exists (not a choice):
    "weight gain 1.7kg in 4 days" (medical fact)
    "max fee 0.5%" (business rule)
    "echocardiogram at 10:30 Wednesday" (scheduled event)
    "blood sugar 9.1 on Friday" (measurement)
  - decision = a CHOICE, ACTION, or REVISION made during the conversation:
    "move diuretic to morning" (medication change)
    "nurse to call today about fluid retention" (action item)
    "postpone surgery until fluid stabilizes" (care decision)
  - slot = a user REQUEST for a specific service value:
    "I want a hotel in the east" -> [SLOT] hotel.area = east
    (If the user is REQUESTING, it's a slot. If they're STATING a fact, it's a constraint.)

OUTPUT FORMAT: raw JSON array only. No markdown fences, no reasoning, no commentary.
If nothing is extractable, return []."""

JSON_REMINDER = (
    "\n\nREMINDER: your previous reply was not a bare JSON array. "
    "Respond NOW with ONLY the JSON array - no fences, no prose, no thinking out loud."
)

logger = logging.getLogger(__name__)


# -- JSON parsing helpers --
def _strip_reasoning(text: str) -> str:
    """v0.6.4: strip reasoning-model artifacts before JSON parsing.

    Reasoning models (gpt-oss-20b, qwen3, deepseek-r1) often emit:
      <think>...</think>   <reasoning>...</reasoning>   <analysis>...</analysis>
      ⁠ reasoning blocks, leading prose ("Let me extract..."), and trailing
      commentary after the JSON array. This strips all of that so the JSON
      parser sees a clean array.
    """
    # Drop known reasoning tags (case-insensitive, DOTALL)
    for tag in ("think", "reasoning", "analysis", "reflection", "thought"):
        text = re.sub(rf"<{tag}\b[^>]*>.*?</{tag}>", "", text,
                      flags=re.IGNORECASE | re.DOTALL)
        # Also drop unclosed opening tag to end-of-line (model cut off)
        text = re.sub(rf"<{tag}\b[^>]*>.*", "", text,
                      flags=re.IGNORECASE | re.DOTALL)
    # Drop antml:blocks / ⁠ content (Anthropic / Gemini style)
    text = re.sub(r"⁠.*?‌", "", text, flags=re.DOTALL)
    text = re.sub(r"<antml:[^>]+>.*?</antml:[^>]+>", "", text,
                  flags=re.DOTALL)
    return text


def _strip_code_fences(text: str) -> str:
    text = text.strip()
    m = re.search(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL)
    if m:
        text = m.group(1)
    return text.strip()


def _balanced_json_array(text: str):
    start = text.find("[")
    if start == -1:
        return None
    depth, in_str, esc = 0, False, False
    for i in range(start, len(text)):
        c = text[i]
        if in_str:
            if esc:         esc = False
            elif c == "\\": esc = True
            elif c == '"':  in_str = False
        else:
            if c == '"':   in_str = True
            elif c == "[": depth += 1
            elif c == "]":
                depth -= 1
                if depth == 0:
                    return text[start : i + 1]
    return None


def _repair_json(text: str) -> str:
    text = text.replace("\u201c", '"').replace("\u201d", '"')
    text = text.replace("\u2018", "'").replace("\u2019", "'")
    return re.sub(r",\s*([\]}])", r"\1", text)


def _try_parse_array(raw):
    if raw is None:
        return None
    text = _strip_reasoning(raw)        # v0.6.4: strip reasoning artifacts first
    text = _strip_code_fences(text)
    try:
        v = json.loads(text)
        if isinstance(v, list):
            return v
        if isinstance(v, dict):
            for val in v.values():
                if isinstance(val, list):
                    return val
        return None
    except json.JSONDecodeError:
        pass
    cand = _balanced_json_array(text)
    if cand:
        for t in (cand, _repair_json(cand)):
            try:
                v = json.loads(t)
                if isinstance(v, list):
                    return v
            except json.JSONDecodeError:
                continue
    return None


# -- main extractor --
def extract_patches(
    turn_text: str,
    turn_index: int,
    llm_client,
    recent_context: str = "",
    dialogue_name: str = "unknown",
    max_tokens: int = MAX_EXTRACTION_TOKENS,
    error_log: list = None,  # v0.2.3: per-instance, was global ERROR_LOG
) -> List[SemanticPatch]:
    if error_log is None:
        error_log = []
    user_content = (
        f"RECENT CONTEXT:\n{recent_context}\n\n"
        f"CURRENT TURN INDEX: {turn_index} (use it in patch_id)\n"
        f"CURRENT TURN:\n{turn_text}"
    )
    # v0.6.5: Rate-limit-aware backoff. Groq OTPM (output tokens per minute)
    # resets every 60 seconds, so a 5-second retry hits the same rate-limited
    # window. Detect "per minute" in error messages and wait 60s.
    backoff = [1, 2, 5, 30, 60]  # v0.6.5: extended for rate limits
    max_attempts = 5             # v0.6.5: was 3, now 5 for rate-limit recovery
    for attempt in range(max_attempts):
        try:
            response = llm_client.chat(
                messages=[
                    {"role": "system",
                     "content": EXTRACTION_SYSTEM_PROMPT + ("" if attempt == 0 else JSON_REMINDER)},
                    {"role": "user", "content": user_content},
                ],
                temperature=EXTRACTION_TEMPERATURE,
                max_tokens=max_tokens,
            )
        except FatalBackendError:
            raise  # Auth errors fail immediately, no retry
        except Exception as e:
            error_msg = str(e)[:300]
            error_log.append({"dialogue": dialogue_name, "turn": turn_index,
                              "error_type": "api_error", "message": error_msg})
            logger.warning(f"extract_patches turn {turn_index} attempt {attempt} failed: {type(e).__name__}: {str(e)[:200]}")
            if attempt < max_attempts - 1:
                # v0.6.5: detect rate-limit errors and wait longer
                if "per minute" in error_msg.lower() or "otpm" in error_msg.lower() or "tpm" in error_msg.lower():
                    wait = 60  # rate limit window is 60 seconds
                    logger.warning(f"  Rate limit detected — waiting {wait}s for window reset")
                    time.sleep(wait)
                elif "per day" in error_msg.lower() or "tpd" in error_msg.lower():
                    # Daily limit — can't retry, raise immediately
                    raise ExtractionError(
                        f"Daily token limit reached for dialogue '{dialogue_name}' turn {turn_index}. "
                        f"Cannot retry — wait for daily reset."
                    ) from e
                else:
                    wait = backoff[min(attempt, len(backoff) - 1)]
                    time.sleep(wait)
            continue

        raw = (response.choices[0].message.content or "").strip()
        if EXTRACT_DEBUG:
            print(f"\n[EXTRACT_DEBUG] turn={turn_index} raw:\n{raw[:500]}\n")
        arr = _try_parse_array(raw)
        if arr is None:
            error_log.append({"dialogue": dialogue_name, "turn": turn_index,
                              "error_type": "parse_failure", "message": "JSON parse failed"})
            logger.warning(f"extract_patches turn {turn_index} attempt {attempt}: JSON parse failed")
            if attempt < max_attempts - 1:
                time.sleep(backoff[min(attempt, len(backoff) - 1)])
            continue

        patches, seen_fp, skipped = [], set(), 0
        for d in arr:
            if not isinstance(d, dict):
                skipped += 1; continue
            if not all(k in d for k in ("type", "payload", "patch_id")):
                skipped += 1; continue
            # v0.2.3: normalize type (case-insensitive, strip trailing 's')
            norm_type = str(d["type"]).lower().rstrip("s")
            type_map = {
                "constraint": "constraint",
                "constrain": "constraint",
                "decision": "decision",
                "slot": "slot",
                "code": "code",
                "equation": "equation",
                "entity": "entity",
                "structure": "structure",
            }
            if norm_type not in type_map:
                skipped += 1; continue
            canonical_type = type_map[norm_type]

            candidate = SemanticPatch(
                patch_id     = f"p{turn_index}_{len(patches)}",
                turn_index   = turn_index,
                patch_type   = canonical_type,  # v0.2.3: use canonical type
                payload      = str(d["payload"])[:200],
                dependencies = [str(dep) for dep in d.get("dependencies", [])
                                if isinstance(dep, (str, int))],
            )
            if candidate.fingerprint in seen_fp:
                skipped += 1; continue
            seen_fp.add(candidate.fingerprint)
            patches.append(candidate)

        if API_SLEEP_BETWEEN_CALLS > 0:  # v0.2.3: only sleep if explicitly set
            time.sleep(API_SLEEP_BETWEEN_CALLS)
        return patches

    error_log.append({"dialogue": dialogue_name, "turn": turn_index,
                      "error_type": "extraction_failure", "message": f"All {max_attempts} attempts failed"})
    logger.error(f"extract_patches turn {turn_index}: all {max_attempts} attempts failed")
    raise ExtractionError(
        f"Extraction failed for turn {turn_index} in dialogue '{dialogue_name}' after {max_attempts} attempts. "
        f"Check mem.error_log for details. The turn's content was NOT stored."
    )


# ── memory merge ───────────────────────────────────────────────────────────
# v0.6.3: O(N) merge via fingerprint + slot_key indexes.
# The previous implementation scanned the ENTIRE memory list for every new
# patch (two O(N) scans per patch -> O(N*M) total). With 100+ criticals and
# batch pipelines over many dialogues this became the bottleneck after async
# extraction (Piotr's 32-dialogue runs).
#
# Semantics are IDENTICAL to the old version:
#   1. exact-fingerprint duplicates (against memory AND against patches
#      already added in this same call) are skipped;
#   2. a new CRITICAL patch removes memory patches with the same slot_key
#      whose word-overlap >= REVISION_OVERLAP (revision replaces old value);
#   3. everything else is appended in order.
# Removals are done by IDENTITY (is-comparison), never by dataclass __eq__,
# so two patches with identical fields can never remove each other wrongly.
def merge_into_memory(memory: List[SemanticPatch], new_patches: List[SemanticPatch]) -> None:
    """Merge new patches into the global memory list in-place. O(N + M)."""
    CRITICAL_TYPES = {"constraint", "decision"}

    fp_index   = {}   # fingerprint -> patch in memory (first occurrence wins)
    slot_index = {}   # slot_key   -> [critical patches currently in memory]
    for m in memory:
        if m.fingerprint not in fp_index:
            fp_index[m.fingerprint] = m
        if m.patch_type in CRITICAL_TYPES:
            slot_index.setdefault(m.slot_key, []).append(m)

    def _remove_by_identity(lst, item):
        for i, cand in enumerate(lst):
            if cand is item:
                del lst[i]
                return True
        return False

    for p in new_patches:
        if p.fingerprint in fp_index:
            continue
        if p.patch_type in CRITICAL_TYPES:
            group = slot_index.setdefault(p.slot_key, [])
            nw = set(p.payload.lower().split())
            for m in list(group):
                ow = set(m.payload.lower().split())
                if len(nw & ow) / max(len(nw | ow), 1) >= REVISION_OVERLAP:
                    _remove_by_identity(group, m)
                    _remove_by_identity(memory, m)
                    # a removed patch can no longer answer fingerprint checks
                    if fp_index.get(m.fingerprint) is m:
                        del fp_index[m.fingerprint]
            group.append(p)
        fp_index[p.fingerprint] = p
        memory.append(p)