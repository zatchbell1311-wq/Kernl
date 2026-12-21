#!/usr/bin/env python3
"""Evaluate dspm-memory on MultiWOZ 2.2 dialogues (dialogue-state tracking as memory).

Each MultiWOZ dialogue is played turn by turn through DSPMMemory.  The gold answer is
the dialogue's final belief state (e.g. ``hotel-area = east``).  After the dialogue we
check the rendered memory context:

* slot recall   - every final slot value appears in the context
* stale values  - a value the user later changed is NOT shown as current
                  (``(was X)`` lineage is ignored, as in live_smoke_test.py)
* budget        - the context never exceeds the token budget

Modes
-----
``--oracle``   no network: a fake extractor emits the gold slot changes of each turn,
               so this measures the memory itself (merging, revisions, rendering, budget).
(default)      a real provider (Groq by default) does the extraction, so this measures
               the model + memory end to end.  Needs GROQ_API_KEY (or another provider key).

    PowerShell:  $env:GROQ_API_KEY = "gsk_..."
                 python scripts/multiwoz_eval.py --data path\\to\\dialogues_001.json -n 5

Without ``--data`` the small sample bundled in tests/data/multiwoz_sample.json is used.
The full test split: https://github.com/budzianowski/multiwoz (data/MultiWOZ_2.2/test).

Exit codes: 0 all thresholds met, 1 below threshold, 2 setup/provider error.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from dspm import (BackendError, ChatResult, DSPMMemory, ExtractionError, FatalBackendError,  # noqa: E402
                  RateLimitError, make_client)

SAMPLE = os.path.join(ROOT, "tests", "data", "multiwoz_sample.json")
_LINEAGE = re.compile(r"\(was [^)]*\)", re.IGNORECASE)
_SLOT_NAME = re.compile(r"\b[a-z]+[.\-][a-z]+\s*[=:]")
_TURN_RE = re.compile(r"CURRENT TURN \(turn (\d+), speaker: ([^)]*)\)")
# MultiWOZ uses "dontcare" for "any"; such slots carry no value to remember.
SKIP_VALUES = {"dontcare", "none", ""}

State = Dict[str, List[str]]          # "hotel-area" -> ["east"]  (alternatives allowed)


# ------------------------------------------------------------------ data
def turn_state(turn: dict) -> State:
    """Cumulative belief state annotated on a USER turn (union over all service frames)."""
    state: State = {}
    for frame in turn.get("frames", []):
        for slot, values in (frame.get("state") or {}).get("slot_values", {}).items():
            vals = [v for v in values if v.strip().lower() not in SKIP_VALUES]
            if vals:
                state[slot] = vals
    return state


def compact_dialogue(d: dict) -> dict:
    """Keep only what the evaluation needs (speaker, utterance, state on user turns)."""
    turns = []
    for t in d["turns"]:
        item = {"speaker": t["speaker"], "utterance": t["utterance"]}
        if t["speaker"] == "USER":
            item["state"] = turn_state(t)
        turns.append(item)
    return {"dialogue_id": d["dialogue_id"], "services": d.get("services", []), "turns": turns}


def load_dialogues(path: str) -> List[dict]:
    """Load raw MultiWOZ 2.2 json (list of dialogues) or an already compacted sample."""
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    out = []
    for d in data:
        if d["turns"] and "frames" in d["turns"][0]:
            d = compact_dialogue(d)
        out.append(d)
    return out


def gold(dialogue: dict) -> Tuple[State, Dict[str, List[str]]]:
    """(final state, stale values per slot).

    A stale value is one the slot held earlier in the dialogue but not at the end
    (the user changed their mind).  Values that are current for *any* slot are not
    counted as stale, so a check for them cannot misfire.
    """
    final: State = {}
    history: Dict[str, List[str]] = {}
    for t in dialogue["turns"]:
        if "state" in t:
            final = t["state"]
            for slot, vals in final.items():
                seen = history.setdefault(slot, [])
                seen.extend(v for v in vals if v not in seen)
    current = {v.lower() for vals in final.values() for v in vals}
    stale = {}
    for slot, seen in history.items():
        old = [v for v in seen if v.lower() not in current]
        if old:
            stale[slot] = old
    return final, stale


def slot_name(slot: str) -> str:
    """'hotel-pricerange' -> 'hotel.pricerange' (dspm slot payload syntax)."""
    return slot.replace("-", ".", 1)


# ------------------------------------------------------------------ oracle extractor
def oracle_items(dialogue: dict) -> Dict[int, List[dict]]:
    """Turn index -> the extraction items a perfect model would return for that turn."""
    script: Dict[int, List[dict]] = {}
    prev: State = {}
    for i, t in enumerate(dialogue["turns"]):
        if "state" not in t:
            continue
        items = []
        for slot, vals in t["state"].items():
            if prev.get(slot) and set(v.lower() for v in vals) & set(v.lower() for v in prev[slot]):
                continue                                    # unchanged
            domain, attr = slot.split("-", 1)
            items.append({"type": "slot", "payload": f"{slot_name(slot)} = {vals[0]}",
                          "entity": domain, "attribute": attr, "value": vals[0], "polarity": "neutral"})
        for slot in prev:
            if slot not in t["state"]:                      # slot withdrawn
                domain, attr = slot.split("-", 1)
                items.append({"type": "slot", "payload": f"{slot_name(slot)} = {prev[slot][0]}",
                              "entity": domain, "attribute": attr, "value": prev[slot][0], "polarity": "cancel"})
        if items:
            script[i] = items
        prev = t["state"]
    return script


class OracleClient:
    """Chat client that answers extraction calls with the gold slot changes."""

    supports_json_mode = True
    provider, model = "oracle", "gold-annotations"

    def __init__(self, dialogue: dict):
        self.script = oracle_items(dialogue)
        self.calls = 0

    def complete(self, messages: List[dict], **kwargs: Any) -> ChatResult:
        self.calls += 1
        m = _TURN_RE.search(messages[-1]["content"])
        turn = int(m.group(1)) if m else -1
        body = json.dumps({"items": self.script.get(turn, [])})
        return ChatResult(content=body, usage={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                          finish_reason="stop")

    async def acomplete(self, messages: List[dict], **kwargs: Any) -> ChatResult:
        return self.complete(messages, **kwargs)


# ------------------------------------------------------------------ scoring
def current_text(context: str) -> str:
    return "\n".join(_LINEAGE.sub("", line) for line in context.splitlines()).lower()


def _mentions(text: str, value: str) -> bool:
    return re.search(r"(?<![a-z0-9])" + re.escape(value.lower()) + r"(?![a-z0-9])", text) is not None


def score(context: str, final: State, stale: Dict[str, List[str]]) -> dict:
    text = current_text(context)
    lines = text.splitlines()
    hits, misses = [], []
    for slot, vals in final.items():
        (hits if any(_mentions(text, v) for v in vals) else misses).append(f"{slot}={vals[0]}")
    stale_shown = []
    for slot, olds in stale.items():
        domain, attr = slot.split("-", 1)
        for old in olds:
            # stale only if the old value sits on a current line about the same domain;
            # slot names ("hotel.type =") are removed first so value "hotel" != domain "hotel"
            if any(domain in l and _mentions(_SLOT_NAME.sub(" ", l), old) for l in lines):
                stale_shown.append(f"{slot}={old}")
    return {"slots": len(final), "hits": hits, "misses": misses,
            "stale_checked": sum(len(v) for v in stale.values()), "stale_shown": stale_shown}


def evaluate_dialogue(dialogue: dict, client: Any, budget: int = 400, verbose: bool = False) -> dict:
    mem = DSPMMemory(budget=budget, llm_client=client, on_budget_too_small="expand", on_extraction_error="skip")
    for t in dialogue["turns"]:
        role = "user" if t["speaker"] == "USER" else "assistant"
        mem.add_turn(role, t["utterance"])
    query = " ".join(dialogue.get("services", [])) or "booking preferences"
    res = mem.select(query)
    final, stale = gold(dialogue)
    result = score(res.text, final, stale)
    result.update(dialogue_id=dialogue["dialogue_id"], context=res.text, tokens=res.tokens, budget=res.budget,
                  within_budget=mem._engine.count_tokens(res.text) <= res.budget,
                  failed_turns=len(mem.failed_turns), revisions=mem.stats["revisions"],
                  llm_calls=mem.stats["llm_calls"])
    return result


def summarize(results: List[dict]) -> dict:
    slots = sum(r["slots"] for r in results)
    hits = sum(len(r["hits"]) for r in results)
    stale_checked = sum(r["stale_checked"] for r in results)
    stale_shown = sum(len(r["stale_shown"]) for r in results)
    return {"dialogues": len(results), "slots": slots, "slot_recall": hits / slots if slots else 1.0,
            "joint_goal": sum(not r["misses"] and not r["stale_shown"] for r in results) / max(len(results), 1),
            "stale_checked": stale_checked, "stale_shown": stale_shown,
            "within_budget": all(r["within_budget"] for r in results),
            "failed_turns": sum(r["failed_turns"] for r in results)}


# ------------------------------------------------------------------ CLI
def main(argv: Optional[List[str]] = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except Exception:
            pass
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", default=SAMPLE, help="MultiWOZ 2.2 json file (default: bundled sample)")
    ap.add_argument("-n", "--num", type=int, default=5, help="number of dialogues (default 5)")
    ap.add_argument("--start", type=int, default=0, help="index of the first dialogue")
    ap.add_argument("--ids", default="", help="comma-separated dialogue ids to run instead of --start/-n")
    ap.add_argument("--oracle", action="store_true", help="no LLM: use gold annotations as the extractor")
    ap.add_argument("--provider", default="groq", choices=["groq", "openrouter", "openai", "auto"])
    ap.add_argument("--model", default=None)
    ap.add_argument("--budget", type=int, default=400)
    ap.add_argument("--min-recall", type=float, default=0.8, help="exit 1 below this slot recall")
    ap.add_argument("--out", default=None, help="write per-dialogue results as json")
    ap.add_argument("--verbose", action="store_true", help="print every context")
    args = ap.parse_args(argv)

    dialogues = load_dialogues(args.data)
    if args.ids:
        wanted = {i.strip() for i in args.ids.split(",") if i.strip()}
        dialogues = [d for d in dialogues if d["dialogue_id"] in wanted]
    else:
        dialogues = dialogues[args.start:args.start + args.num]
    if not dialogues:
        print("no dialogues selected")
        return 2

    client = None
    if not args.oracle:
        try:
            client = make_client(args.provider, args.model)
        except (FatalBackendError, ValueError, BackendError) as exc:
            print(f"Could not create the {args.provider} client: {exc}")
            print("Set GROQ_API_KEY (PowerShell:  $env:GROQ_API_KEY = \"gsk_...\"), or run with --oracle.")
            return 2
    label = "oracle (gold annotations)" if args.oracle else f"{client.provider} / {client.model}"
    print(f"MultiWOZ eval: {len(dialogues)} dialogue(s), extractor: {label}, budget {args.budget}\n")

    results = []
    for d in dialogues:
        t0 = time.perf_counter()
        try:
            r = evaluate_dialogue(d, OracleClient(d) if args.oracle else client, args.budget)
        except RateLimitError as exc:
            print(f"rate limit that cannot be waited out: {exc}")
            return 2
        except FatalBackendError as exc:
            print(f"provider rejected the request: {exc}")
            return 2
        results.append(r)
        print(f"{r['dialogue_id']:14s} slots {len(r['hits'])}/{r['slots']}  stale shown "
              f"{len(r['stale_shown'])}/{r['stale_checked']}  {r['tokens']} tok  "
              f"failed turns {r['failed_turns']}  {time.perf_counter() - t0:.1f}s")
        if r["misses"]:
            print(f"    missing: {', '.join(r['misses'])}")
        if r["stale_shown"]:
            print(f"    stale as current: {', '.join(r['stale_shown'])}")
        if args.verbose:
            print("    " + r["context"].replace("\n", "\n    "))

    s = summarize(results)
    print(f"\nslot recall {s['slot_recall']:.1%} ({s['slots']} slots)   joint goal {s['joint_goal']:.1%}   "
          f"stale shown {s['stale_shown']}/{s['stale_checked']}   within budget {s['within_budget']}   "
          f"failed turns {s['failed_turns']}")
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump({"summary": s, "results": results}, fh, indent=2)
        print(f"results written to {args.out}")
    ok = s["slot_recall"] >= args.min_recall and s["within_budget"]
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
