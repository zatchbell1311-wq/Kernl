#!/usr/bin/env python3
"""How DSPM interacts with provider prompt caches (vLLM prefix cache, OpenAI/Groq prompt caching).

Replays the long benchmark chats turn by turn from the reply cache written by ``compare.py``
(no new LLM calls: a cache miss stops the run) and, before every user turn, builds the prompt
two ways:

  A    full history:  every earlier turn + the new user message (append-only)
  A+C  DSPM:          memory context + the last ``--recent`` turns + the new user message

For each prompt it measures how much of it a prefix cache could reuse from the previous
prompt (longest common prefix) and how many tokens are new.  DSPM is measured with both line
orders: ``type`` (default, grouped by type) and ``stable`` (constraints/decisions first,
oldest first; new lines go to the end of their block).  DSPM's own extraction calls are
reported separately, because they are a cost that A does not have.

    python bench/prefix_stability.py                      # model and cache of the final run
    python bench/prefix_stability.py --budget 500 --recent 2
    python bench/prefix_stability.py --hybrid 1500        # HybridMemory with a 1500-token window
                                                          # (replays the window test of compare.py)
    python bench/prefix_stability.py --hybrid 1500 --recall both   # with recall for each user message

With ``--hybrid WINDOW`` the replay is of :class:`dspm.HybridMemory` instead: the prompt is the memory
block (frozen between checkpoints) plus the recent turns; it is compared with the full history.  With
``--recall MODE`` the recall section for the new user message goes at the end of each hybrid prompt.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List, Sequence, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from compare import MAX_TURN_CHARS, RESULTS, CachedClient  # noqa: E402
from long_chats import SCENARIOS  # noqa: E402

from dspm import DSPMMemory, count_tokens  # noqa: E402
from dspm.extractor import SYSTEM_PROMPT  # noqa: E402


class _CacheOnly:
    """Inner client for CachedClient: any request not in the cache stops the run."""

    provider = "groq"
    supports_json_mode = True

    def __init__(self, model: str):
        self.model = model

    def complete(self, messages, **kw):
        raise SystemExit("cache miss: this replay needs a request that compare.py did not cache. "
                         "Run compare.py on the long chats with the same model first.")


def _lcp_chars(a: str, b: str) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def _fmt(turns: Sequence[Tuple[str, str]]) -> str:
    return "".join(f"{role}: {text}\n\n" for role, text in turns)


class Track:
    """Prompt sizes and prefix reuse for one way of building the prompt."""

    def __init__(self) -> None:
        self.prev = ""
        self.total = 0
        self.new = 0
        self.reuse: List[float] = []

    def add(self, prompt: str, memory_part: str = "") -> None:
        tokens = count_tokens(prompt)
        common = count_tokens(prompt[:_lcp_chars(self.prev, prompt)]) if self.prev else 0
        self.total += tokens
        self.new += tokens - common
        if memory_part and self.prev:
            self.reuse.append(common / max(count_tokens(memory_part), 1))
        self.prev = prompt


def run(scenario: dict, client: CachedClient, budget: int, recent: int) -> dict:
    mem = DSPMMemory(budget=budget, llm_client=client, on_budget_too_small="prioritize",
                     on_extraction_error="skip", history_limit=12, recent_turns=2,
                     max_turn_chars=MAX_TURN_CHARS)
    turns = scenario["turns"]
    full, by_order = Track(), {"type": Track(), "stable": Track()}
    mem_lines: Dict[str, List[set]] = {"type": [], "stable": []}
    for i, (role, text) in enumerate(turns):
        if role == "user" and i > 0:
            full.add(_fmt(turns[:i + 1]))
            tail = _fmt(turns[max(0, i - recent):i + 1])
            for order, track in by_order.items():
                mem._engine.order = order
                ctx = mem.select(text).text
                track.add(f"[memory]\n{ctx}\n[/memory]\n\n{tail}", memory_part=ctx)
                mem_lines[order].append(set(ctx.splitlines()))
        mem.add_turn(role, text)
    s = mem.stats
    churn = []
    for a, b in zip(mem_lines["type"], mem_lines["type"][1:]):
        churn.append(len(a ^ b) / max(len(a | b), 1))
    sys_tokens = count_tokens(SYSTEM_PROMPT)
    return {
        "id": scenario["id"], "turns": len(turns), "user_turns": len(full.reuse) + 1,
        "full_total": full.total, "full_new": full.new,
        "dspm": {o: {"total": t.total, "new": t.new,
                     "memory_reuse": sum(t.reuse) / max(len(t.reuse), 1)} for o, t in by_order.items()},
        "line_churn": sum(churn) / max(len(churn), 1),
        "extraction_calls": s["llm_calls"], "extraction_prompt": s["prompt_tokens"],
        "extraction_completion": s["completion_tokens"], "extraction_cacheable": sys_tokens * s["llm_calls"],
    }


def run_hybrid(scenario: dict, client: CachedClient, window: int, recall: str = "off") -> dict:
    """Prompt reuse of HybridMemory (as built by compare.HybridSystem) against the full history."""
    import compare
    saved = compare.HYBRID_RECALL
    compare.HYBRID_RECALL = recall
    try:
        system = compare.HybridSystem(window, client)
    finally:
        compare.HYBRID_RECALL = saved
    turns = scenario["turns"]
    full, hyb = Track(), Track()
    checkpoints_at: List[int] = []
    for i, (role, text) in enumerate(turns):
        before = system.hist.stats["checkpoints"]
        system.add_turn(role, text)
        if system.hist.stats["checkpoints"] != before:
            checkpoints_at.append(i)
        if role == "user" and i > 0:
            full.add(_fmt(turns[:i + 1]))
            hyb.add(system.context(text if recall != "off" else ""))
    st = system.hist.stats
    return {"id": scenario["id"], "turns": len(turns), "window": window,
            "full_total": full.total, "full_new": full.new, "hybrid_total": hyb.total, "hybrid_new": hyb.new,
            "checkpoints": st["checkpoints"], "extraction_calls": st["llm_calls"],
            "extraction_tokens": st["prompt_tokens"] + st["completion_tokens"],
            "final_history_tokens": st["history_tokens"], "full_history_tokens": st["full_history_tokens"]}


def main_hybrid(args: argparse.Namespace) -> int:
    cache = os.path.join(RESULTS, "cache", "groq_" + args.model.replace("/", "_") + ".jsonl")
    client = CachedClient(_CacheOnly(args.model), cache)
    rows = [run_hybrid(sc, client, args.hybrid, args.recall) for sc in SCENARIOS]
    md = ["# HybridMemory and prompt caching", "",
          f"Replay of the long chats (`{args.model}` extraction, from the reply cache; no new calls) with a "
          f"{args.hybrid}-token window. The prompt before every user turn is the memory block plus the recent "
          "turns (what `HybridMemory.as_text()` returns)"
          + (f", then the recall section for that user message (recall={args.recall})" if args.recall != "off" else "")
          + " against the full history. *New tokens* = tokens after the longest common prefix with the previous "
          "prompt.", "",
          "| Chat | Turns | Full history: prompt tokens (sum) / new | Hybrid: prompt tokens (sum) / new | "
          "Hybrid prompt tokens saved | Hybrid tokens new vs full | Checkpoints | Extraction calls / tokens |",
          "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['id']} | {r['turns']} | {r['full_total']:,} / {r['full_new']:,} | "
                  f"{r['hybrid_total']:,} / {r['hybrid_new']:,} | "
                  f"{100 * (1 - r['hybrid_total'] / max(r['full_total'], 1)):.0f}% | "
                  f"{r['hybrid_new'] / max(r['full_new'], 1):.1f}x | {r['checkpoints']} | "
                  f"{r['extraction_calls']} / {r['extraction_tokens']:,} |")
    md += ["", f"Replay: {client.hits} cached replies, {client.misses} new calls.", ""]
    text = "\n".join(md)
    print(text)
    out = args.out if args.out != os.path.join(RESULTS, "prefix-stability.md") else \
        os.path.join(RESULTS, f"prefix-stability-hybrid-{args.hybrid}"
                     + (f"-recall-{args.recall}" if args.recall != "off" else "") + ".md")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(text)
    with open(os.path.splitext(out)[0] + ".json", "w", encoding="utf-8") as fh:
        json.dump(rows, fh, indent=1)
    return 0


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except Exception:
            pass
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", default="openai/gpt-oss-120b")
    ap.add_argument("--budget", type=int, default=500)
    ap.add_argument("--recent", type=int, default=2, help="raw turns kept after the memory (default 2)")
    ap.add_argument("--hybrid", type=int, default=0, metavar="WINDOW",
                    help="replay HybridMemory with this window (tokens) instead of the plain DSPM memory")
    ap.add_argument("--recall", default="off", choices=["off", "memory", "turns", "both"],
                    help="with --hybrid: add HybridMemory's recall for each user message (default off)")
    ap.add_argument("--out", default=os.path.join(RESULTS, "prefix-stability.md"))
    args = ap.parse_args()
    if args.hybrid:
        return main_hybrid(args)
    cache = os.path.join(RESULTS, "cache", "groq_" + args.model.replace("/", "_") + ".jsonl")
    client = CachedClient(_CacheOnly(args.model), cache)
    rows = [run(sc, client, args.budget, args.recent) for sc in SCENARIOS]

    def pct(x: float) -> str:
        return f"{100 * x:.0f}%"

    md = ["# DSPM and prompt caching", "",
          f"Replay of the long chats (`{args.model}` extraction, from the reply cache; no new calls). "
          f"Budget {args.budget} tokens, the last {args.recent} raw turns after the memory. "
          "Prompts are built before every user turn. *New tokens* = tokens after the longest common "
          "prefix with the previous prompt, i.e. what a prefix cache cannot reuse.", "",
          "| Chat | Turns | A: prompt tokens (sum) | A: new tokens | A+C type: prompt / new | "
          "A+C stable: prompt / new | Memory prefix reused (type / stable) | Memory lines changed per turn | "
          "DSPM extraction tokens (prompt + completion) | of which fixed system prompt |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        t, st = r["dspm"]["type"], r["dspm"]["stable"]
        md.append(f"| {r['id']} | {r['turns']} | {r['full_total']:,} | {r['full_new']:,} | "
                  f"{t['total']:,} / {t['new']:,} | {st['total']:,} / {st['new']:,} | "
                  f"{pct(t['memory_reuse'])} / {pct(st['memory_reuse'])} | {pct(r['line_churn'])} | "
                  f"{r['extraction_prompt'] + r['extraction_completion']:,} | {r['extraction_cacheable']:,} |")
    md += ["", f"Replay: {client.hits} cached replies, {client.misses} new calls.", ""]
    text = "\n".join(md)
    print(text)
    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write(text)
    with open(os.path.splitext(args.out)[0] + ".json", "w", encoding="utf-8") as fh:
        json.dump(rows, fh, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
