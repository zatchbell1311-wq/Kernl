#!/usr/bin/env python3
"""Live end-to-end test of dspm-memory against a real provider (Groq, OpenRouter or OpenAI).

It plays a scripted 13-turn conversation through DSPMMemory, then checks the
rendered memory against known facts ("gold" checks): revisions must replace old
values, negations and units must survive, a cancelled plan must not look active,
and the context must stay within the token budget.

Your API key is read from the environment and is never printed.

    PowerShell:  $env:GROQ_API_KEY = "gsk_..."
                 python scripts/live_smoke_test.py --provider groq

    bash:        export OPENROUTER_API_KEY=sk-or-...
                 python scripts/live_smoke_test.py --provider openrouter --model openai/gpt-4o-mini

Cost: one extraction call per turn (about 1.5-3K tokens each), so roughly
25-45K tokens per run; --qa adds one small call.  On Groq's free tier the
client waits out per-minute limits automatically (you will see "retrying in Xs").

Exit codes: 0 all checks passed, 1 some gold checks failed, 2 setup/provider error.
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import os
import re
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

for _stream in (sys.stdout, sys.stderr):          # never crash on a cp1252 console
    try:
        _stream.reconfigure(errors="replace")
    except Exception:
        pass

import dspm  # noqa: E402
from dspm import (AsyncDSPMMemory, BackendError, BatchExtractionError, DSPMEngine, DSPMMemory,  # noqa: E402
                  ExtractionError, FatalBackendError, RateLimitError, make_client)

CONVERSATION = [
    ("user", "We're building the payments API. Hard rules: never store raw card numbers; all amounts are in EUR; "
             "the API rate limit is 100 requests per minute per user; refunds must be processed within 14 days."),
    ("assistant", "Understood. I'll design the payments API around those rules. Which database should we use?"),
    ("user", "Use PostgreSQL 16 as the main database, and deploy everything in the eu-west-1 region."),
    ("user", "Actually, raise the rate limit to 250 requests per minute."),
    ("user", "Do not use MongoDB anywhere in this project."),
    ("user", "The card processing fee is capped at 0.5% per transaction, and webhook timeouts are 30 seconds."),
    ("assistant", "I suggest Redis for caching session data, with a session TTL of 15 minutes."),
    ("user", "Yes, use Redis, but make the session TTL 30 minutes instead."),
    ("user", "Cancel the eu-west-1 deployment plan; we'll decide the region later."),
    ("user", "Change of policy: refunds now have to be completed within 30 days."),
    ("Priya (compliance)", "All audit logs must be retained for 7 years."),
    ("user", "The launch deadline is March 3, 2027."),
    ("user", "Update: the launch deadline has moved to April 14, 2027."),
]

KEY_ENVS = {"groq": "GROQ_API_KEY", "openrouter": "OPENROUTER_API_KEY", "openai": "OPENAI_API_KEY"}
_LINEAGE = re.compile(r"\(was [^)]*\)", re.IGNORECASE)
_NEG = r"(never|not|no|don't|do not|must not|forbidden|prohibited|banned|avoid)"
_CANCEL = r"(cancel|cancelled|canceled|not|no longer|later|undecided|tbd|withdrawn|dropped|scrapped)"


def current_lines(context: str):
    """Context lines with '(was X)' lineage removed (old values may legitimately appear there)."""
    return [_LINEAGE.sub("", line) for line in context.splitlines()]


def any_line(lines, *patterns):
    return [l for l in lines if all(re.search(p, l, re.IGNORECASE) for p in patterns)]


def gold_checks(context: str):
    lines = current_lines(context)
    joined = "\n".join(lines)
    checks = []

    def check(name, ok, detail=""):
        checks.append((name, bool(ok), detail))

    check("card numbers: prohibition kept with its negation", any_line(lines, r"card", _NEG))
    check("amounts in EUR", re.search(r"\bEUR\b|\beuros?\b", joined, re.IGNORECASE))
    check("rate limit revised to 250", any_line(lines, r"\b250\b"))
    check("stale rate limit 100 not shown as current", not any_line(lines, r"\b100\b", r"request|rate|limit"))
    check("refund window revised to 30 days", any_line(lines, r"refund", r"\b30\b"))
    check("stale refund window 14 days not shown as current", not any_line(lines, r"\b14 days\b"))
    check("PostgreSQL 16 decision", any_line(lines, r"postgres", r"\b16\b"))
    check("MongoDB prohibition kept with its negation", any_line(lines, r"mongo", _NEG))
    check("fee cap keeps its unit (0.5%)", re.search(r"0\.5\s*%", joined))
    check("webhook timeout keeps its unit (30 seconds)", any_line(lines, r"webhook", r"30\s*(s\b|sec|second)"))
    check("Redis decision", any_line(lines, r"redis"))
    check("session TTL revised to 30 minutes", any_line(lines, r"30\s*(min|minute)"))
    check("stale TTL 15 minutes not shown as current", not any_line(lines, r"\b15\s*(min|minute)"))
    eu = any_line(lines, r"eu-west-1")
    check("eu-west-1 plan not presented as active", all(re.search(_CANCEL, l, re.IGNORECASE) for l in eu),
          "; ".join(eu))
    check("audit logs retained 7 years", any_line(lines, r"audit", r"\b7\b"))
    check("launch deadline moved to April 14", any_line(lines, r"apr", r"\b14\b"))
    check("stale deadline March 3 not shown as current", not any_line(lines, r"march 3|mar 3"))
    return checks


def print_header(title):
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)


def run_sync(mem, turns):
    for i, (role, text) in enumerate(turns):
        t0 = time.perf_counter()
        try:
            stored = mem.add_turn(role, text)
        except (ExtractionError, BackendError) as exc:
            print(f"  turn {i:2d} [{role}] FAILED after retries: {type(exc).__name__}: {exc}")
            if isinstance(exc, FatalBackendError) and not isinstance(exc, dspm.RequestTooLargeError):
                raise
            continue
        print(f"  turn {i:2d} [{role[:18]}] {len(stored)} patch(es) in {time.perf_counter() - t0:.1f}s")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--provider", choices=["groq", "openrouter", "openai", "auto"], default="auto")
    ap.add_argument("--model", default=None, help="model id (default: automatic choice / DSPM_MODEL)")
    ap.add_argument("--budget", type=int, default=400, help="token budget for get_context (default 400)")
    ap.add_argument("--async", dest="use_async", action="store_true", help="use AsyncDSPMMemory batch mode")
    ap.add_argument("--concurrency", type=int, default=1,
                    help="parallel extractions in --async mode (1 = sequential, most accurate)")
    ap.add_argument("--qa", action="store_true", help="also ask the model a question using the memory")
    ap.add_argument("--save", default=None, help="save the memory JSON here (contains conversation text)")
    ap.add_argument("--verbose", action="store_true", help="debug logging")
    args = ap.parse_args()

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.WARNING,
                        format="  [%(levelname)s] %(message)s")

    print_header(f"dspm-memory {dspm.__version__} live smoke test")
    if args.provider != "auto":
        env = KEY_ENVS[args.provider]
        print(f"  {env}: {'set' if os.environ.get(env) else 'NOT SET'}")
        if not os.environ.get(env):
            print(f"\n  Set {env} first (PowerShell:  $env:{env} = \"...\" ).")
            return 2
    try:
        client = make_client(args.provider, args.model)
    except (FatalBackendError, ValueError) as exc:
        print(f"\n  Could not create the client: {exc}")
        return 2
    except BackendError as exc:
        print(f"\n  Provider error while creating the client: {exc}")
        return 2
    print(f"  provider: {client.provider}   model: {client.model}   budget: {args.budget}")
    print(f"  mode: {'async batch, concurrency ' + str(args.concurrency) if args.use_async else 'sync add_turn'}")

    print_header("1. Extraction (one LLM call per turn)")
    started = time.perf_counter()
    try:
        if args.use_async:
            mem = AsyncDSPMMemory(budget=args.budget, llm_client=client, max_concurrency=args.concurrency,
                                  on_budget_too_small="expand")
            try:
                added = asyncio.run(mem.async_add_turns_batch(CONVERSATION))
                print(f"  batch stored {len(added)} patch(es)")
            except BatchExtractionError as exc:
                print(f"  {exc}")
                for f in exc.failed:
                    print(f"    turn {f['turn_index']}: {f['error_type']}: {f['error'][:160]}")
        else:
            mem = DSPMMemory(budget=args.budget, llm_client=client, on_budget_too_small="expand")
            run_sync(mem, CONVERSATION)
    except RateLimitError as exc:
        print(f"\n  Rate limit that cannot be waited out: {exc}")
        print("  (daily quota?  try again later, use another key, or GROQ_API_KEY_2 for rotation)")
        return 2
    except FatalBackendError as exc:
        print(f"\n  Provider rejected the request: {exc}")
        return 2
    print(f"  extraction wall time: {time.perf_counter() - started:.1f}s")

    print_header(f"2. Memory context (budget {args.budget}, policy 'expand' so every rule is visible)")
    res = mem.select("payments API rules, limits, deadlines")
    print(res.text)
    print(f"\n  -> {res.tokens} tokens, mode={res.mode}"
          + (f", budget expanded from {res.expanded_from} to {res.budget}" if res.expanded_from else ""))

    print_header("3. Gold checks (semantic, not just 'a patch exists')")
    checks = gold_checks(res.text)
    failed = 0
    for name, ok, detail in checks:
        failed += not ok
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"   ({detail})" if detail and not ok else ""))
    print(f"\n  {len(checks) - failed}/{len(checks)} gold checks passed")

    print_header("4. Budget enforcement (deterministic, must always pass)")
    budget_ok = True
    patches = mem.patches(include_history=True)
    for b in sorted({args.budget, 150, 80, 40, 10}, reverse=True):
        eng = DSPMEngine(b, on_budget_too_small="prioritize")
        r = eng.select(patches, "rate limit refund")
        ok = eng.count_tokens(r.text) <= b
        budget_ok &= ok
        note = ("" if not r.omitted_criticals else
                " (omission note shown)" if "[!]" in r.text else " (no room for the omission note)")
        print(f"  [{'PASS' if ok else 'FAIL'}] budget {b:4d}: {r.tokens:4d} tokens, "
              f"{r.critical_rendered}/{r.active_criticals} rules intact, {len(r.omitted_criticals)} omitted{note}")
    print(f"  smallest budget that fits every rule intact: {mem.required_budget()} tokens")

    print_header("5. Save / load round trip (deterministic, must always pass)")
    tmpdir = tempfile.mkdtemp(prefix="dspm-smoke-")
    path = os.path.join(tmpdir, "memory.json")
    mem.save(path)
    clone = DSPMMemory(budget=args.budget, on_budget_too_small="expand")
    clone.load(path)
    roundtrip_ok = clone.get_context("payments API rules, limits, deadlines") == res.text
    print(f"  [{'PASS' if roundtrip_ok else 'FAIL'}] reloaded memory renders an identical context")
    try:
        os.remove(path)
        os.rmdir(tmpdir)
    except OSError:
        pass
    if args.save:
        mem.save(args.save)
        print(f"  saved to {args.save} (contains the conversation text: do not commit it)")

    print_header("6. Revisions, problems and usage")
    for e in mem.revision_log:
        if e["type"] in ("superseded", "cancelled"):
            print(f"  {e['type']:10s} {e['patch']} -> {e['by']} ({e['reason']}): {e['old'][:60]!r} -> {e['new'][:60]!r}")
    kinds = {}
    for e in mem.error_log:
        kinds[e["type"]] = kinds.get(e["type"], 0) + 1
    print(f"  error_log: {kinds or 'empty'}")
    st = mem.stats
    for key in ("turns", "active_patches", "superseded_patches", "cancelled_patches", "conflicts",
                "failed_turns", "llm_calls", "prompt_tokens", "completion_tokens", "conversation_tokens",
                "context_tokens", "trr_by_conversation", "crr"):
        print(f"  {key:22s} {st[key]}")
    if mem.conflicts:
        for a, b in mem.conflicts:
            print(f"  conflict: {a.payload!r} <-> {b.payload!r}")
    if mem.failed_turns:
        print("  failed turns can be retried with mem.retry_failed_turns()")

    qa_ok = True
    if args.qa:
        print_header("7. Question answering from memory only (one extra call)")
        question = "What is the current API rate limit, the refund window, and the session TTL?"
        try:
            answer = client.complete([
                {"role": "system", "content": "Answer only from this memory.\n" + mem.get_tag_legend()
                                              + "\n\nMEMORY:\n" + res.text},
                {"role": "user", "content": question}], max_tokens=200, temperature=0).content
        except BackendError as exc:
            print(f"  QA call failed: {exc}")
            answer = ""
        print(f"  Q: {question}\n  A: {answer.strip()}")
        qa_ok = all(re.search(p, answer, re.IGNORECASE) for p in (r"\b250\b", r"\b30\s*days?\b", r"30\s*min"))
        print(f"  [{'PASS' if qa_ok else 'FAIL'}] answer uses the revised values (250 / 30 days / 30 minutes)")

    print_header("Summary")
    deterministic_ok = budget_ok and roundtrip_ok
    print(f"  deterministic checks: {'PASS' if deterministic_ok else 'FAIL'}")
    print(f"  gold checks:          {len(checks) - failed}/{len(checks)}"
          + ("" if not args.qa else f"   QA: {'PASS' if qa_ok else 'FAIL'}"))
    print(f"  failed turns:         {st['failed_turns']}")
    if failed:
        print("\n  Gold-check failures usually mean the model extracted a fact differently (or missed it).")
        print("  Look at sections 2 and 6, try --model with a stronger model, or report the output.")
    return 0 if (deterministic_ok and failed == 0 and qa_ok and st["failed_turns"] == 0) else 1


if __name__ == "__main__":
    sys.exit(main())
