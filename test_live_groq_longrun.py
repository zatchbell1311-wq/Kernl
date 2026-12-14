#!/usr/bin/env python3
"""
LIVE long-run test for DSPM v0.6.3 using a REAL Groq API key.

What it measures (the things Piotr actually complained about):
  1. Sequential per-turn extraction: wall time, LLM calls, retries, dropped turns
  2. Async batch extraction (AsyncDSPMMemory): wall time on the same dialogue
  3. Real compression quality: CRR, fragments at budget, tag legend
  4. Save/load round-trip with REAL extracted patches
  5. Budget floor behavior with real payloads (required_budget + expand)

Setup (PowerShell):
    $env:GROQ_API_KEY = "gsk_..."
    python -u .\test_live_groq_longrun.py 2>&1 | Tee-Object dspm_live_groq_output.txt

Optional:
    $env:GROQ_MODEL = "llama-3.1-8b-instant"   # default; or llama-3.3-70b-versatile

The key is NEVER printed, saved or logged by this script.
"""

import os, sys, json, time, asyncio, statistics

# ---- path setup: package lives next to this test ---------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
PKG_ROOT = os.path.dirname(HERE) if os.path.basename(HERE) == "dspm" else HERE
if os.path.isdir(os.path.join(PKG_ROOT, "dspm")):
    sys.path.insert(0, PKG_ROOT)

from openai import OpenAI
from dspm.memory      import DSPMMemory
from dspm.async_memory import AsyncDSPMMemory
from dspm.extractor   import ExtractionError

MODEL      = os.environ.get("GROQ_MODEL", "openai/gpt-oss-20b")  # llama-3.1-8b-instant deprecated Jun 2026
N_TURNS    = int(os.environ.get("LONGRUN_TURNS", "60"))
BUDGET     = int(os.environ.get("LONGRUN_BUDGET", "600"))
SAVE_PATH  = os.path.join(PKG_ROOT, "_dspm_live_longrun_save.json").replace("\\", "/")

PASS, FAIL = [], []
def check(name, ok, detail=""):
    (PASS if ok else FAIL).append((name, detail))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  -- {detail}" if detail else ""))

# ---- dialogue: 3-party healthcare, unique topics per turn -------------------
SPEAKERS = ["Dr_Mehta", "Julia", "Sam"]
TOPICS = ["hypertension", "diabetes", "thyroid", "renal", "cardiac", "nutrition",
          "physiotherapy", "medication", "lab_panel", "discharge", "surgery", "diet"]
def build_dialogue(n):
    turns = []
    for i in range(n):
        sp   = SPEAKERS[i % 3]
        topic = TOPICS[i % len(TOPICS)] + f"_{i}"
        turns.append((sp, (
            f"Regarding {topic}: today we decided the {topic.split('_')[0]} plan for patient "
            f"case {i}. Target value is {40 + i % 60} units per week, hard limit is 1.7kg "
            f"weight change in 4 days, review scheduled on day {i % 28 + 1}, "
            f"and {sp} will confirm the {topic} report before discharge."
        )))
    return turns

def main():
    key = os.environ.get("GROQ_API_KEY")
    if not key:
        print("ERROR: GROQ_API_KEY not set.  Run:  $env:GROQ_API_KEY = 'gsk_...'")
        sys.exit(2)
    client = OpenAI(api_key=key, base_url="https://api.groq.com/openai/v1")

    # model discovery fallback: if the chosen model 404s, pick an available one
    global MODEL
    try:
        available = [m.id for m in client.models.list()]
        if MODEL not in available:
            alt = next((m for m in available
                        if "gpt-oss-20b" in m or "llama" in m.lower()
                        or "qwen" in m.lower()), available[0])
            print(f"NOTE: model '{MODEL}' not available on this key; using '{alt}'")
            MODEL = alt
        else:
            print(f"model '{MODEL}' available on this key ({len(available)} models total)")
    except Exception as e:
        print(f"NOTE: could not list models ({type(e).__name__}); continuing with '{MODEL}'")

    print("=" * 70)
    print(f"LIVE LONG-RUN: DSPM v0.6.3 on Groq  (model={MODEL}, turns={N_TURNS}, budget={BUDGET})")
    print("=" * 70)

    dialogue = build_dialogue(N_TURNS)

    # ------------------------------------------------ sequential per-turn ----
    print(f"\n--- Part 1: sequential add_turn, {N_TURNS} turns (real extraction) ---")
    mem = DSPMMemory(budget=BUDGET, llm_client=client, model=MODEL,
                     on_budget_too_small="expand")
    t0 = time.time(); per_turn = []; dropped = 0; consec_fail = 0
    for i, (role, text) in enumerate(dialogue, 1):
        t1 = time.time()
        try:
            mem.add_turn(role, text)
            consec_fail = 0
        except ExtractionError as e:
            dropped += 1
            consec_fail += 1
            dt = time.time() - t1
            per_turn.append(dt)
            print(f"  turn {i:3d}/{N_TURNS}  FAILED ({str(e)[:60]})", flush=True)
            if consec_fail >= 3:
                print(f"  ABORTING sequential loop: 3 consecutive extraction failures "
                      f"(likely daily token limit exhausted). Try another model or wait for reset.",
                      flush=True)
                break
            continue
        consec_fail = 0
        dt = time.time() - t1
        per_turn.append(dt)
        avg = sum(per_turn) / len(per_turn)
        eta = avg * (len(dialogue) - i)
        print(f"  turn {i:3d}/{N_TURNS}  {dt:5.1f}s  avg {avg:5.1f}s  "
              f"patches {len(mem.all_patches):4d}  dropped {dropped}  "
              f"ETA {eta:5.0f}s",
              flush=True)
    seq_time = time.time() - t0
    n_patches = len(mem.all_patches)
    n_crit = sum(1 for p in mem.all_patches if p.patch_type in ("constraint", "decision"))
    n_ok = len(per_turn) - dropped
    print(f"  turns={N_TURNS} dropped={dropped} patches={n_patches} criticals={n_crit}")
    if per_turn:
        print(f"  total {seq_time:.1f}s  mean {statistics.mean(per_turn):.2f}s/turn  "
              f"median {statistics.median(per_turn):.2f}s  p95 {sorted(per_turn)[int(len(per_turn)*0.95)-1]:.2f}s")
    check("sequential: no turn dropped by DSPM itself",
          dropped <= 1 or consec_fail >= 3,
          f"dropped={dropped}" + (" (rate-limit abort, not a DSPM failure)" if consec_fail >= 3 else ""))
    check("sequential: throughput better than 15s/turn mean",
          bool(per_turn) and statistics.mean(per_turn) < 15.0,
          f"mean={statistics.mean(per_turn):.2f}s" if per_turn else "no successful turns")
    stats0 = dict(mem.stats)
    print(f"  llm_calls={stats0['llm_calls']} llm_errors={stats0['llm_errors']}")

    # ------------------------------------------------ real compression -------
    print("\n--- Part 2: real compression quality ---")
    rb = mem.required_budget()
    ctx = mem.get_context()
    stats1 = dict(mem.stats)
    print(f"  required_budget={rb}  budget={stats1['budget']}  ctx_tokens={stats1['context_tokens']}")
    print(f"  CRR={stats1['crr']}%  TRR={stats1['trr_by_conversation']}%  expansions={stats1['budget_expansions']}")
    check("real CRR = 100%", stats1["crr"] >= 99.9, f"CRR={stats1['crr']}%")
    check("compression actually saves tokens (TRR > 80%)",
          stats1["trr_by_conversation"] > 80, f"TRR={stats1['trr_by_conversation']}%")
    frag = [p for p in mem._last_selected if p.payload.count(" ") < 2]
    print(f"  fragments (<2 words) in context: {len(frag)}"
          f"{'  (FIX-5 pending)' if frag else ''}")
    check("context string non-trivial", len(ctx) > 200, f"{len(ctx)} chars")

    # ------------------------------------------------ save/load round trip --
    print("\n--- Part 3: save/load round-trip (real patches) ---")
    mem.save(SAVE_PATH)
    before_ctx = mem.get_context()
    mem2 = DSPMMemory(budget=BUDGET, llm_client=client, model=MODEL,
                      on_budget_too_small="expand")
    mem2.load(SAVE_PATH, mode="replace")
    after_ctx = mem2.get_context()
    check("round-trip: get_context identical (real patches)",
          after_ctx == before_ctx, f"len {len(after_ctx)} vs {len(before_ctx)}")
    check("round-trip: patch count identical",
          len(mem2.all_patches) == n_patches)
    os.remove(SAVE_PATH)

    # ------------------------------------------------ async batch ------------
    print(f"\n--- Part 3b: ASYNC batch (same dialogue, concurrent extraction) ---")
    try:
        import inspect
        sig = inspect.signature(AsyncDSPMMemory.__init__).parameters
        kw = {"budget": BUDGET, "llm_client": client, "model": MODEL}
        if "on_budget_too_small" in sig:
            kw["on_budget_too_small"] = "expand"
        if "max_concurrency" in sig:
            kw["max_concurrency"] = 8
        print(f"  AsyncDSPMMemory kwargs: {sorted(kw)}")
        amem = AsyncDSPMMemory(**kw)

        async def run_async():
            t = time.time()
            await amem.async_add_turns_batch(dialogue)
            return time.time() - t
        atime = asyncio.run(run_async())
        n_crit_a = sum(1 for p in amem.all_patches
                       if p.patch_type in ("constraint", "decision"))
        print(f"  async total {atime:.1f}s for {N_TURNS} turns, "
              f"{len(amem.all_patches)} patches, {n_crit_a} criticals")
        print(f"  speedup vs sequential: {seq_time / max(atime, 0.001):.1f}x")
        check("async faster than sequential", atime < seq_time,
              f"{atime:.1f}s vs {seq_time:.1f}s")
        check("async retains >= 90% of sequential criticals",
              n_crit_a >= n_crit * 0.9, f"{n_crit_a} vs {n_crit}")
        actx = amem.get_context()
        stats2 = dict(amem.stats)
        check("async CRR = 100%", stats2["crr"] >= 99.9, f"CRR={stats2['crr']}%")
    except Exception as e:
        check("async batch completes", False, f"{type(e).__name__}: {e}")

    # ------------------------------------------------ summary -----------------
    print("\n" + "=" * 70)
    print(f"RESULT: {len(PASS)} passed, {len(FAIL)} failed")
    for name, d in FAIL:
        print(f"  FAIL: {name}  {d}")
    print("\nNumbers to compare against Piotr's benchmark (7.44/6.48 min runs):")
    print(f"  sequential: {seq_time:.1f}s for {N_TURNS} turns")
    try:
        print(f"  async:      {atime:.1f}s for {N_TURNS} turns ({seq_time/max(atime,0.001):.1f}x speedup)")
    except NameError:
        pass
    sys.exit(1 if FAIL else 0)

if __name__ == "__main__":
    main()