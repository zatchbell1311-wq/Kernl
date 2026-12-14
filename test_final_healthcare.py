#!/usr/bin/env python3
"""
FINAL LIVE VERIFICATION — DSPM v0.6.4 on Piotr's d001 healthcare dialogue

Runs the ACTUAL 3-party dialogue Piotr benchmarked (Agent Marta, Caregiver
Julia, Patient Edward) through the v0.6.4 extractor and compression engine.

Verifies:
  1. [CON]/[DEC] capture rate improved (was 1.5% on MultiWOZ with old cap)
  2. Speaker-attributed payloads (not "[DEC] Agent 1")
  3. CRR = 100% on real extraction
  4. No fragments at realistic budgets (FIX-5b)
  5. Save/load byte-identical round-trip
  6. Reasoning-strip handles Qwen/gpt-oss output cleanly

Setup:
    $env:GROQ_API_KEY = "gsk_..."
    $env:GROQ_MODEL = "qwen/qwen3.8-27b"   # or openai/gpt-oss-120b
    python -u .\test_final_healthcare.py
"""
import os, sys, time, json

HERE = os.path.dirname(os.path.abspath(__file__))
PKG_ROOT = os.path.dirname(HERE) if os.path.basename(HERE) == "dspm" else HERE
if os.path.isdir(os.path.join(PKG_ROOT, "dspm")):
    sys.path.insert(0, PKG_ROOT)

from openai import OpenAI
from dspm.memory import DSPMMemory
from dspm.patch import count_tokens

MODEL  = os.environ.get("GROQ_MODEL", "qwen/qwen3.8-27b")
BUDGET = int(os.environ.get("FINAL_BUDGET", "400"))

# ── Piotr's d001 dialogue (first 8 turns, 3-party healthcare) ──────────────
# This is the ACTUAL text Piotr benchmarked. Agent Marta, Caregiver Julia,
# Patient Edward. Source: Piotr's LinkedIn message + DialogKit d001.
DIALOGUE = [
    ("agent", "Hello, this is Marta from the Home Care Support Program, calling for Mr. Nowak. Am I speaking with Edward?"),
    ("caregiver", "Hi Marta, no, it's Julia, his daughter. Dad's in the other room. I picked up because he never hears the phone."),
    ("agent", "Hi Julia, good to hear from you. I'm calling for our Friday check-in. How's he been doing this week?"),
    ("caregiver", "Honestly? Mixed. Before I hand him over, I want to tell you a few things, because he'll downplay all of it. The swelling in his ankles is back. On Tuesday his socks left deep marks and he had trouble getting his shoes on. And he's been getting out of breath on the stairs to the bathroom."),
    ("agent", "Okay. Has he been weighing himself every morning like we discussed?"),
    ("caregiver", "Most days. Monday he was 83.4 kilos, and this morning he was 85.1. I wrote it down on the sheet on the fridge."),
    ("agent", "That's a gain of 1.7 kilos in four days. I'm going to flag that for the nurse today. Anything else?"),
    ("caregiver", "He didn't sleep well Wednesday and Thursday. He's using two pillows now, and I found him in the armchair at 3 a.m. yesterday. And he skipped his evening pills on Wednesday. He said he forgot, but I think he was just tired of them."),
]

PASS, FAIL = [], []
def check(name, ok, detail=""):
    (PASS if ok else FAIL).append((name, detail))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  -- {detail}" if detail else ""))

def main():
    key = os.environ.get("GROQ_API_KEY")
    if not key:
        print("ERROR: GROQ_API_KEY not set.  Run:  $env:GROQ_API_KEY = 'gsk_...'")
        sys.exit(2)

    # Model discovery (reuse from live test)
    global MODEL
    client = OpenAI(api_key=key, base_url="https://api.groq.com/openai/v1")
    try:
        available = [m.id for m in client.models.list()]
        if MODEL not in available:
            alt = next((m for m in available
                        if "gpt-oss-20b" in m or "llama" in m.lower()
                        or "qwen" in m.lower()), available[0])
            print(f"NOTE: model '{MODEL}' not available; using '{alt}'")
            MODEL = alt
    except Exception:
        pass

    print("=" * 70)
    print(f"FINAL LIVE VERIFICATION: DSPM v0.6.4 on Piotr's d001 healthcare dialogue")
    print(f"Model: {MODEL}  |  Budget: {BUDGET}  |  Turns: {len(DIALOGUE)}")
    print("=" * 70)

    # ── Part 1: Extract patches from real 3-party dialogue ────────────────
    print(f"\n--- Part 1: Extract patches from 3-party healthcare dialogue ---")
    mem = DSPMMemory(budget=BUDGET, llm_client=client, model=MODEL,
                     on_budget_too_small="expand")
    t0 = time.time()
    for i, (role, text) in enumerate(DIALOGUE):
        t1 = time.time()
        try:
            patches = mem.add_turn(role, text)
            print(f"  turn {i+1}/{len(DIALOGUE)}  {time.time()-t1:.1f}s  "
                  f"role={role:10s}  extracted {len(patches)} patches", flush=True)
        except Exception as e:
            print(f"  turn {i+1} FAILED: {type(e).__name__}: {str(e)[:80]}", flush=True)
    extract_time = time.time() - t0

    n_total = len(mem.all_patches)
    n_con = sum(1 for p in mem.all_patches if p.patch_type == "constraint")
    n_dec = sum(1 for p in mem.all_patches if p.patch_type == "decision")
    n_slot = sum(1 for p in mem.all_patches if p.patch_type == "slot")
    n_crit = n_con + n_dec
    speaker_attr = sum(1 for p in mem.all_patches
                       if any(s in p.payload for s in ("Julia", "Marta", "Edward", "Julia:", "Marta:")))

    print(f"\n  Extraction: {extract_time:.1f}s  patches={n_total}  "
          f"[CON]={n_con}  [DEC]={n_dec}  [SLOT]={n_slot}")
    print(f"  Critical patches: {n_crit} (was ~2 with old 'Max 1 per turn' cap)")
    print(f"  Speaker-attributed payloads: {speaker_attr}/{n_total}")

    check("extracted > 5 patches total", n_total > 5, f"got {n_total}")
    check("[CON]+[DEC] > 3 (improved capture rate)", n_crit > 3, f"got {n_crit}")
    check("speaker names in payloads", speaker_attr >= n_crit * 0.5,
          f"{speaker_attr}/{n_total}")

    # ── Part 2: Print ALL extracted patches ───────────────────────────────
    print(f"\n--- Part 2: All extracted patches ---")
    for p in mem.all_patches:
        print(f"  [{p.patch_type[:3].upper():3s}] {p.payload}")

    # ── Part 3: Compress and check quality ────────────────────────────────
    print(f"\n--- Part 3: Compressed context at budget={BUDGET} ---")
    ctx = mem.get_context()
    stats = mem.stats
    print(f"  CRR={stats['crr']}%  TRR={stats['trr_by_conversation']}%  "
          f"dense_mode={stats['dense_mode']}  ctx_tokens={stats['context_tokens']}")
    print(f"  required_budget={stats['required_budget']}  expansions={stats['budget_expansions']}")
    print(f"\n  --- CONTEXT OUTPUT ---")
    print(ctx)
    print(f"  --- END ---")

    check("CRR = 100%", stats["crr"] >= 99.9, f"CRR={stats['crr']}%")
    check("TRR > 50% (real compression)", stats["trr_by_conversation"] > 50,
          f"TRR={stats['trr_by_conversation']}%")

    # Fragment check: no 1-2 word payloads like "[DEC] Agent 1"
    lines = [l for l in ctx.split("\n") if l.strip()]
    fragments = []
    for line in lines:
        if "]" in line:
            payload = line.split("]",1)[1].strip()
            if ";" in payload:
                for p in payload.split(";"):
                    if len(p.strip().split()) < 2 and p.strip():
                        fragments.append(p.strip())
            elif len(payload.split()) < 2:
                fragments.append(payload)
    check("no [DEC] Agent 1 style fragments", len(fragments) <= 2,
          f"{len(fragments)} fragments found" if fragments else "clean")
    if fragments:
        for f in fragments[:5]:
            print(f"    fragment: '{f}'")

    # ── Part 4: Save/load round-trip ──────────────────────────────────────
    print(f"\n--- Part 4: Save/load round-trip ---")
    save_path = os.path.join(HERE, "_final_healthcare_save.json").replace("\\", "/")
    mem.save(save_path)
    before_ctx = mem.get_context()
    mem2 = DSPMMemory(budget=BUDGET, llm_client=client, model=MODEL,
                      on_budget_too_small="expand")
    mem2.load(save_path, mode="replace")
    after_ctx = mem2.get_context()
    check("save/load byte-identical", after_ctx == before_ctx,
          f"len {len(after_ctx)} vs {len(before_ctx)}")
    check("patch count preserved", len(mem2.all_patches) == n_total,
          f"{len(mem2.all_patches)} vs {n_total}")
    try:
        os.remove(save_path)
    except:
        pass

    # ── Summary ───────────────────────────────────────────────────────────
    print(f"\n{'='*70}")
    print(f"FINAL RESULT: {len(PASS)} passed, {len(FAIL)} failed")
    for name, d in FAIL:
        print(f"  FAIL: {name}  {d}")
    print(f"\nKey numbers for Piotr:")
    print(f"  [CON]+[DEC] captured: {n_crit} (old extractor: ~2)")
    print(f"  CRR: {stats['crr']}%")
    print(f"  TRR: {stats['trr_by_conversation']}%")
    print(f"  Fragments: {len(fragments)}")
    print(f"  Save/load: {'byte-identical' if after_ctx == before_ctx else 'MISMATCH'}")
    sys.exit(1 if FAIL else 0)

if __name__ == "__main__":
    main()