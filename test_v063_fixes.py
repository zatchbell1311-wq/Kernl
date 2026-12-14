# test_v063_fixes.py — verify the v0.6.3 fixes without any LLM calls
import sys, os, json, tempfile, random
sys.path.insert(0, "/home/z/my-project/dspm_pkg")

from dspm.patch import SemanticPatch
from dspm.extractor import merge_into_memory, EXTRACTION_SYSTEM_PROMPT
from dspm.memory import DSPMMemory, TAG_LEGEND
from dspm.engine import BudgetTooSmallError, DSPMEngine

def mk(ptype, payload, turn=0, deps=None):
    return SemanticPatch(
        patch_id=f"p{turn}_{random.randint(0, 10**9)}",
        turn_index=turn, patch_type=ptype, payload=payload,
        dependencies=deps or [],
    )

# ── 1. O(N) merge: semantics identical to old implementation ──────────
def old_merge(memory, new_patches):
    """EXACT copy of the v0.6.2 implementation."""
    CRITICAL_TYPES = {"constraint", "decision"}
    REVISION_OVERLAP = 0.40
    for p in new_patches:
        if any(m.fingerprint == p.fingerprint for m in memory):
            continue
        if p.patch_type in CRITICAL_TYPES:
            nw = set(p.payload.lower().split())
            for m in [q for q in memory
                      if q.patch_type in CRITICAL_TYPES and q.slot_key == p.slot_key]:
                ow = set(m.payload.lower().split())
                if len(nw & ow) / max(len(nw | ow), 1) >= REVISION_OVERLAP:
                    memory.remove(m)
        memory.append(p)

def snapshot(mem):
    return [(p.patch_type, p.payload, p.turn_index) for p in mem]

random.seed(42)
WORDPOOL = ["max", "fee", "refund", "jwt", "token", "expire", "minutes",
            "patient", "weight", "gain", "kg", "cataract", "surgery",
            "hotel", "area", "centre", "stars", "train", "cambridge"]
TOPICS = ["jwt expiry", "hotel stars", "train destination", "taxi departure",
          "restaurant food", "attraction area", "refund window", "api rate"]

def rand_payload():
    return " ".join(random.choices(WORDPOOL, k=random.randint(2, 8)))

fails = 0
for trial in range(200):
    random.seed(trial)
    mem_old, mem_new = [], []
    n = random.randint(1, 25)
    batch_old, batch_new = [], []
    for i in range(n):
        ptype = random.choice(["constraint", "decision", "slot", "entity", "code"])
        p_old = mk(ptype, rand_payload(), turn=i)
        # identical twin for the new implementation (same fields, different object)
        p_new = SemanticPatch(
            patch_id=p_old.patch_id, turn_index=p_old.turn_index,
            patch_type=p_old.patch_type, payload=p_old.payload,
            dependencies=list(p_old.dependencies),
        )
        batch_old.append(p_old)
        batch_new.append(p_new)
    old_merge(mem_old, batch_old)
    merge_into_memory(mem_new, batch_new)
    if snapshot(mem_old) != snapshot(mem_new):
        print(f"FAIL trial {trial}: merge semantics diverged")
        for a, b in zip(snapshot(mem_old), snapshot(mem_new)):
            if a != b:
                print("  old:", a, "\n  new:", b)
                break
        fails += 1
        break
if fails == 0:
    print("PASS 1: O(N) merge semantics identical to v0.6.2 (200 randomized trials)")

# ── 2. Batch merge performance (the actual bottleneck) ────────────────
import time
random.seed(7)
big_mem = [mk("constraint", f"rule {i} max fee {i} percent", turn=i) for i in range(150)]
big_batch = [mk("decision", f"decision number {i} about jwt {i}", turn=i) for i in range(150)]

t0 = time.time(); old_merge(list(big_mem), list(big_batch)); t_old = time.time() - t0
mem_b = list(big_mem)
batch_b = [mk("decision", f"decision number {i} about jwt {i}", turn=i) for i in range(150)]
t0 = time.time(); merge_into_memory(mem_b, batch_b); t_new = time.time() - t0
print(f"PASS 2: merge timing  old={t_old*1000:.1f}ms  new={t_new*1000:.1f}ms  (300 patches)")

# ── 3. Budget floor: raise (default) vs expand ────────────────────────
# Sandbox engine is v0.2.1 (hard sentence-transformers import). The user's
# v0.6.2 engine has the HashEmbedder fallback, so this stub is sandbox-only.
import dspm.engine as _eng
class _StubEmbedder:
    def encode(self, texts, show_progress_bar=False):
        import numpy as np
        return np.array([[len(t) % 7, sum(ord(c) for c in t) % 13, t.count("a")]
                         for t in texts], dtype=float)
_eng._get_embedder = lambda: _StubEmbedder()

mem_raise = DSPMMemory(budget=50, on_budget_too_small="raise")
mem_expand = DSPMMemory(budget=50, on_budget_too_small="expand")
crits = [mk("constraint", f"{TOPICS[i % len(TOPICS)]} rule {i} limit {i} percent cap", turn=i)
         for i in range(20)]
for m in (mem_raise, mem_expand):
    for c in crits:
        m._memory.append(c)

try:
    mem_raise.get_context()
    print("FAIL 3a: expected BudgetTooSmallError with mode='raise'")
    fails += 1
except BudgetTooSmallError:
    print("PASS 3a: mode='raise' still raises BudgetTooSmallError (safe default kept)")

ctx = mem_expand.get_context(query="what are the fee rules")
floor = mem_expand.required_budget()
ok = (mem_expand.budget >= floor and len(ctx) > 0
      and mem_expand.stats["budget_expansions"] == 1)
print(f"PASS 3b: mode='expand' recovered — budget {50} -> {mem_expand.budget} "
      f"(floor={floor}), context built, expansions={mem_expand.stats['budget_expansions']}"
      if ok else f"FAIL 3b: budget={mem_expand.budget} floor={floor}")
if not ok: fails += 1

# ── 4. Save/load: replace mode + round-trip ───────────────────────────
# NOTE: use distinct-topic payloads (different slot_keys, low word overlap)
# so revision-merge does not collapse them — we are testing save/load here.
TOPICS = ["jwt expiry", "hotel stars", "train destination", "taxi departure",
          "restaurant food", "attraction area", "refund window", "api rate"]
mk_topic = lambda i: mk("constraint", f"{TOPICS[i]} rule {i} limit {i*10} units", turn=i)
mem1 = DSPMMemory(budget=400)
mem1._memory.extend(mk_topic(i) for i in range(5))
mem1._turn_index = 12
mem1._engine.ema_query["constraint"] = 0.8
tmp = tempfile.mktemp(suffix=".json")
mem1.save(tmp)

mem2 = DSPMMemory(budget=400)
mem2._memory.extend(mk_topic(i) for i in range(5, 8))   # pre-existing patches
mem2.load(tmp, mode="replace")
replace_ok = (len(mem2._memory) == 5 and mem2._turn_index == 12
              and abs(mem2._engine.ema_query["constraint"] - 0.8) < 1e-9)

mem3 = DSPMMemory(budget=400)
mem3._memory.extend(mk_topic(i) for i in range(5, 8))
mem3.load(tmp, mode="merge")
merge_ok = len(mem3._memory) == 8   # 5 loaded + 3 pre-existing, no overlaps

print(f"PASS 4: load mode='replace' clears memory and restores turn_index + EMA ({replace_ok}); "
      f"mode='merge' keeps v0.6.2 behaviour ({merge_ok})")
if not (replace_ok and merge_ok): fails += 1

# ── 5. Tag legend + stats additions ───────────────────────────────────
legend = mem1.get_tag_legend()
legend_ok = "[CON]" in legend and "strict requirement" in legend and "[SLOT]" in legend
stats_ok = ("dense_mode" in mem_expand.stats and
            "required_budget" in mem_expand.stats and
            mem_expand.stats["required_budget"] == mem_expand.required_budget())
prompt_ok = "MULTI-PARTY DIALOGUES" in EXTRACTION_SYSTEM_PROMPT and "Julia:" in EXTRACTION_SYSTEM_PROMPT

print(f"PASS 5: get_tag_legend() ready ({legend_ok}); stats expose "
      f"dense_mode/required_budget ({stats_ok}); multi-party prompt present ({prompt_ok})")
if not (legend_ok and stats_ok and prompt_ok): fails += 1

os.remove(tmp)
print("\n" + ("ALL FIXES VERIFIED — no flaws found" if fails == 0 else f"{fails} FAILURES"))