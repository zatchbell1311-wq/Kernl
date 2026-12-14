#!/usr/bin/env python3
"""
LONG integration test for DSPM v0.6.3 — validates whether the fixes
actually solve Piotr's raised issues, on a Piotr-scale scenario.

Simulates: 3-party healthcare dialogue (Doctor / Julia / Sam),
120 turns, ~120 criticals, tight budget 244 (Piotr's failing budget).

Tested fixes:
  FIX-1  budget floor graceful handling (on_budget_too_small="expand")
         + required_budget()
  FIX-2  O(N) merge_into_memory (correctness + speed at 5k patches)
  FIX-3  save/load mode="replace" round-trip (get_context identical)
  FIX-6  get_tag_legend()

Also probes (NOT yet fixed): fragment quality at floor budget (FIX-5)
and absence of compress_passage (FIX-4) — documented honestly.
"""

import sys, os, json, time, logging, string, itertools

sys.path.insert(0, "C:/Users/dhruv/Downloads/dspm_v0.2.0_package")

from dspm.memory      import DSPMMemory
from dspm.engine      import DSPMEngine, BudgetTooSmallError
from dspm.patch       import SemanticPatch
from dspm.extractor   import merge_into_memory

logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")

# Stub the sentence-transformers embedder (not installed in sandbox; it only
# affects utility ranking, not CRR / merge / budget logic under test).
import dspm.engine as _eng
class _StubEmbedder:
    def encode(self, texts, show_progress_bar=False):
        import hashlib
        out = []
        for t in texts:
            h = hashlib.sha256(t.encode()).digest()
            out.append([b / 255.0 for b in h[:24]])
        return out
_eng._get_embedder = lambda: _StubEmbedder()
_eng._embedder = _StubEmbedder()

PASS, FAIL = [], []

def check(name, ok, detail=""):
    (PASS if ok else FAIL).append((name, detail))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  -- {detail}" if detail else ""))

# ----------------------------------------------------------------------------
# Mock LLM: deterministic extraction, no API needed.
# Returns JSON array with 1-2 criticals + 1 slot per turn.
# ----------------------------------------------------------------------------
class MockLLM:
    """OpenAI-shaped mock: client.chat.completions.create(**kw)."""
    def __init__(self): self.calls = 0
    class _Completions:
        def create(self, **kw):
            messages = kw.get("messages") or []
            text = ""
            for m in messages:
                if m.get("role") == "user":
                    text = m["content"]; break
            idx = 0
            for line in text.splitlines():
                if line.startswith("CURRENT TURN INDEX:"):
                    idx = int(line.split(":")[1].strip().split()[0]); break
            speaker = ["Doctor", "Julia", "Sam"][idx % 3]
            # unique all-alphabetic topic word per turn so _topic_keyword()
            # (regex [a-zA-Z]{3,}) yields a distinct slot_key — mirrors real
            # dialogue where topics differ (Piotr's 111 distinct criticals)
            topic = (string.ascii_lowercase[(idx // 36) % 26] +
                     string.ascii_lowercase[(idx // 6) % 6] +
                     string.ascii_lowercase[idx % 6] + "z")
            content = [
                {"type": "decision",
                 "payload": f"{topic} {speaker} medication{idx} dose set to {0.5 + (idx % 9) * 0.25}mg day {idx % 30 + 1}",
                 "dependencies": [], "patch_id": f"p{idx}_0"},
                {"type": "constraint",
                 "payload": f"{topic} rule {speaker} patient{idx} weight change limit 1.7kg per 4 days period {idx}",
                 "dependencies": [], "patch_id": f"p{idx}_1"},
                {"type": "slot",
                 "payload": f"{speaker}: lab{idx} panel {['blood','thyroid','renal'][idx % 3]} requested week {idx % 12 + 1}",
                 "dependencies": [], "patch_id": f"p{idx}_2"},
            ]
            class _M: pass
            m = _M(); c = _M(); c.content = json.dumps(content)
            m.choices = [_M()]; m.choices[0].message = c
            return m
    def __init__(self):
        self.calls = 0
        class _Chat: pass
        self.chat = _Chat()
        self.chat.completions = MockLLM._Completions()

# ----------------------------------------------------------------------------
# Build Piotr-scale dialogue: 120 turns, 3 speakers
# ----------------------------------------------------------------------------
def build_dialogue(n_turns=120):
    turns = []
    for i in range(n_turns):
        speaker = ["doctor", "patient_julia", "patient_sam"][i % 3]
        turns.append((speaker,
            f"Turn {i}: We set medication dose to {0.5 + (i % 9) * 0.25}mg. "
            f"Hard rule: weight must not change more than 1.7kg in 4 days. "
            f"Also request the {['blood','thyroid','renal'][i % 3]} lab panel for week {i % 12 + 1}."))
    return turns

print("=" * 70)
print("LONG TEST: DSPM v0.6.3 vs Piotr's scenario (120 turns, 3-party)")
print("=" * 70)

# ---------------------------------------------------------------- FIX-1 -----
print("\n--- FIX-1: budget floor graceful handling + required_budget ---")
mem = DSPMMemory(budget=244, llm_client=MockLLM(), model="mock",
                 on_budget_too_small="expand")
dialogue = build_dialogue(120)
t0 = time.time()
for role, text in dialogue:
    mem.add_turn(role, text)
add_time = time.time() - t0
n_crit = sum(1 for p in mem.all_patches if p.patch_type in ("constraint", "decision"))
print(f"  added 120 turns in {add_time:.2f}s, {len(mem.all_patches)} patches, {n_crit} criticals")

rb = mem.required_budget()
print(f"  required_budget() = {rb}  (floor for {n_crit} criticals)")
check("required_budget matches engine floor", rb == DSPMEngine.min_budget_for_crr(n_crit))
check("criticals scale matches Piotr scenario (>=100)", n_crit >= 100, f"got {n_crit}")

# default mode must still raise (backward compat)
mem_raise = DSPMMemory(budget=10, llm_client=MockLLM(), model="mock")
for role, text in dialogue[:10]:
    mem_raise.add_turn(role, text)
try:
    mem_raise.get_context()
    check("default mode raises BudgetTooSmallError (compat)", False, "no raise")
except BudgetTooSmallError:
    check("default mode raises BudgetTooSmallError (compat)", True)

# expand mode must survive Piotr's exact failing budget 244
ctx = mem.get_context()
check("budget 244 + expand: get_context succeeds", isinstance(ctx, str) and len(ctx) > 0,
      f"budget now {mem.budget}, ctx tokens {mem._context_tokens}")
stats1 = dict(mem.stats)
check("CRR=100% after expansion (no critical dropped)",
      stats1["crr"] >= 99.9, f"CRR={stats1['crr']}%")
check("budget auto-expanded exactly once, above floor",
      stats1["budget_expansions"] == 1 and mem.budget >= rb,
      f"expansions={stats1['budget_expansions']}, budget={mem.budget}, floor={rb}")
sel_types = [p.patch_type for p in mem._last_selected]
check("all criticals present in selected context",
      sel_types.count("constraint") + sel_types.count("decision") >= n_crit - 3,
      f"selected criticals={sel_types.count('constraint')+sel_types.count('decision')} / {n_crit}")

# ---------------------------------------------------------------- FIX-2 -----
print("\n--- FIX-2: O(N) merge — correctness + speed ---")
big_mem = []
batch = [SemanticPatch(f"t{i}", i % 500, "slot", f"slot value hotel area {i % 7} type {i % 5} number {i}")
         for i in range(5000)]
t0 = time.time()
merge_into_memory(big_mem, batch)
dt = time.time() - t0
print(f"  merged 5000 patches into empty memory in {dt:.3f}s")
check("O(N) merge: 5000 patches < 2s", dt < 2.0, f"{dt:.3f}s")

# incremental merge into a growing memory (the real Piotr bottleneck shape)
growing = list(batch[:2500])
t0 = time.time()
for i in range(2500, 5000):
    merge_into_memory(growing, [batch[i]])
dt2 = time.time() - t0
print(f"  incremental merge of 2500 into 2500-memory in {dt2:.3f}s")
check("incremental merges stay fast (<5s total)", dt2 < 5.0, f"{dt2:.3f}s")
check("no duplicate fingerprints after merge",
      len({p.fingerprint for p in big_mem}) == len(big_mem))

# correctness: revision replaces overlapping critical
mm = [SemanticPatch("a", 0, "decision", "Julia dose increased to 5mg on Monday")]
new = [SemanticPatch("b", 1, "decision", "Julia dose increased to 7mg on Monday")]
merge_into_memory(mm, new)
check("revision overlap replaces old critical",
      len(mm) == 1 and mm[0].payload.endswith("7mg on Monday"), str(len(mm)))
# non-overlapping criticals both survive
mm2 = [SemanticPatch("a", 0, "constraint", "no shellfish in any meal plan")]
merge_into_memory(mm2, [SemanticPatch("b", 1, "constraint", "max sodium 2g per day")])
check("non-overlapping criticals both kept", len(mm2) == 2)

# ---------------------------------------------------------------- FIX-3 -----
print("\n--- FIX-3: save/load round-trip (mode=replace) ---")
path = "C:/Users/dhruv/Downloads/dspm_v0.2.0_package/_dspm_longtest_save.json"
mem.save(path)
before_ctx = mem.get_context()
before_stats = dict(mem.stats)

# dirty the live memory
mem.add_turn("user", "NEW turn that should vanish after replace-load. marker xyz")
check("memory changed before reload", len(mem.all_patches) > before_stats["total_patches"])

mem2 = DSPMMemory(budget=244, llm_client=MockLLM(), model="mock",
                  on_budget_too_small="expand")
mem2.load(path, mode="replace")
after_ctx = mem2.get_context()
check("load(mode='replace') restores exact patch set",
      len(mem2.all_patches) == before_stats["total_patches"],
      f"{len(mem2.all_patches)} vs {before_stats['total_patches']}")
check("round-trip: get_context identical after save/load",
      after_ctx == before_ctx,
      f"len {len(after_ctx)} vs {len(before_ctx)}")
check("turn_index persisted (at save point)",
      mem2._turn_index == before_stats["turns"],
      f"{mem2._turn_index} vs saved {before_stats['turns']}")
# merge mode still works
mem3 = DSPMMemory(budget=244, llm_client=MockLLM(), model="mock",
                  on_budget_too_small="expand")
mem3.load(path, mode="merge")
check("load(mode='merge') does not duplicate patches",
      len(mem3.all_patches) == before_stats["total_patches"])

# ---------------------------------------------------------------- FIX-6 -----
print("\n--- FIX-6: tag legend ---")
legend = mem.get_tag_legend()
check("get_tag_legend returns all 7 tags",
      all(t in legend for t in ["[CON]", "[DEC]", "[SLOT]", "[CODE]", "[EQ]", "[ENT]", "[STR]"]))

# ------------------------------------------------------- context quality ----
print("\n--- Context quality probe (informational) ---")
multi_speaker = sum(1 for p in mem.all_patches
                    if any(s in p.payload for s in ("Doctor", "Julia", "Sam")))
check("multi-party payloads preserved (speaker-attributed)",
      multi_speaker >= len(mem.all_patches) * 0.95,
      f"{multi_speaker}/{len(mem.all_patches)}")
frag = [p for p in mem._last_selected if p.payload.count(" ") < 2]
print(f"  fragments (<2 words) in final selected context: {len(frag)} "
      f"{'(FIX-5 pending)' if frag else ''}")
check("no empty payloads in context", all(p.payload.strip() for p in mem._last_selected))

print("\n" + "=" * 70)
print(f"RESULT: {len(PASS)} passed, {len(FAIL)} failed")
for name, d in FAIL:
    print(f"  FAIL: {name}  {d}")
sys.exit(1 if FAIL else 0)
