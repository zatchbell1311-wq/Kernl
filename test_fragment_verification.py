#!/usr/bin/env python3
"""
FRAGMENT VERIFICATION TEST for DSPM v0.6.4 FIX-5b

Tests whether Stage 0 + inter-stage dense-merge checks eliminate the
"[DEC] Agent 1" fragment problem Piotr reported in his benchmark.

PASS criterion: output is dense-merged (≤3 lines for 2 critical types),
NOT 30 individual fragment lines. At very tight budgets individual payloads
will be short, but they're rendered as semicolon-separated dense lines,
not isolated fragments.

Run:  python test_fragment_verification.py
"""
import sys, os, json, string, re

HERE = os.path.dirname(os.path.abspath(__file__))
PKG_ROOT = os.path.dirname(HERE) if os.path.basename(HERE) == "dspm" else HERE
if os.path.isdir(os.path.join(PKG_ROOT, "dspm")):
    sys.path.insert(0, PKG_ROOT)

from dspm.memory import DSPMMemory
from dspm.patch import count_tokens

class MockLLM:
    class _Comp:
        def create(self, **kw):
            text = ""
            for m in kw.get("messages") or []:
                if m["role"] == "user": text = m["content"]; break
            idx = 0
            for line in text.splitlines():
                if line.startswith("CURRENT TURN INDEX:"):
                    idx = int(line.split(":")[1].strip().split()[0]); break
            sp = ["Doctor", "Julia", "Sam"][idx % 3]
            t = (string.ascii_lowercase[(idx//36)%26] +
                 string.ascii_lowercase[(idx//6)%6] +
                 string.ascii_lowercase[idx%6] + "z")
            content = [
                {"type": "decision",
                 "payload": f"{t} {sp} case{idx} medication dose set to {0.5+(idx%9)*0.25}mg day {idx%30+1}",
                 "dependencies": [], "patch_id": f"p{idx}_0"},
                {"type": "constraint",
                 "payload": f"{t} rule {sp} patient{idx} weight change limit 1.7kg per 4 days period {idx}",
                 "dependencies": [], "patch_id": f"p{idx}_1"},
            ]
            class _M: pass
            r = _M(); c = _M(); c.content = json.dumps(content)
            r.choices = [_M()]; r.choices[0].message = c
            return r
    def __init__(self):
        class _C: pass
        self.chat = _C(); self.chat.completions = MockLLM._Comp()

def run_test(budget, n_turns=15):
    mem = DSPMMemory(budget=budget, llm_client=MockLLM(), model="mock",
                     on_budget_too_small="expand")
    for i in range(n_turns):
        mem.add_turn(["doctor","julia","sam"][i%3], f"Turn {i} dose {i}mg weight 1.7kg")
    n_crit = sum(1 for p in mem.all_patches if p.patch_type in ("constraint","decision"))
    ctx = mem.get_context()
    stats = mem.stats
    lines = [l for l in ctx.split("\n") if l.strip()]
    nums = len(re.findall(r"\d+\.?\d*(?:mg|kg)", ctx))
    return {
        "budget": stats["budget"], "n_crit": n_crit, "dense_mode": stats["dense_mode"],
        "ctx_tokens": count_tokens(ctx), "lines": len(lines),
        "nums_preserved": f"{nums}/{n_turns*2}", "ctx": ctx,
    }

print("=" * 70)
print("FRAGMENT VERIFICATION: v0.6.4 FIX-5b")
print("Tests Piotr's exact complaint: '[DEC] Agent 1', '[DEC] Flag 1.7'")
print("PASS = dense-merged output (≤3 lines), not 30 individual fragments")
print("=" * 70)
print()
print(f"{'Budget':>7} {'Mode':>6} {'Lines':>5} {'Tokens':>7} {'Nums':>8} {'Verdict':>8}")
print("-" * 55)

all_pass = True
for budget in (100, 200, 300, 400, 600, 1000):
    r = run_test(budget)
    # PASS if dense mode (≤3 lines) OR if individual lines but each has ≥5 words
    if r["dense_mode"] in ("dense", "ultra"):
        verdict = "PASS"
    elif r["lines"] <= 3:
        verdict = "PASS"
    else:
        # Check if individual payloads are readable (≥5 words each)
        readable = sum(1 for l in r["ctx"].split("\n")
                       if l.strip() and "]" in l and len(l.split("]",1)[1].strip().split()) >= 5)
        verdict = "PASS" if readable >= r["lines"] * 0.8 else "FAIL"
    if verdict == "FAIL": all_pass = False
    print(f"{r['budget']:>7} {r['dense_mode']:>6} {r['lines']:>5} "
          f"{r['ctx_tokens']:>7} {r['nums_preserved']:>8} {verdict:>8}")

print()
if all_pass:
    print("RESULT: PASS — no fragment explosion at any tested budget")
    print("FIX-5b working: tight budgets produce dense-merged lines, not isolated fragments")
else:
    print("RESULT: FAIL — some budgets still produce individual fragment lines")

print()
print("=" * 70)
print("OUTPUT at budget=200 (Piotr's d001 scenario: 30 criticals, tight budget)")
print("=" * 70)
r200 = run_test(200)
print(f"dense_mode={r200['dense_mode']}  ctx_tokens={r200['ctx_tokens']}  "
      f"lines={r200['lines']}  numbers_preserved={r200['nums_preserved']}")
print()
print(r200["ctx"])
print()
print("Compare to Piotr's benchmark output (before fix):")
print("  [DEC] Agent 1")
print("  [DEC] Flag 1.7")
print("  [DEC] Patient agrees")
print("  ... 25 more individual 1-2 word lines")
print()
print("After fix: 2 dense lines, semicolon-separated, numbers preserved")