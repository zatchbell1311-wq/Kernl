#!/usr/bin/env python3
"""
DSPM on MultiWOZ 2.2 — v6 (fix all_patches attribute access)

FIX from v5:
  v5 called mem.all_patches() — but in v0.2.2 it's a LIST ATTRIBUTE,
  not a method. Error: "'list' object is not callable"

  v6 uses a defensive helper get_patches(mem) that:
    1. Tries mem.all_patches (attribute access)
    2. Falls back to mem.all_patches() (method call)
    3. Falls back to mem.patches if neither works

Run:  python run_dspm_multiwoz_v6.py
"""

import os, sys, json, time, random, traceback, inspect, subprocess
from pathlib import Path
from getpass import getpass
from statistics import mean

# ============================================================
# CONFIG
# ============================================================
MODEL = "qwen/qwen3.8-27b"
BUDGET = 400
MAX_TURNS_PER_CONVO = 8
SLEEP_BETWEEN_TURNS = 2.0
SLEEP_BETWEEN_CONVOS = 4.0
SLEEP_BETWEEN_SR = 2.0
N_CONVERSATIONS = 10
SR_QUESTIONS_PER_CONVO = 2


# ============================================================
# STEP 0 — Install deps
# ============================================================
print("=" * 60)
print("STEP 0 — Install dependencies")
print("=" * 60)

def install(pkg):
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

try:
    import dspm
    print(f"  dspm-memory v{dspm.__version__} already installed")
except ImportError:
    install("dspm-memory")
    import dspm

for pkg, mod in [("datasets", "datasets"),
                 ("openai", "openai"),
                 ("tiktoken", "tiktoken"),
                 ("pandas", "pandas")]:
    try:
        __import__(mod)
    except ImportError:
        install(pkg)
        print(f"  installed {pkg}")

import dspm
from dspm import DSPMMemory
from dspm.patch import count_tokens
import pandas as pd
from openai import OpenAI
print()


# ============================================================
# STEP 1 — Groq key + LLM client
# ============================================================
print("=" * 60)
print("STEP 1 — Groq API key + LLM client")
print("=" * 60)

if not os.environ.get("GROQ_API_KEY"):
    os.environ["GROQ_API_KEY"] = getpass("Paste Groq key (gsk_...): ").strip()
assert os.environ["GROQ_API_KEY"].startswith("gsk_"), "Key must start with gsk_"

os.environ["OPENAI_API_KEY"]  = os.environ["GROQ_API_KEY"]
os.environ["OPENAI_BASE_URL"] = "https://api.groq.com/openai/v1"
os.environ["DSPM_BACKEND"]    = "groq"
os.environ["DSPM_MODEL"]      = MODEL

llm = OpenAI(
    api_key=os.environ["GROQ_API_KEY"],
    base_url="https://api.groq.com/openai/v1"
)

print(f"  Testing connectivity with model: {MODEL}")
r = llm.chat.completions.create(
    model=MODEL,
    messages=[{"role": "user", "content": "Reply with one word: OK"}],
    max_tokens=5,
)
reply = r.choices[0].message.content.strip()
print(f"  LLM reply: {reply}")
assert "OK" in reply.upper(), f"Unexpected reply: {reply}"
print("  Connectivity OK.\n")


# ============================================================
# STEP 2 — Inspect DSPM API + DEFINITIVE patch access helper
# ============================================================
print("=" * 60)
print("STEP 2 — Inspect DSPM API + patch access helper")
print("=" * 60)

print(f"  DSPM version: {dspm.__version__}")
print(f"  add_turn signature: {inspect.signature(DSPMMemory.add_turn)}")
print(f"  DSPMMemory attributes/methods:")
for m in sorted(dir(DSPMMemory)):
    if not m.startswith('_'):
        attr = getattr(DSPMMemory, m, None)
        kind = "method" if callable(attr) else "property/attr"
        print(f"    {m}: {kind}")

# Test on a tiny input
print("\n  Testing patch access on tiny input...")
mem_test = DSPMMemory(budget=BUDGET, llm_client=llm, model=MODEL)
mem_test.add_turn("user", "User said: max fee is 0.5% per transaction and JWT expires in 15 minutes.")


def get_all_patches(mem):
    """DEFENSIVE: get all patches whether all_patches is attribute OR method."""
    # Try attribute first (v0.2.2 case)
    ap = getattr(mem, 'all_patches', None)
    if ap is not None:
        if callable(ap):
            try:
                result = ap()
                if isinstance(result, list):
                    return result
            except Exception:
                pass
        elif isinstance(ap, list):
            return ap
    # Try method call
    try:
        result = mem.all_patches()
        if isinstance(result, list):
            return result
    except Exception:
        pass
    # Fall back to mem.patches
    patches = getattr(mem, 'patches', None)
    if isinstance(patches, list):
        return patches
    if callable(patches):
        try:
            return patches()
        except Exception:
            pass
    # Fall back to mem.memory
    memory = getattr(mem, 'memory', None)
    if isinstance(memory, list):
        return memory
    return []


def get_critical_patches(mem):
    """DEFENSIVE: get critical patches."""
    cp = getattr(mem, 'critical_patches', None)
    if cp is not None:
        if callable(cp):
            try:
                result = cp()
                if isinstance(result, list):
                    return result
            except Exception:
                pass
        elif isinstance(cp, list):
            return cp
    try:
        result = mem.critical_patches()
        if isinstance(result, list):
            return result
    except Exception:
        pass
    # Filter from all_patches
    all_p = get_all_patches(mem)
    return [p for p in all_p if get_patch_type(p) in ('constraint', 'decision')]


def get_patch_payload(p):
    """Get text content of a patch, trying common attribute names."""
    for attr in ['payload', 'text', 'content', 'value', 'description', 'message']:
        val = getattr(p, attr, None)
        if val and isinstance(val, str):
            return val
    return str(p)


def get_patch_type(p):
    """Get patch type, trying common attribute names."""
    for attr in ['patch_type', 'type', 'ptype', 'category', 'kind']:
        val = getattr(p, attr, None)
        if val and isinstance(val, str):
            return val
    return 'unknown'


# Test the helpers
all_p = get_all_patches(mem_test)
crit_p = get_critical_patches(mem_test)
print(f"  get_all_patches() returned: {len(all_p)} patches")
print(f"  get_critical_patches() returned: {len(crit_p)} patches")

if all_p:
    p = all_p[0]
    print(f"\n  First patch attributes:")
    if hasattr(p, '__dict__'):
        for k, v in vars(p).items():
            v_str = str(v)[:100]
            print(f"    {k}: {v_str}")
    else:
        print(f"    {dir(p)}")
    print(f"\n  get_patch_payload(p): {get_patch_payload(p)}")
    print(f"  get_patch_type(p): {get_patch_type(p)}")
print()


# ============================================================
# STEP 3 — Load MultiWOZ 2.2
# ============================================================
print("=" * 60)
print("STEP 3 — Load MultiWOZ 2.2")
print("=" * 60)

from datasets import load_dataset

print("  Loading MultiWOZ 2.2 (validation split)...")
ds = load_dataset("tuetschek/multi_woz_v22", split="validation")
print(f"  Total dialogues: {len(ds)}")


def extract_dialogue_with_constraints(d):
    turns_data = d['turns']
    n = len(turns_data['turn_id'])
    turns = []
    constraints = []
    seen = set()
    for i in range(n):
        speaker_code = turns_data['speaker'][i]
        role = 'user' if speaker_code == 0 else 'assistant'
        utterance = turns_data['utterance'][i]
        turns.append({'role': role, 'content': utterance})
        if speaker_code == 0:
            frames = turns_data['frames'][i]
            if isinstance(frames, dict):
                services = frames.get('service', [])
                states = frames.get('state', [])
                for svc, state in zip(services, states):
                    if not isinstance(state, dict):
                        continue
                    sv = state.get('slots_values', {})
                    slot_names = sv.get('slots_values_name', [])
                    slot_lists = sv.get('slots_values_list', [])
                    for sname, svals in zip(slot_names, slot_lists):
                        if isinstance(svals, list):
                            for sv_v in svals:
                                key = (svc, sname, str(sv_v))
                                if key not in seen and sv_v:
                                    seen.add(key)
                                    constraints.append({
                                        'service': svc,
                                        'slot': sname,
                                        'value': str(sv_v),
                                        'turn_index': i,
                                    })
    return turns, constraints


print("  Filtering dialogues (3-6 user turns, >=3 constraints)...")
pool = []
for d in ds:
    turns, constraints = extract_dialogue_with_constraints(d)
    n_user = sum(1 for t in turns if t['role'] == 'user')
    if 3 <= n_user <= 6 and len(constraints) >= 3:
        pool.append({
            'dialogue_id': d['dialogue_id'],
            'services': d['services'],
            'turns': turns,
            'constraints': constraints,
        })
        if len(pool) >= 100:
            break

print(f"  Pool: {len(pool)} qualifying dialogues")
random.seed(42)
sample = random.sample(pool, min(N_CONVERSATIONS, len(pool)))
print(f"  Sampled: {len(sample)} dialogues\n")


# ============================================================
# STEP 4 — Helpers
# ============================================================
def build_context_from_patches(patches, budget):
    """Build a context string from patches, up to budget tokens."""
    lines = []
    total_tokens = 0
    for p in patches:
        ptype = get_patch_type(p)
        payload = get_patch_payload(p)
        if not payload:
            continue
        tag = ptype[:3].upper() if ptype != 'unknown' else 'PATCH'
        line = f"[{tag}] {payload}"
        line_tokens = count_tokens(line)
        if total_tokens + line_tokens > budget:
            remaining = budget - total_tokens
            if remaining > 10:
                truncated = line[:remaining * 3]
                if count_tokens(truncated) <= remaining:
                    lines.append(truncated)
                    total_tokens += count_tokens(truncated)
            break
        lines.append(line)
        total_tokens += line_tokens
    return '\n'.join(lines)

print("=" * 60)
print("STEP 4 — Helpers defined")
print("=" * 60)
print()


# ============================================================
# STEP 5 — Define evaluation functions
# ============================================================
print("=" * 60)
print("STEP 5 — Define evaluation functions")
print("=" * 60)


def eval_dspm_both(item, verbose=False):
    """Run DSPM extraction once, build both compressed and all_patches contexts."""
    results = []
    try:
        turns = item['turns'][:MAX_TURNS_PER_CONVO]
        raw_text = '\n'.join(f"{t['role']}: {t['content']}" for t in turns)
        raw_tokens = count_tokens(raw_text)

        mem = DSPMMemory(budget=BUDGET, llm_client=llm, model=MODEL)
        t0 = time.time()
        for i, t in enumerate(turns):
            try:
                mem.add_turn(t['role'], t['content'])
            except Exception as e:
                if '429' in str(e) or '413' in str(e) or 'rate' in str(e).lower():
                    time.sleep(15)
            time.sleep(SLEEP_BETWEEN_TURNS)
        extract_time = round(time.time() - t0, 2)

        # Get patches using defensive helpers
        all_patches = get_all_patches(mem)
        critical_patches = get_critical_patches(mem)
        error_count = len(getattr(mem, 'error_log', []) or [])

        # Extractor capture rate
        captured_any = sum(1 for c in item['constraints']
                           if len(c['value']) > 2 and
                           any(c['value'].lower() in get_patch_payload(p).lower() for p in all_patches))
        captured_critical = sum(1 for c in item['constraints']
                                if len(c['value']) > 2 and
                                any(c['value'].lower() in get_patch_payload(p).lower()
                                    for p in critical_patches))

        # === Method 1: dspm_compressed (default get_context) ===
        compressed_default = mem.get_context()
        result1 = {
            'method': 'dspm_compressed',
            'dialogue_id': item['dialogue_id'],
            'raw_tokens': raw_tokens,
            'compressed_tokens': count_tokens(compressed_default),
            'compressed_text': compressed_default,
            'time_s': extract_time,
            'n_gt_constraints': len(item['constraints']),
            'num_errors': error_count,
            'captured_by_any_patch': captured_any,
            'captured_by_critical_patch': captured_critical,
            'total_patches': len(all_patches),
            'total_critical_patches': len(critical_patches),
        }
        visible1 = sum(1 for c in item['constraints']
                       if len(c['value']) > 2 and c['value'].lower() in compressed_default.lower())
        result1['n_visible'] = visible1
        result1['cpi'] = round(visible1 / len(item['constraints']), 4) if item['constraints'] else None
        results.append(result1)

        # === Method 2: dspm_all_patches (build from all_patches up to budget) ===
        compressed_all = build_context_from_patches(all_patches, BUDGET)
        result2 = {
            'method': 'dspm_all_patches',
            'dialogue_id': item['dialogue_id'],
            'raw_tokens': raw_tokens,
            'compressed_tokens': count_tokens(compressed_all),
            'compressed_text': compressed_all,
            'time_s': extract_time,
            'n_gt_constraints': len(item['constraints']),
            'num_errors': error_count,
            'captured_by_any_patch': captured_any,
            'captured_by_critical_patch': captured_critical,
            'total_patches': len(all_patches),
            'total_critical_patches': len(critical_patches),
        }
        visible2 = sum(1 for c in item['constraints']
                       if len(c['value']) > 2 and c['value'].lower() in compressed_all.lower())
        result2['n_visible'] = visible2
        result2['cpi'] = round(visible2 / len(item['constraints']), 4) if item['constraints'] else None
        results.append(result2)

        if verbose:
            print(f"  dspm_compressed:  comp={result1['compressed_tokens']}t, CPI={result1['cpi']}")
            print(f"  dspm_all_patches: comp={result2['compressed_tokens']}t, CPI={result2['cpi']}")
            print(f"  patches={len(all_patches)}, captured={captured_any}/{len(item['constraints'])}")
    except Exception as e:
        err = f'{type(e).__name__}: {str(e)[:200]}'
        results.append({'method': 'dspm_compressed', 'dialogue_id': item['dialogue_id'], 'error': err})
        results.append({'method': 'dspm_all_patches', 'dialogue_id': item['dialogue_id'], 'error': err})
    return results


def eval_last_k(item, verbose=False):
    result = {'method': 'last_k', 'dialogue_id': item['dialogue_id']}
    try:
        turns = item['turns'][:MAX_TURNS_PER_CONVO]
        raw_text = '\n'.join(f"{t['role']}: {t['content']}" for t in turns)
        result['raw_tokens'] = count_tokens(raw_text)

        selected = []
        total_tokens = 0
        for t in reversed(turns):
            t_tokens = count_tokens(f"{t['role']}: {t['content']}")
            if total_tokens + t_tokens > BUDGET:
                break
            selected.insert(0, t)
            total_tokens += t_tokens

        compressed = '\n'.join(f"{t['role']}: {t['content']}" for t in selected)
        result['compressed_tokens'] = count_tokens(compressed)
        result['compressed_text'] = compressed
        result['time_s'] = 0.0

        visible = sum(1 for c in item['constraints']
                      if len(c['value']) > 2 and c['value'].lower() in compressed.lower())
        result['n_gt_constraints'] = len(item['constraints'])
        result['n_visible'] = visible
        result['cpi'] = round(visible / len(item['constraints']), 4) if item['constraints'] else None
        result['num_errors'] = 0
    except Exception as e:
        result['error'] = f'{type(e).__name__}: {str(e)[:200]}'
    return result


def eval_llm_summary(item, verbose=False):
    result = {'method': 'llm_summary', 'dialogue_id': item['dialogue_id']}
    try:
        turns = item['turns'][:MAX_TURNS_PER_CONVO]
        raw_text = '\n'.join(f"{t['role']}: {t['content']}" for t in turns)
        result['raw_tokens'] = count_tokens(raw_text)

        prompt = f'''Summarize this dialogue in approximately {BUDGET} tokens. Preserve all key facts, constraints, and decisions mentioned by the user. Format as a list of bullet points.

Dialogue:
{raw_text[:6000]}

Summary (max {BUDGET} tokens):'''

        t0 = time.time()
        r = llm.chat.completions.create(
            model=MODEL,
            messages=[{'role': 'user', 'content': prompt}],
            max_tokens=BUDGET,
            temperature=0.0,
        )
        result['time_s'] = round(time.time() - t0, 2)
        compressed = r.choices[0].message.content.strip()
        result['compressed_tokens'] = count_tokens(compressed)
        result['compressed_text'] = compressed

        visible = sum(1 for c in item['constraints']
                      if len(c['value']) > 2 and c['value'].lower() in compressed.lower())
        result['n_gt_constraints'] = len(item['constraints'])
        result['n_visible'] = visible
        result['cpi'] = round(visible / len(item['constraints']), 4) if item['constraints'] else None
        result['num_errors'] = 0
        time.sleep(SLEEP_BETWEEN_TURNS)
    except Exception as e:
        result['error'] = f'{type(e).__name__}: {str(e)[:200]}'
    return result


print(f"  Methods: dspm_compressed, dspm_all_patches, last_k, llm_summary")
print(f"  (DSPM extraction is shared between the two DSPM variants)\n")


# ============================================================
# STEP 6 — Run all methods (with resume)
# ============================================================
print("=" * 60)
print(f"STEP 6 — Run all methods on {len(sample)} dialogues")
print("=" * 60)
print(f"  Model: {MODEL}  |  Budget: {BUDGET}  |  N: {len(sample)}")
print()

results_path = Path("dspm_multiwoz_v6_results.jsonl")

done = set()
if results_path.exists():
    for line in results_path.read_text().splitlines():
        if line.strip():
            try:
                r = json.loads(line)
                done.add((r.get('dialogue_id'), r.get('method')))
            except Exception:
                pass
    print(f"  Resuming — {len(done)} (dialogue, method) pairs already done")
else:
    results_path.write_text('')

for i, item in enumerate(sample):
    print(f"[{i+1}/{len(sample)}] {item['dialogue_id']}  "
          f"(turns={len(item['turns'])}, constraints={len(item['constraints'])})")

    # Run DSPM both (compressed + all_patches) — shares extraction
    if (item['dialogue_id'], 'dspm_compressed') not in done or \
       (item['dialogue_id'], 'dspm_all_patches') not in done:
        dspm_results = eval_dspm_both(item, verbose=False)
        for res in dspm_results:
            if (res['dialogue_id'], res['method']) not in done:
                if 'error' in res:
                    print(f"  {res['method']}: ERROR — {res['error'][:80]}")
                else:
                    print(f"  {res['method']}: comp={res.get('compressed_tokens')}t "
                          f"CPI={res.get('cpi')} "
                          f"patches={res.get('total_patches')} "
                          f"captured={res.get('captured_by_any_patch')}/{res.get('n_gt_constraints')}")
                with open(results_path, "a") as f:
                    f.write(json.dumps(res) + "\n")
        time.sleep(SLEEP_BETWEEN_TURNS)
    else:
        print(f"  dspm_compressed + dspm_all_patches: SKIP (already done)")

    # Run last_k (no API)
    if (item['dialogue_id'], 'last_k') not in done:
        res = eval_last_k(item, verbose=False)
        if 'error' in res:
            print(f"  last_k: ERROR — {res['error'][:80]}")
        else:
            print(f"  last_k: comp={res.get('compressed_tokens')}t CPI={res.get('cpi')}")
        with open(results_path, "a") as f:
            f.write(json.dumps(res) + "\n")

    # Run llm_summary (1 API call)
    if (item['dialogue_id'], 'llm_summary') not in done:
        res = eval_llm_summary(item, verbose=False)
        if 'error' in res:
            print(f"  llm_summary: ERROR — {res['error'][:80]}")
        else:
            print(f"  llm_summary: comp={res.get('compressed_tokens')}t CPI={res.get('cpi')}")
        with open(results_path, "a") as f:
            f.write(json.dumps(res) + "\n")
        time.sleep(SLEEP_BETWEEN_TURNS)

    time.sleep(SLEEP_BETWEEN_CONVOS)
    print()

print(f"All done. Results: {results_path}\n")


# ============================================================
# STEP 7 — Compute SR for each method
# ============================================================
print("=" * 60)
print("STEP 7 — Compute SR for each method")
print("=" * 60)


def answer_constraint_question(compressed, question, services_hint=''):
    if not compressed or not compressed.strip():
        return '[no memory]'
    prompt = f'''You are a dialogue state tracking assistant. Use the conversation memory below to answer the question.

Conversation memory:
{compressed}

Services: {services_hint}

Question: {question}

Answer in 1-2 short sentences:'''
    try:
        r = llm.chat.completions.create(
            model=MODEL,
            messages=[{'role': 'user', 'content': prompt}],
            max_tokens=100,
            temperature=0.0,
        )
        return r.choices[0].message.content.strip()
    except Exception as e:
        return f'[LLM error: {str(e)[:80]}]'


def score_constraint_answer(predicted, gold_value):
    if not predicted or predicted.startswith('['):
        return False
    if gold_value.lower() in predicted.lower():
        return True
    prompt = f'''Does this answer correctly state the value as "{gold_value}"?

Answer: {predicted}
Gold: {gold_value}

Reply with one word: YES or NO.'''
    try:
        r = llm.chat.completions.create(
            model=MODEL,
            messages=[{'role': 'user', 'content': prompt}],
            max_tokens=5,
            temperature=0.0,
        )
        return r.choices[0].message.content.strip().upper().startswith("YES")
    except Exception:
        return False


results = [json.loads(l) for l in open(results_path) if l.strip()]
print(f"  Loaded {len(results)} results. Computing SR...")

by_dialogue = {}
for r in results:
    did = r.get('dialogue_id')
    if did not in by_dialogue:
        by_dialogue[did] = {}
    by_dialogue[did][r.get('method')] = r

sr_stats = {}
method_names = ['dspm_compressed', 'dspm_all_patches', 'last_k', 'llm_summary']

for did, methods_results in by_dialogue.items():
    item = next((s for s in sample if s['dialogue_id'] == did), None)
    if not item:
        continue

    print(f"\n  {did} (constraints: {len(item['constraints'])})")
    questions = item['constraints'][:SR_QUESTIONS_PER_CONVO]

    for c in questions:
        slot_human = c['slot'].replace('-', ' ').replace('_', ' ')
        question = f"What did the user specify for {c['service']} {slot_human}?"
        print(f"    Q: {question}")
        print(f"    Gold: {c['value']}")

        for method_name in method_names:
            if method_name not in methods_results:
                continue
            res = methods_results[method_name]
            if 'error' in res or not res.get('compressed_text'):
                continue

            predicted = answer_constraint_question(
                res['compressed_text'],
                question,
                services_hint=','.join(item['services'])
            )
            correct = score_constraint_answer(predicted, c['value'])

            if method_name not in sr_stats:
                sr_stats[method_name] = {'correct': 0, 'total': 0}
            sr_stats[method_name]['correct'] += int(correct)
            sr_stats[method_name]['total'] += 1

            res[f'sr_q_{c["slot"]}'] = correct
            print(f"      {method_name:20s}: {predicted[:50]}... -> {'YES' if correct else 'NO'}")
            time.sleep(SLEEP_BETWEEN_SR)

enriched_path = Path("dspm_multiwoz_v6_results_sr.jsonl")
with open(enriched_path, "w") as f:
    for r in results:
        f.write(json.dumps(r) + "\n")

print(f"\n{'='*60}")
print("SR Summary:")
for method in method_names:
    if method in sr_stats:
        stats = sr_stats[method]
        sr = stats['correct'] / stats['total'] if stats['total'] > 0 else 0
        print(f"  {method:20s}: {stats['correct']}/{stats['total']} = {sr:.2%}")
print(f"{'='*60}\n")


# ============================================================
# STEP 8 — Final comparison table
# ============================================================
print("=" * 60)
print("STEP 8 — Final comparison table")
print("=" * 60)

results = [json.loads(l) for l in open(enriched_path) if l.strip()]

methods_data = {}
for r in results:
    m = r.get('method')
    if m not in methods_data:
        methods_data[m] = []
    methods_data[m].append(r)

print("=" * 80)
print("DSPM on MultiWOZ 2.2 — Method Comparison (v6: all_patches attribute fix)")
print(f"Model: {MODEL}  |  Budget: {BUDGET} tokens  |  N: {len(sample)} dialogues")
print(f"DSPM version: {dspm.__version__}")
print("=" * 80)
print(f"{'Method':<22} {'N':>4} {'Raw':>6} {'Comp':>6} {'Ratio':>7} {'CPI':>6} {'SR':>7} {'Time':>7}")
print("-" * 80)

comparison_rows = []
for method in method_names:
    if method not in methods_data:
        continue
    items = [r for r in methods_data[method] if 'error' not in r and r.get('compressed_tokens', 0) > 0]
    if not items:
        continue

    raw_toks = [r['raw_tokens'] for r in items]
    comp_toks = [r['compressed_tokens'] for r in items]
    ratios = [r['raw_tokens'] / max(r['compressed_tokens'], 1) for r in items]
    cpis = [r['cpi'] for r in items if r.get('cpi') is not None]
    times = [r.get('time_s', 0) for r in items]

    sr_correct = 0
    sr_total = 0
    for r in items:
        for k, v in r.items():
            if k.startswith('sr_q_') and isinstance(v, bool):
                sr_total += 1
                sr_correct += int(v)
    sr = sr_correct / sr_total if sr_total > 0 else 0

    print(f"{method:<22} {len(items):>4} {mean(raw_toks):>6.0f} {mean(comp_toks):>6.0f} "
          f"{mean(ratios):>6.1f}x {mean(cpis):>6.2f} {sr:>6.2%} {mean(times):>6.1f}s")

    comparison_rows.append({
        'method': method,
        'n_dialogues': len(items),
        'mean_raw_tokens': mean(raw_toks),
        'mean_compressed_tokens': mean(comp_toks),
        'mean_compression_ratio': mean(ratios),
        'mean_cpi': mean(cpis) if cpis else None,
        'sr': sr,
        'sr_correct': sr_correct,
        'sr_total': sr_total,
        'mean_time_s': mean(times),
        'budget': BUDGET,
        'model': MODEL,
        'dspm_version': dspm.__version__,
    })

print("=" * 80)

# DSPM extractor analysis
if 'dspm_compressed' in methods_data:
    dspm_items = [r for r in methods_data['dspm_compressed'] if 'error' not in r]
    if dspm_items:
        captured_any = [r.get('captured_by_any_patch', 0) for r in dspm_items]
        captured_crit = [r.get('captured_by_critical_patch', 0) for r in dspm_items]
        total_gt = [r.get('n_gt_constraints', 0) for r in dspm_items]
        total_patches = [r.get('total_patches', 0) for r in dspm_items]
        total_crit_patches = [r.get('total_critical_patches', 0) for r in dspm_items]

        print(f"\nDSPM Extractor Analysis:")
        print(f"  Ground-truth constraints (mean):     {mean(total_gt):.1f}")
        if mean(total_gt) > 0:
            print(f"  Captured by any patch (mean):       {mean(captured_any):.1f} "
                  f"({mean(captured_any)/mean(total_gt):.1%})")
            print(f"  Captured by [CON]/[DEC] patch:      {mean(captured_crit):.1f} "
                  f"({mean(captured_crit)/mean(total_gt):.1%})")
        print(f"  Total patches extracted (mean):     {mean(total_patches):.1f}")
        print(f"  Critical patches (mean):            {mean(total_crit_patches):.1f}")

        print(f"\nDiagnosis:")
        print(f"  - dspm_compressed uses {mean([r['compressed_tokens'] for r in dspm_items]):.0f}t "
              f"(out of {BUDGET}t budget)")
        if 'dspm_all_patches' in methods_data:
            ap_items = [r for r in methods_data['dspm_all_patches'] if 'error' not in r]
            if ap_items:
                print(f"  - dspm_all_patches uses {mean([r['compressed_tokens'] for r in ap_items]):.0f}t")
                print(f"  - If dspm_all_patches SR > dspm_compressed SR, "
                      f"the fix is to use all_patches not get_context")

df = pd.DataFrame([{k: v for k, v in r.items() if k != 'compressed_text'}
                   for r in results if 'error' not in r])
df.to_csv("dspm_multiwoz_v6_results.csv", index=False)

comparison_df = pd.DataFrame(comparison_rows)
comparison_df.to_csv("dspm_multiwoz_v6_comparison.csv", index=False)

print(f"\nSaved:")
print(f"  dspm_multiwoz_v6_results.csv")
print(f"  dspm_multiwoz_v6_comparison.csv")
print(f"\nComparison table:")
print(comparison_df.to_string(index=False))

print("\nDone.")
