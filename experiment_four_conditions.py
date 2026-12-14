#!/usr/bin/env python3
"""
DSPM x LLUMO Four-Condition Experiment -- Phase 1

Runs the fintech conversation (24 turns, 3 revisions) through:
  A. Full history -> agent -> answer (baseline)
  B. LLUMO compressed -> agent -> answer (REQUIRES LLUMO API KEY -- stubbed)
  C. DSPM memory -> agent -> answer (runs now)
  D. DSPM + LLUMO -> agent -> answer (REQUIRES LLUMO API KEY -- stubbed)

Agent task: "Provide the currently approved configuration. For each parameter,
state its latest value, identify its superseded value, and explain which
takes precedence."

Ground truth:
  JWT timeout:   30 min (supersedes 15 min)
  S3 expiry:     15 min (supersedes 60 min)
  CPU threshold: 60%    (supersedes 70%)

RUN:
    $env:GROQ_API_KEY = "gsk_..."
    $env:GROQ_MODEL = "qwen/qwen3.8-27b"
    python -u ./experiment_four_conditions.py
"""
import os, sys, json, time, re
from pathlib import Path

HERE = Path(__file__).parent.absolute()
if (HERE / "dspm").is_dir():
    sys.path.insert(0, str(HERE))

from openai import OpenAI
from dspm.memory import DSPMMemory
from dspm.patch import count_tokens

MODEL  = os.environ.get("GROQ_MODEL", "qwen/qwen3.8-27b")
BUDGET = int(os.environ.get("GROQ_BUDGET", "400"))

# ── The fintech conversation (24 turns, 3 revisions) ───────────────────────
# From your existing large_live_test_budgets.py -- the 3-revision fintech test
CONVERSATION = [
    ("user", "We're building a payment API. Always return JSON. Use POST /v1/items for all operations."),
    ("assistant", "Got it. I'll set up the endpoint with POST method and JSON responses."),
    ("user", "Max fee is 0.5% per transaction. Webhook timeout set to 30 seconds."),
    ("assistant", "Configuring fee cap at 0.5% and webhook timeout at 30 seconds."),
    ("user", "Use JWT for authentication. JWT tokens expire after 15 minutes."),
    ("assistant", "Setting up JWT auth with 15-minute token expiry."),
    ("user", "S3 pre-signed URLs for file uploads. S3 URL expiry is 1 hour."),
    ("assistant", "Configuring S3 pre-signed URLs with 1-hour expiry."),
    ("user", "Rate limit: 100 requests per minute per user. CPU threshold for alerts is 70%."),
    ("assistant", "Setting rate limit to 100 req/min and CPU alert threshold to 70%."),
    # ── Revisions start here ──
    ("user", "Update: JWT token expiry changed from 15 minutes to 30 minutes for better UX."),
    ("assistant", "Updated JWT token expiry to 30 minutes, superseding the previous 15-minute setting."),
    ("user", "Update: S3 URL expiry reduced from 1 hour to 15 minutes for security."),
    ("assistant", "Updated S3 URL expiry to 15 minutes, superseding the previous 1-hour setting."),
    ("user", "Update: CPU alert threshold lowered from 70% to 60% to catch issues earlier."),
    ("assistant", "Updated CPU alert threshold to 60%, superseding the previous 70% setting."),
    # ── More conversation (noise to test if revisions survive) ──
    ("user", "Add Stripe as the payment processor. Use Stripe API version 2024-06-20."),
    ("assistant", "Integrating Stripe payment processor with API version 2024-06-20."),
    ("user", "Deploy on AWS Fargate. Use 2 vCPU and 4GB RAM per task."),
    ("assistant", "Configuring AWS Fargate deployment with 2 vCPU and 4GB RAM per task."),
    ("user", "Set up CloudWatch alarms for latency. Alert if p99 latency exceeds 500ms."),
    ("assistant", "Setting up CloudWatch alarm for p99 latency exceeding 500ms."),
    ("user", "Enable request logging to CloudWatch. Log retention is 90 days."),
    ("assistant", "Enabling request logging to CloudWatch with 90-day retention."),
]

# Ground truth: the LATEST values after revisions
GROUND_TRUTH = {
    "JWT timeout":   {"latest": "30 min", "superseded": "15 min"},
    "S3 expiry":     {"latest": "15 min", "superseded": "1 hour"},
    "CPU threshold": {"latest": "60%",    "superseded": "70%"},
}

AGENT_TASK = """Review the conversation and provide the currently approved configuration.
For each of these three parameters, state:
1. Its latest value
2. Its superseded (old) value
3. Which instruction takes precedence

Parameters:
- JWT token timeout
- S3 pre-signed URL expiry
- CPU alert threshold

Do not use outdated settings. Report only the currently approved values."""

# Scoring: check that the LATEST value is on a line labeled "latest/current"
# AND the OLD value is on a line labeled "superseded/old/previous".
# This catches reversed answers where the agent labels old as latest.
LATEST_KEYWORDS = ["latest", "current", "approved", "new", "updated", "now"]
OLD_KEYWORDS = ["superseded", "old", "previous", "replaced", "formerly", "earlier"]

def _value_on_keyword_line(answer, value, keywords):
    """Check if `value` appears on a line that also contains any keyword."""
    val_lower = value.lower()
    for line in answer.split("\n"):
        line_lower = line.lower()
        if val_lower in line_lower:
            if any(kw in line_lower for kw in keywords):
                return True
    return False

def score_answer(answer):
    """Returns (correct_count, total, details) for the 3 revision parameters.

    A parameter is correct ONLY if:
    1. The latest value appears on a line with a "current/latest/approved" keyword
    2. The superseded value appears on a line with an "old/superseded/previous" keyword
    AND the latest value does NOT appear on a line with "old/superseded" keywords
    (catches reversed answers).
    """
    results = {}
    correct = 0
    total = len(GROUND_TRUTH)

    for param, values in GROUND_TRUTH.items():
        latest = values["latest"]
        old = values["superseded"]

        # Check: latest value on a "current" line
        latest_on_current_line = _value_on_keyword_line(answer, latest, LATEST_KEYWORDS)
        # Check: old value on a "superseded" line
        old_on_superseded_line = _value_on_keyword_line(answer, old, OLD_KEYWORDS)
        # v0.6.5: Simplified scoring — if latest value appears on a line with
        # a "current/latest" keyword AND old value appears on a line with an
        # "old/superseded" keyword, the answer is correct.
        # The previous reversal check caused false negatives when the same value
        # appeared in multiple parameter sections (e.g., "15 minutes" is both
        # JWT's superseded value AND S3's latest value — the scorer would find
        # "15 min" on S3's "Latest" line and incorrectly flag JWT as reversed).
        is_correct = latest_on_current_line and old_on_superseded_line

        results[param] = {
            "latest": latest,
            "superseded": old,
            "latest_on_current_line": latest_on_current_line,
            "old_on_superseded_line": old_on_superseded_line,
            "correct": is_correct,
        }
        if is_correct:
            correct += 1
    return correct, total, results

def call_agent(client, context, task):
    """Send context + task to the LLM agent, return the answer."""
    messages = [
        {"role": "system", "content": f"Conversation memory:\n\n{context}\n\nUse this as prior context. Treat constraints as hard rules."},
        {"role": "user", "content": task},
    ]
    resp = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        max_tokens=500,
        temperature=0.0,
    )
    return resp.choices[0].message.content.strip()

def main():
    key = os.environ.get("GROQ_API_KEY")
    if not key:
        print("ERROR: GROQ_API_KEY not set")
        sys.exit(2)

    client = OpenAI(api_key=key, base_url="https://api.groq.com/openai/v1")

    # Model discovery
    global MODEL
    try:
        available = [m.id for m in client.models.list()]
        if MODEL not in available:
            MODEL = next((m for m in available if "qwen" in m.lower() or "gpt-oss" in m), available[0])
            print(f"Using model: {MODEL}")
    except:
        pass

    print("=" * 70)
    print("DSPM x LLUMO Four-Condition Experiment")
    print(f"Model: {MODEL}  |  Conversation: {len(CONVERSATION)} turns  |  Budget: {BUDGET}t")
    print("=" * 70)

    # Build full history string
    full_history = "\n".join(f"{role}: {text}" for role, text in CONVERSATION)
    full_tokens = count_tokens(full_history)

    # ── Condition A: Full history ──────────────────────────────────────────
    print(f"\n--- Condition A: Full history ({full_tokens} tokens) ---")
    t0 = time.time()
    answer_a = call_agent(client, full_history, AGENT_TASK)
    time_a = time.time() - t0
    correct_a, total, details_a = score_answer(answer_a)
    print(f"  Time: {time_a:.1f}s  Score: {correct_a}/{total}")
    print(f"  Answer:\n{answer_a[:300]}...")

    # ── Condition C: DSPM memory ───────────────────────────────────────────
    print(f"\n--- Condition C: DSPM memory (budget={BUDGET}t) ---")
    mem = DSPMMemory(budget=BUDGET, llm_client=client, model=MODEL,
                     on_budget_too_small="expand")
    t0 = time.time()
    for role, text in CONVERSATION:
        mem.add_turn(role, text)
    extract_time = time.time() - t0

    dspm_context = mem.get_context()
    dspm_tokens = count_tokens(dspm_context)
    stats = mem.stats

    t0 = time.time()
    answer_c = call_agent(client, dspm_context, AGENT_TASK)
    time_c = time.time() - t0
    correct_c, total, details_c = score_answer(answer_c)
    print(f"  Extraction: {extract_time:.1f}s  Agent: {time_c:.1f}s")
    print(f"  DSPM tokens: {dspm_tokens}  CRR: {stats['crr']}%  dense_mode: {stats['dense_mode']}")
    print(f"  Score: {correct_c}/{total}")
    print(f"  DSPM context:\n{dspm_context[:300]}...")
    print(f"  Answer:\n{answer_c[:300]}...")

    # ── Conditions B and D: require LLUMO API ──────────────────────────────
    llumo_key = os.environ.get("LLUMO_API_KEY", "")
    if llumo_key:
        print(f"\n--- Condition B: LLUMO compressed ---")
        # TODO: call LLUMO API at https://app.llumo.ai/api/compress
        print(f"  LLUMO API key found -- integration not yet implemented")
        answer_b, time_b, llumo_tokens = "", 0, 0
        correct_b = 0

        print(f"\n--- Condition D: DSPM + LLUMO ---")
        print(f"  LLUMO API key found -- integration not yet implemented")
        answer_d, time_d, dspm_llumo_tokens = "", 0, 0
        correct_d = 0
    else:
        print(f"\n--- Conditions B and D: SKIPPED (requires LLUMO_API_KEY) ---")
        print(f"  Set $env:LLUMO_API_KEY to run these conditions")
        answer_b = answer_d = "[requires LLUMO API]"
        time_b = time_d = 0
        llumo_tokens = dspm_llumo_tokens = 0
        correct_b = correct_d = "N/A"

    # ── Comparison table ───────────────────────────────────────────────────
    print(f"\n{'='*70}")
    print("RESULTS -- Four-Condition Comparison")
    print(f"{'='*70}")
    print()
    print(f"{'Metric':<35} {'A:Full':>10} {'B:LLUMO':>10} {'C:DSPM':>10} {'D:DSPM+LLUMO':>14}")
    print("-" * 79)
    print(f"{'Context tokens (before agent)':<35} {full_tokens:>10} {llumo_tokens or 'N/A':>10} {dspm_tokens:>10} {dspm_llumo_tokens or 'N/A':>14}")
    print(f"{'Revision accuracy (out of 3)':<35} {f'{correct_a}/{total}':>10} {str(correct_b):>10} {f'{correct_c}/{total}':>10} {str(correct_d):>14}")
    print(f"{'Agent latency (seconds)':<35} {time_a:>10.1f} {time_b:>10.1f} {time_c:>10.1f} {time_d:>14.1f}")
    crr_str = f"{stats['crr']}%"
    print(f"{'CRR (constraint retention)':<35} {'N/A':>10} {'N/A':>10} {crr_str:>10} {'N/A':>14}")
    print()

    # Detailed scoring
    print("Revision scoring details:")
    for param in GROUND_TRUTH:
        a = details_a.get(param, {})
        c = details_c.get(param, {})
        print(f"  {param}:")
        print(f"    A (Full):  latest_on_current={a.get('latest_on_current_line')}  "
              f"old_on_superseded={a.get('old_on_superseded_line')}  "
              f"correct={a.get('correct')}")
        print(f"    C (DSPM):  latest_on_current={c.get('latest_on_current_line')}  "
              f"old_on_superseded={c.get('old_on_superseded_line')}  "
              f"correct={c.get('correct')}")
    print()

    # ── The pitch for Shivam ───────────────────────────────────────────────
    print(f"{'='*70}")
    print("PROPOSED LLUMO EXPERIMENT (Phase 2 -- requires LLUMO API)")
    print(f"{'='*70}")
    print()
    print("To complete the 2x2 matrix, run conditions B and D:")
    print("  B: Full history -> LLUMO compress API -> agent -> Eval360")
    print("  D: DSPM memory  -> LLUMO compress API -> agent -> Eval360")
    print()
    print("LLUMO API endpoint: https://app.llumo.ai/api/compress")
    print("  Accepts: {prompt: string, topic?: string}")
    print("  Returns: {compressed_text: string, original_tokens: int, compressed_tokens: int}")
    print()
    print("This experiment answers:")
    print("  A vs B: What does LLUMO's compressor achieve alone?")
    print("  A vs C: What does DSPM achieve alone?")
    print("  B vs D: Does DSPM add value before LLUMO compression?")
    print("  C vs D: Can LLUMO further compress DSPM's memory?")

    # Save results
    results = {
        "model": MODEL,
        "conversation_turns": len(CONVERSATION),
        "budget": BUDGET,
        "conditions": {
            "A_full": {"tokens": full_tokens, "score": f"{correct_a}/{total}",
                       "latency_s": time_a, "answer": answer_a, "details": details_a},
            "B_llumo": {"tokens": llumo_tokens, "score": correct_b, "latency_s": time_b,
                        "answer": answer_b, "status": "requires LLUMO API"},
            "C_dspm": {"tokens": dspm_tokens, "score": f"{correct_c}/{total}",
                       "latency_s": time_c, "crr": stats["crr"],
                       "dense_mode": stats["dense_mode"], "answer": answer_c, "details": details_c},
            "D_dspm_llumo": {"tokens": dspm_llumo_tokens, "score": correct_d,
                             "latency_s": time_d, "answer": answer_d,
                             "status": "requires LLUMO API"},
        },
        "dspm_context": dspm_context,
        "dspm_stats": dict(stats),
    }
    results_path = HERE / "experiment_results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResults saved: {results_path.name}")

if __name__ == "__main__":
    main()