#!/usr/bin/env python3
"""DSPM on the DialogKit compression benchmark (https://github.com/pcbua/DialogKit, MIT licence).

DialogKit (by Piotr Chlebek) gives a reader LLM only a compressed dialogue and asks a single-choice
survey written for the original dialogue.  This script reruns that test so that every method is read
by the same reader, at matched real sizes:

  * DSPM (this version) builds its memory from the dialogue (batched extraction, every speaker keeps
    their name) and renders it at the requested token budgets, with no query: grouped by subject
    (--layout), optionally also rewritten as checked prose (--prose).  --reuse-memory renders a memory
    that was extracted before (no extraction calls), e.g. to compare layouts on the same items.
  * Other methods' compressed texts are taken from DialogKit's own ``data/compress.*.toml`` files.
  * Reader prompts, answer shuffling (seed 42, a fresh order per query) and the letter parser follow
    DialogKit's ``utils/benchmark_compressed.py``.  A missing or unclear answer counts as wrong.

Replies are cached on disk (``bench/results/cache``), so a rerun costs nothing.

    python bench/dialogkit_eval.py --dialogkit PATH/TO/DialogKit --data-id d001 \\
        --dspm-budgets 1000,750 \\
        --pick "Frontier.p02:Sonnet 5.5 Medium:600" --pick "Gemma26B:Gemma26B_ThinkOff:600:p01"
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import random
import re
import sys
import time
from typing import Any, Dict, List, Optional

try:
    import tomllib
except ImportError:  # Python < 3.11
    tomllib = None  # type: ignore[assignment]

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from compare import KEYS_FILE, RESULTS, Abort, CachedClient, load_keys_file  # noqa: E402

from dspm import DSPMMemory, RetryPolicy, consolidate, count_tokens, make_client  # noqa: E402

# ---- from DialogKit utils/benchmark_compressed.py (MIT licence, Piotr Chlebek) -------------------
SYSTEM_PROMPT = (
    "You answer single choice questions about a text. "
    "The user first gives you the text, and then asks a question with lettered answers. "
    "Use only the information from the given text. "
    "Reply with the letter of the correct answer and nothing else."
)
HISTORY_USER_TEMPLATE = "This is the text. Read it, I will ask you a question about it.\n\n{text}"
HISTORY_ASSISTANT = "I have read the text. I am ready for the question."
QUESTION_TEMPLATE = "Choose the correct answer. Reply with the letter only.\n\nQuestion: {question}\n\nAnswers:\n{answers}"
LETTERS = "ABCDEFGHIJ"


def _normalize(text: str) -> str:
    return re.sub(r"[\W_]+", " ", text).strip().lower()


def parse_letter(reply: str, answers: list) -> Optional[str]:
    if not reply or not reply.strip():
        return None
    text = reply.strip()
    letters = LETTERS[:len(answers)]
    alone = rf"(?<![A-Za-z])([{letters}])(?![A-Za-z])"
    match = re.fullmatch(rf"[\W_]*([{letters}])[\W_]*", text, flags=re.IGNORECASE)
    if match:
        return match.group(1).upper()
    match = re.match(rf"[\W_]*([{letters}])\s*[).:,\-]", text, flags=re.IGNORECASE)
    if match:
        return match.group(1).upper()
    match = (re.search(rf"(?i:\b(?:answer|option|choice|letter)\b(?:\s+is)?)[\s:*(\"']*{alone}", text)
             or re.search(rf"{alone}\s+(?i:is)\b", text))
    if match:
        return match.group(1)
    said = _normalize(text)
    fitting = [i for i, a in enumerate(answers)
               if _normalize(a) == said or (len(said) >= 8 and _normalize(a).startswith(said))]
    if len(fitting) == 1:
        return LETTERS[fitting[0]]
    without_word_a = re.sub(r"(?:^|(?<=[.!?]\s))A(?=\s+(?!(?:or|and)\b)[a-z])", " ", text)
    found = set(re.findall(alone, without_word_a))
    return found.pop() if len(found) == 1 else None


def build_messages(text: str, question: str, answers: List[str]) -> List[dict]:
    lettered = "\n".join(f"{LETTERS[i]}) {a}" for i, a in enumerate(answers))
    history = [{"role": "user", "content": HISTORY_USER_TEMPLATE.replace("{text}", text.strip())},
               {"role": "assistant", "content": HISTORY_ASSISTANT}] if text.strip() else []
    return [{"role": "system", "content": SYSTEM_PROMPT}, *history,
            {"role": "user", "content": QUESTION_TEMPLATE.replace("{question}", question)
             .replace("{answers}", lettered)}]
# --------------------------------------------------------------------------------------------------


def load_toml(path: str) -> dict:
    if tomllib is None:
        raise SystemExit("Python 3.11+ is needed to read DialogKit's TOML files")
    with open(path, "rb") as fh:
        return tomllib.load(fh)


def load_dialogue(dialogkit: str, data_id: str) -> dict:
    d = load_toml(os.path.join(dialogkit, "data", f"data.{data_id}.toml"))
    entry = next(e for e in d["data"] if e.get("data_id") == data_id)
    survey = []
    for row in entry["single_choice_survey"]:
        survey.append({"question": row[0].strip(), "correct": row[1].strip(),
                       "wrong": [w.strip() for w in row[2].split("|") if w.strip()]})
    labels = [s.split("|")[0].strip() for s in entry.get("speakers", [])]
    return {"text": entry["text"], "survey": survey, "speakers": labels or None}


def pick_variant(dialogkit: str, data_id: str, spec: str) -> dict:
    """spec = "<file stem after compress.>:<source_llm>:<target_words>[:<prompt_id>]"."""
    parts = spec.split(":")
    stem, source, target = parts[0], parts[1], int(parts[2])
    prompt = parts[3] if len(parts) > 3 else None
    name = f"compress.{stem}.{data_id}.toml"
    path = os.path.join(dialogkit, "data", name)
    if not os.path.exists(path):
        path = os.path.join(dialogkit, "data", f"compress.{stem}.toml")
    for r in load_toml(path)["results"]:
        if (r.get("data_id") == data_id and r.get("source_llm") == source and r.get("target_words") == target
                and (prompt is None or r.get("prompt_id") == prompt)):
            label = f"{stem.split('.')[0]}: {source}" + (f" ({r.get('prompt_id')})" if r.get("prompt_id") else "")
            return {"label": label, "text": r["text"], "source": f"{os.path.basename(path)} target {target}"}
    raise SystemExit(f"no compressed text matches {spec!r}")


def preamble_for(speakers: Optional[List[str]], layout: str) -> str:
    """One line (counted in the size) that tells the reader how the notes are written."""
    who = ", ".join(speakers) if speakers else "the speakers"
    if layout == "grouped":
        return (f"Notes from a dialogue between {who}, grouped by subject. "
                '"(Name)" marks who said the items after it.')
    return f"Notes from a dialogue between {who}."


def build_dspm(dialogue: dict, client: Any, budgets: List[int], out_dir: str, data_id: str, *,
               layout: str = "grouped", batch_turns: int = 8, prose: bool = False,
               reuse: str = "", preamble: bool = True, tag: str = "", profile: str = "transcript",
               prose_client: Any = None, prose_only: bool = False) -> List[dict]:
    mem = DSPMMemory(budget=max(budgets), llm_client=client, on_budget_too_small="prioritize",
                     on_extraction_error="skip", layout=layout, profile=profile)
    t0 = time.perf_counter()
    if reuse:
        mem.load(reuse, strict=False)
    else:
        mem.add_transcript(dialogue["text"], speakers=dialogue["speakers"], batch_turns=batch_turns)
        mem.save(os.path.join(out_dir, f"dialogkit-{data_id}-memory{('-' + tag) if tag else ''}.json"))
    secs = time.perf_counter() - t0
    s = mem.stats
    pre = preamble_for(dialogue["speakers"], layout) if preamble else ""
    pre_tokens = count_tokens(pre) + 1 if pre else 0
    where = f"{s['active_patches']} items from " + (f"a saved memory ({reuse})" if reuse else
                                                    f"{s['llm_calls']} extraction calls ({batch_turns} turns each)")
    out = []
    for b in budgets:
        inner = max(b - pre_tokens, 50)
        mem.set_budget(inner)
        res = mem.select("")
        text = (pre + "\n" + res.text) if pre else res.text
        if not (prose and prose_only):
            out.append({"label": f"DSPM {layout} (budget {b})", "text": text, "dspm": True,
                        "source": f"{where}, mode {res.mode}, {len(res.omitted_criticals)} constraints/decisions left out"})
        if prose:
            c = consolidate(mem, inner, prose_client or client)
            ptext = (pre + "\n" + c.text) if pre else c.text
            out.append({"label": f"DSPM {layout} + prose (budget {b})", "text": ptext, "dspm": True,
                        "source": f"{where}; style {c.style}" + (f" ({c.reason})" if c.reason else "")
                        + (f", {len(c.appended)} item(s) added back" if c.appended else "")})
    print(f"DSPM ({layout}): {s['active_patches']} active items, {s['llm_calls']} calls, {s['failed_turns']} failed turns, "
          f"{s['prompt_tokens'] + s['completion_tokens']:,} tokens, {secs:.0f}s")
    return out


def sample_questions(survey: List[dict], n: int, seed: int) -> tuple:
    """A fixed sample of ``n`` questions in their original order (all of them when ``n`` is 0 or too big)."""
    total = len(survey)
    if not n or n >= total:
        return list(survey), total
    keep = sorted(random.Random(seed).sample(range(total), n))
    return [survey[i] for i in keep], total


def score(variants: List[dict], survey: List[dict], reader: Any, workers: int, seed: int) -> None:
    rng = random.Random(seed)
    jobs = []
    for v in variants:
        for q in survey:
            answers = [q["correct"]] + q["wrong"]
            rng.shuffle(answers)
            jobs.append((v, q, answers, LETTERS[answers.index(q["correct"])]))

    def ask(job):
        v, q, answers, correct = job
        try:
            reply = reader.complete(build_messages(v["text"], q["question"], answers),
                                    max_tokens=8, temperature=0.0).content
        except Abort:             # quota or auth: stop the run, never score it as "no answer"
            raise
        except Exception as exc:  # counted as no answer, like DialogKit
            print(f"  reader error: {type(exc).__name__}: {str(exc)[:120]}")
            reply = ""
        return v, parse_letter(reply or "", answers), correct

    for v in variants:
        v.update(correct=0, no_answer=0, asked=0, missed=[])
    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        for (v, letter, correct), job in zip(ex.map(ask, jobs), jobs):
            v["asked"] += 1
            v["correct"] += int(letter == correct)
            v["no_answer"] += int(letter is None)
            if letter != correct:
                v["missed"].append(survey.index(job[1]) + 1)


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except Exception:
            pass
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dialogkit", required=True, help="path to a DialogKit checkout")
    ap.add_argument("--data-id", default="d001")
    ap.add_argument("--dspm-budgets", default="1000,750", help="DSPM token budgets, comma-separated")
    ap.add_argument("--pick", action="append", default=[],
                    help='other method: "<stem>:<source_llm>:<target_words>[:<prompt_id>]", repeatable')
    ap.add_argument("--extract-model", default="openai/gpt-oss-120b")
    ap.add_argument("--reader-model", default="qwen/qwen3.8-27b")
    ap.add_argument("--reader-reasoning", default="none", help="reasoning_effort for the reader")
    ap.add_argument("--keys-file", default=KEYS_FILE)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--name", default="")
    ap.add_argument("--layout", default="grouped", choices=["grouped", "lines"], help="DSPM memory layout")
    ap.add_argument("--batch-turns", type=int, default=8, help="turns per extraction call (1 = one per turn)")
    ap.add_argument("--profile", default="transcript", choices=["transcript", "memory"],
                    help="extraction instructions: transcript keeps narrative details (default), memory durable items")
    ap.add_argument("--prose", action="store_true",
                    help="also add DSPM's checked prose rewrite at every budget (one extra call each)")
    ap.add_argument("--prose-only", action="store_true", help="with --prose, score only the prose rewrite")
    ap.add_argument("--prose-reasoning", default=None,
                    help="reasoning_effort for the prose rewrite (default: none for Qwen models, unset otherwise)")
    ap.add_argument("--reuse-memory", default="", help="render a saved memory file instead of extracting")
    ap.add_argument("--no-preamble", action="store_true", help="no one-line note in front of DSPM's text")
    ap.add_argument("--tag", default="", help="suffix for the saved memory file")
    ap.add_argument("--no-original", action="store_true", help="skip the uncompressed ceiling (saves reader calls)")
    ap.add_argument("--no-floor", action="store_true", help="skip the no-text reference (saves reader calls)")
    ap.add_argument("--extract-only", action="store_true", help="build DSPM's texts, print them, skip the reader")
    ap.add_argument("--max-questions", type=int, default=0,
                    help="score a fixed random sample of this many questions (0 = all)")
    ap.add_argument("--question-seed", type=int, default=42, help="seed of the question sample")
    ap.add_argument("--text", action="append", default=[], metavar="LABEL=PATH",
                    help="add a compressed text from a file (repeatable)")
    args = ap.parse_args()

    load_keys_file(args.keys_file)
    # Groq's free daily request limit refills one request at a time: wait for it (up to 15 min per wait)
    retry = RetryPolicy(max_attempts=8, max_wait=900.0, max_delay=30.0, max_rate_limit_wait=7200.0)
    cache_dir = os.path.join(RESULTS, "cache")
    os.makedirs(cache_dir, exist_ok=True)

    def cached(model: str, extra: Optional[dict]) -> CachedClient:
        inner = make_client("groq", model, extra_body=extra, retry=retry)
        variant = ",".join(f"{k}={v}" for k, v in (extra or {}).items())
        safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", f"groq_{model}" + (f"_{variant}" if variant else ""))
        return CachedClient(inner, os.path.join(cache_dir, safe + ".jsonl"), variant)

    dialogue = load_dialogue(args.dialogkit, args.data_id)
    budgets = [int(b) for b in args.dspm_budgets.split(",") if b.strip()]
    extractor = cached(args.extract_model, None)
    variants = [{"label": "No text (floor)", "text": "", "source": "questions only"},
                {"label": "Original dialogue (ceiling)", "text": dialogue["text"], "source": "uncompressed"}]
    if args.no_floor:
        variants = variants[1:]
    if args.no_original:
        variants = [v for v in variants if not v["label"].startswith("Original")]
    variants += [pick_variant(args.dialogkit, args.data_id, spec) for spec in args.pick]
    for spec in args.text:
        label, _, path = spec.partition("=")
        if not label or not path:
            raise SystemExit(f"--text needs LABEL=PATH, got {spec!r}")
        with open(path, encoding="utf-8") as fh:
            variants.append({"label": label, "text": fh.read().strip(), "source": os.path.basename(path)})
    survey, total = sample_questions(dialogue["survey"], args.max_questions, args.question_seed)
    prose_effort = args.prose_reasoning if args.prose_reasoning is not None else (
        "none" if "qwen" in args.extract_model.lower() else "")
    prose_client = cached(args.extract_model, {"reasoning_effort": prose_effort} if prose_effort else None)
    try:
        variants += build_dspm(dialogue, extractor, budgets, RESULTS, args.data_id, layout=args.layout,
                               batch_turns=max(1, args.batch_turns), prose=args.prose, reuse=args.reuse_memory,
                               preamble=not args.no_preamble, tag=args.tag, profile=args.profile,
                               prose_client=prose_client, prose_only=args.prose_only)
    except Abort as exc:
        print(f"\nStopped while building DSPM's text: {exc}\nFinished replies are cached; run again later.")
        return 2

    if args.extract_only:
        for v in variants:
            if not v.get("dspm"):
                continue
            print(f"\n=== {v['label']}: {count_tokens(v['text'])} tokens ({v['source']})\n{v['text']}")
        return 0
    reader = cached(args.reader_model, {"reasoning_effort": args.reader_reasoning} if args.reader_reasoning else None)
    t0 = time.perf_counter()
    try:
        score(variants, survey, reader, args.workers, args.seed)
    except Abort as exc:
        print(f"\nStopped: the provider refused a request ({exc}).")
        print("Finished replies are cached; run the same command again later to resume (nothing was scored).")
        return 2
    original = count_tokens(dialogue["text"])

    asked = (f"{len(survey)} of {total} single-choice questions (fixed sample, seed {args.question_seed})"
             if len(survey) < total else f"{total} single-choice questions")
    lines = [f"# DialogKit {args.data_id}: compressed dialogue -> {asked}", "",
             f"Reader `{args.reader_model}` (reasoning {args.reader_reasoning or 'default'}, temperature 0, 8 answer "
             f"tokens), DialogKit's prompts, answer shuffling (seed {args.seed}) and letter parser. DSPM extraction: "
             f"`{args.extract_model}`, {args.batch_turns} turn(s) per call, {args.layout} layout. "
             f"Tokens counted with the same counter for every text (original: {original:,}).", "",
             "| Method | Tokens | % of original | Accuracy | No answer | Accuracy when answered | Source |",
             "|---|---|---|---|---|---|---|"]
    for v in variants:
        tok = count_tokens(v["text"]) if v["text"] else 0
        answered = v["asked"] - v["no_answer"]
        acc_ans = f"{100 * v['correct'] / answered:.0f}%" if answered else "-"
        lines.append(f"| {v['label']} | {tok:,} | {100 * tok / original:.0f}% | "
                     f"{100 * v['correct'] / v['asked']:.0f}% ({v['correct']}/{v['asked']}) | "
                     f"{v['no_answer']} | {acc_ans} | {v['source']} |")
    lines += ["", f"Reader: {reader.hits} cached, {reader.misses} new calls; extraction: {extractor.hits} cached, "
              f"{extractor.misses} new calls; {time.perf_counter() - t0:.0f}s scoring."]
    text = "\n".join(lines)
    print(text)
    name = args.name or f"dialogkit-{args.data_id}"
    with open(os.path.join(RESULTS, name + ".md"), "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    with open(os.path.join(RESULTS, name + ".json"), "w", encoding="utf-8") as fh:
        json.dump([{k: v[k] for k in ("label", "source", "correct", "no_answer", "asked", "missed")} | {"text": v["text"]}
                   for v in variants], fh, indent=1, ensure_ascii=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
