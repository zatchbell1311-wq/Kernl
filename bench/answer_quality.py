"""Answer quality after a Claude Code compaction: does the hook help Claude answer well, not just recall words?

Replays a real Claude Code transcript.  The context Claude would have after its last compaction is
that compaction's summary; each system adds what the DSPM hook would inject for the question:

  summary       the compaction summary only (Claude Code without the hook)
  hook_010      + the 0.10.0 hook: facts only, long messages cut to 8,000 characters
  hook_split    + facts, long messages extracted in parts
  hook_recall   + facts and quoted excerpts of the compacted turns (larger budget for questions
                  about the past)

One model answers every question from that context; the same model then grades each answer
against the question's key points (yes / partial / no per point, and wrong claims).  Score =
(yes + 0.5 x partial) / points.

The transcript, the questions and the results contain conversation text: keep them out of the
repository.  Every LLM reply is cached in OUT/cache.jsonl, so a stopped run resumes.

usage: python bench/answer_quality.py --transcript T.jsonl --questions Q.json --out DIR
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "bench"))

from compare import Abort, CachedClient, KEYS_FILE, load_keys_file, parse_json_object  # noqa: E402
from dspm import claude_hook as hook, make_client  # noqa: E402
from dspm.archive import TurnArchive, split_excerpts  # noqa: E402
from dspm.tokens import count_tokens  # noqa: E402

SYSTEMS = ("summary", "hook_010", "hook_split", "hook_recall")
LABELS = {"summary": "Compaction summary only (no hook)",
          "hook_010": "+ hook 0.10.0 (facts; long messages cut)",
          "hook_split": "+ hook, long messages in parts (facts only)",
          "hook_recall": "+ hook with quoted excerpts and question-aware budget"}
VARIANTS = {"hook_010": dict(split_long=False, recall=False),
            "hook_split": dict(split_long=True, recall=False),
            "hook_recall": dict(split_long=True, recall=True)}
CWD = os.path.join(os.sep, "eval", "project")

ANSWER_SYSTEM = ("You are Claude, continuing a long conversation with the user. The earlier part of the "
                 "conversation is only available through the context below. Answer the user's question as "
                 "well and as completely as the context allows, in a few short paragraphs or bullets. If the "
                 "context does not contain the answer, say so plainly instead of guessing.")
JUDGE_SYSTEM = ("You grade an answer against reference key points. For each numbered key point, say whether the "
                "answer conveys it: \"yes\" (clearly, numbers and names right), \"partial\" (part of it, or vaguely) "
                "or \"no\" (missing, or the answer says it does not know). Then count claims in the answer that "
                "contradict the key points or are clearly made up (wrong_claims). Reply with JSON only: "
                "{\"points\": [{\"n\": 1, \"verdict\": \"yes\"}, ...], \"wrong_claims\": 0, \"note\": \"one short sentence\"}")


def compaction_summary(transcript: str) -> Tuple[str, int]:
    """The last compaction summary in ``transcript`` and the byte offset where it ends."""
    text, end, offset = "", 0, 0
    with open(transcript, "rb") as fh:
        for raw in fh:
            offset += len(raw)
            try:
                entry = json.loads(raw)
            except ValueError:
                continue
            if isinstance(entry, dict) and entry.get("isCompactSummary"):
                content = (entry.get("message") or {}).get("content")
                text = content if isinstance(content, str) else "\n".join(
                    b.get("text", "") for b in content or [] if isinstance(b, dict))
                end = offset
    if not text:
        raise SystemExit(f"no compaction summary in {transcript}")
    return text, end


def build_state(variant: str, transcript: str, session: str, out: str, client: Any) -> hook.Config:
    """Run the hook's worker over the whole transcript, as the Stop hook would have."""
    home = os.path.join(out, "state", variant)
    cfg = hook.Config(home=home, background=False, **VARIANTS[variant])
    for _ in range(1000):
        info = hook.run_worker(cfg, transcript, session, CWD, None, llm_client=client, force=True)
        if getattr(client, "aborted", None) is not None:      # quota: stop, a rerun resumes from the cache
            raise Abort(str(client.aborted))
        if "error" in info:
            raise SystemExit(f"{variant}: extraction failed: {info['error']}")
        if not info.get("deferred") and not info.get("turns"):
            break
    return cfg


def hook_block(cfg: hook.Config, transcript: str, session: str, compacted: int, question: str) -> str:
    """What the hook injects for ``question`` right after the compaction (fresh session state)."""
    paths = hook.Paths.of(cfg, hook.scope_id(cfg, CWD, session))
    spath = hook._session_path(paths, session)
    os.makedirs(os.path.dirname(spath), exist_ok=True)
    hook._write_json(spath, {"shown": [], "excerpts": [], "compacted": compacted})
    payload = {"session_id": session, "cwd": CWD, "transcript_path": transcript, "prompt": question}
    return hook.inject(cfg, payload, "prompt") or ""


def summary_part(arch: TurnArchive, pieces: List[str], question: str, budget: int) -> str:
    """The summary within ``budget`` tokens: its pieces that best match the question, then the rest in
    order while room is left, kept in the summary's order (the whole summary when it fits)."""
    if budget <= 0 or count_tokens("\n".join(pieces)) <= budget:
        return "\n".join(pieces)
    chosen = {e["o"] for e in arch.search(question, budget)}
    used = sum(count_tokens(pieces[i]) + 1 for i in chosen)
    for i, piece in enumerate(pieces):
        cost = count_tokens(piece) + 1
        if i not in chosen and used + cost <= budget:
            chosen.add(i)
            used += cost
    return "\n".join(pieces[i] for i in sorted(chosen))


def grade(client: Any, q: dict, answer: str) -> dict:
    points = "\n".join(f"{i}. {p}" for i, p in enumerate(q["points"], 1))
    msgs = [{"role": "system", "content": JUDGE_SYSTEM},
            {"role": "user", "content": f"Question: {q['q']}\n\nKey points:\n{points}\n\nAnswer to grade:\n{answer}"}]
    res = client.complete(msgs, temperature=0.0, max_tokens=3000, json_mode=True)
    data = parse_json_object(res.content or "")
    verdicts = {int(p.get("n", 0)): str(p.get("verdict", "no")).lower() for p in data.get("points") or []
                if isinstance(p, dict)}
    v = [verdicts.get(i, "no") for i in range(1, len(q["points"]) + 1)]
    score = (sum(x == "yes" for x in v) + 0.5 * sum(x == "partial" for x in v)) / len(v)
    return {"verdicts": v, "score": round(score, 3), "wrong_claims": int(data.get("wrong_claims") or 0),
            "note": str(data.get("note") or "")[:300]}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--transcript", required=True)
    ap.add_argument("--questions", required=True)
    ap.add_argument("--out", required=True, help="private folder for state, cache and results")
    ap.add_argument("--systems", default=",".join(SYSTEMS))
    ap.add_argument("--model", default="openai/gpt-oss-120b")
    ap.add_argument("--provider", default="groq")
    ap.add_argument("--keys-file", default=KEYS_FILE)
    ap.add_argument("--fresh", action="store_true", help="rebuild the hook state (the reply cache is kept)")
    ap.add_argument("--summary-budget", type=int, default=2500,
                    help="tokens of the compaction summary per question, the parts that best match it first "
                         "(0: all of it; Groq's free tier takes at most 8,000 tokens per request, answer included)")
    ap.add_argument("--answer-tokens", type=int, default=1600, help="max_tokens of each answer")
    ap.add_argument("--reasoning-effort", default="low", help="answers only (gpt-oss); '' for the provider default")
    args = ap.parse_args(argv)
    systems = [s for s in args.systems.split(",") if s]
    bad = [s for s in systems if s not in SYSTEMS]
    if bad:
        ap.error(f"unknown system(s): {', '.join(bad)}")
    os.makedirs(args.out, exist_ok=True)
    with open(args.questions, "rb") as fh:
        qhash = hashlib.sha256(fh.read()).hexdigest()
    with open(args.questions, encoding="utf-8") as fh:
        questions = json.load(fh)
    session = os.path.splitext(os.path.basename(args.transcript))[0]
    summary, compacted = compaction_summary(args.transcript)
    n_keys = load_keys_file(args.keys_file) if args.provider == "groq" else 0
    client = CachedClient(make_client(args.provider, args.model), os.path.join(args.out, "cache.jsonl"))
    extra = {"reasoning_effort": args.reasoning_effort} if args.reasoning_effort else None
    answerer = CachedClient(make_client(args.provider, args.model, extra_body=extra),
                            os.path.join(args.out, "cache-answers.jsonl"), variant=args.reasoning_effort or "")
    pieces = split_excerpts(summary)
    sum_path = os.path.join(args.out, "summary.turns.jsonl")
    if os.path.exists(sum_path):
        os.remove(sum_path)
    sum_arch = TurnArchive(sum_path)
    for i, piece in enumerate(pieces):
        sum_arch.add("summary", "summary", piece, i)
    print(f"{len(questions)} questions (sha256 {qhash[:12]}), summary {count_tokens(summary)} tokens, "
          f"keys {n_keys}, model {args.model}")
    t0 = time.time()
    try:
        cfgs = {}
        for name in systems:
            if name in VARIANTS:
                if args.fresh:
                    shutil.rmtree(os.path.join(args.out, "state", name), ignore_errors=True)
                cfgs[name] = build_state(name, args.transcript, session, args.out, client)
                print(f"  state {name}: ready ({client.misses} new calls so far)")
        rows = []
        for q in questions:
            row = {"id": q["id"], "kind": q.get("kind", ""), "q": q["q"], "systems": {}}
            for name in systems:
                block = hook_block(cfgs[name], args.transcript, session, compacted, q["q"]) if name in cfgs else ""
                context = ("Summary of the earlier conversation (written when it was compacted):\n\n"
                           + summary_part(sum_arch, pieces, q["q"], args.summary_budget))
                if block:
                    context += "\n\n" + block
                msgs = [{"role": "system", "content": ANSWER_SYSTEM},
                        {"role": "user", "content": f"{context}\n\nUser's question: {q['q']}"}]
                answer = answerer.complete(msgs, temperature=0.0, max_tokens=args.answer_tokens).content or ""
                g = grade(client, q, answer)
                row["systems"][name] = {"answer": answer, "block_tokens": count_tokens(block) if block else 0, **g}
            rows.append(row)
            print(f"  {q['id']:5s} " + "  ".join(f"{n} {row['systems'][n]['score']:.2f}" for n in systems))
    except Abort as exc:
        print(f"stopped: {exc}\nrerun the same command to continue (replies are cached)")
        return 2
    report(rows, systems, args, qhash, compacted, summary, time.time() - t0, client)
    return 0


def report(rows: List[dict], systems: List[str], args: Any, qhash: str, compacted: int, summary: str,
           seconds: float, client: Any) -> None:
    def mean(xs: List[float]) -> float:
        return sum(xs) / len(xs) if xs else 0.0

    lines = ["# Answer quality after a compaction", "",
             f"Transcript: {os.path.basename(args.transcript)}, last compaction at byte {compacted:,}; "
             f"summary {count_tokens(summary):,} tokens. Questions: {len(rows)} (sha256 {qhash}). "
             f"Model (answers and grading): {args.model}; answers with reasoning effort "
             f"{args.reasoning_effort or 'default'}, at most {args.answer_tokens} tokens. "
             + (f"The summary given with each question: its {args.summary_budget:,} tokens that best match the "
                "question (Groq's free tier takes 8,000 tokens per request); the hook's block comes on top."
                if args.summary_budget else "The whole summary is given with each question."), "",
             "| System | Score | Fully answered (score >= 0.75) | Wrong claims | Hook tokens added (avg) |",
             "|---|---|---|---|---|"]
    summary_rows = {}
    for name in systems:
        sc = [r["systems"][name]["score"] for r in rows]
        full = sum(s >= 0.75 for s in sc)
        wrong = sum(r["systems"][name]["wrong_claims"] for r in rows)
        tok = mean([r["systems"][name]["block_tokens"] for r in rows])
        summary_rows[name] = {"score": round(mean(sc), 3), "fully_answered": full, "wrong_claims": wrong,
                              "hook_tokens_avg": round(tok)}
        lines.append(f"| {LABELS[name]} | {100 * mean(sc):.0f}% | {full}/{len(rows)} | {wrong} | {tok:,.0f} |")
    kinds = sorted({r["kind"] for r in rows})
    lines += ["", "By kind of question:", "", "| Kind | " + " | ".join(systems) + " |",
              "|---|" + "---|" * len(systems)]
    for k in kinds:
        rs = [r for r in rows if r["kind"] == k]
        lines.append(f"| {k} ({len(rs)}) | " + " | ".join(
            f"{100 * mean([r['systems'][n]['score'] for r in rs]):.0f}%" for n in systems) + " |")
    lines += ["", "Per question:", "", "| Id | Question | " + " | ".join(systems) + " |",
              "|---|---|" + "---|" * len(systems)]
    for r in rows:
        lines.append(f"| {r['id']} | {r['q']} | " + " | ".join(f"{r['systems'][n]['score']:.2f}" for n in systems) + " |")
    lines += ["", f"Run time {seconds / 60:.1f} min; {client.misses} new LLM calls, {client.hits} from cache."]
    md = "\n".join(lines) + "\n"
    with open(os.path.join(args.out, "answer-quality.md"), "w", encoding="utf-8") as fh:
        fh.write(md)
    with open(os.path.join(args.out, "answer-quality.json"), "w", encoding="utf-8") as fh:
        json.dump({"questions_sha256": qhash, "model": args.model, "systems": summary_rows, "rows": rows}, fh,
                  ensure_ascii=False, indent=1)
    print(md)


if __name__ == "__main__":
    sys.exit(main())
