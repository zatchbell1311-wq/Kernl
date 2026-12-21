> First design of HybridMemory's recall, replaced in 0.10.0 (kept as a record): memory items only, ranked with constraints and decisions first, in 20% of the window reserved by shrinking the memory block (run as `--hybrid-recall 0.2`, an option that no longer exists). See `window-long-1500-recall-both.md`.

# Memory comparison: DSPM hybrid, Summary + recent turns, Top-K + recent turns, Recent window, Full history

Model (memory and answers): `groq/openai/gpt-oss-120b`

Same token budget for every system (dspm token counter). DSPM also gets its fixed tag legend (outside the budget), as the Claude Code hook sends it. Top-K = BM25 over ~100-token chunks of the raw turns. Answers are scored by keyword match (long chats) or against the gold belief state (MultiWOZ). DSPM extraction: 8 turn(s) per call, grouped layout. DSPM hybrid: 40% of the window for recent turns, 30% for the frozen memory, 20% for question-aware recall at the end of the prompt. Window systems (hybrid, summary + recent turns, Top-K + recent turns): the budget is the size of the whole history part of the prompt, recent turns included.

## Long conversations (2 chats, 156 turns, 50 questions, budget 1500 tokens)

| System | Accuracy | Stable facts | Changed values | Cancelled items | Exact values | Stale answers | Unknown | Wrong | Context tokens (avg) | LLM calls (memory) | LLM tokens (memory) | Query ms | Failed turns / answer errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DSPM hybrid | 76.0% (38/50) | 15/18 | 11/16 | 3/4 | 9/12 | 1 | 9 | 2 | 1169 | 25 | 92,255 | 1.2 | 0 / 0 |
| Summary + recent turns | 76.0% (38/50) | 12/18 | 14/16 | 4/4 | 8/12 | 0 | 9 | 3 | 1163 | 13 | 27,527 | 0.0 | 0 / 0 |
| Top-K + recent turns | 90.0% (45/50) | 18/18 | 11/16 | 4/4 | 12/12 | 2 | 3 | 0 | 940 | 0 | 0 | 0.2 | 0 / 0 |
| Recent window | 62.0% (31/50) | 9/18 | 14/16 | 4/4 | 4/12 | 0 | 16 | 3 | 1472 | 0 | 0 | 2.0 | 0 / 0 |
| Full history | 100.0% (50/50) | 18/18 | 16/16 | 4/4 | 12/12 | 0 | 0 | 0 | 3962 | 0 | 0 | 0.0 | 0 / 0 |

Run time 4.8 min; 73 new LLM calls, 215 served from cache.
