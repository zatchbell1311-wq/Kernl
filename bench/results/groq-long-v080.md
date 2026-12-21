# Memory comparison: DSPM, LLM summary, Top-K (BM25), Recent window

Model (memory and answers): `groq/openai/gpt-oss-120b`

Same token budget for every system (dspm token counter). DSPM also gets its fixed tag legend (about 170 tokens, outside the budget), as the Claude Code hook sends it. Top-K = BM25 over ~100-token chunks of the raw turns. Answers are scored by keyword match (long chats) or against the gold belief state (MultiWOZ).

## Long conversations (2 chats, 156 turns, 50 questions, budget 500 tokens)

| System | Accuracy | Stable facts | Changed values | Cancelled items | Exact values | Stale answers | Unknown | Wrong | Context tokens (avg) | LLM calls (memory) | LLM tokens (memory) | Query ms | Failed turns / answer errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DSPM | 94.0% (47/50) | 18/18 | 13/16 | 4/4 | 12/12 | 0 | 0 | 3 | 480 | 161 | 411,803 | 2.4 | 0 / 0 |
| LLM summary | 58.0% (29/50) | 13/18 | 11/16 | 2/4 | 3/12 | 0 | 20 | 1 | 500 | 156 | 218,379 | 0.0 | 0 / 0 |
| Top-K (BM25) | 90.0% (45/50) | 17/18 | 12/16 | 4/4 | 12/12 | 1 | 4 | 0 | 338 | 0 | 0 | 0.1 | 0 / 0 |
| Recent window | 10.0% (5/50) | 3/18 | 0/16 | 0/4 | 2/12 | 0 | 41 | 4 | 495 | 0 | 0 | 1.7 | 0 / 0 |

Run time 0.3 min; 23 new LLM calls, 494 served from cache.
