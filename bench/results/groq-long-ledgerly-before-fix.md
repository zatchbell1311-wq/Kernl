# Memory comparison: DSPM, LLM summary, Top-K (BM25), Recent window

Model (memory and answers): `groq/openai/gpt-oss-120b`

Same token budget for every system (dspm token counter). DSPM also gets its fixed tag legend (about 170 tokens, outside the budget), as the Claude Code hook sends it. Top-K = BM25 over ~100-token chunks of the raw turns. Answers are scored by keyword match (long chats) or against the gold belief state (MultiWOZ).

## Long conversations (1 chats, 86 turns, 27 questions, budget 500 tokens)

| System | Accuracy | Stable facts | Changed values | Cancelled items | Exact values | Stale answers | Unknown | Wrong | Context tokens (avg) | LLM calls (memory) | LLM tokens (memory) | Query ms | Failed turns / answer errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DSPM | 63.0% (17/27) | 5/10 | 5/8 | 2/2 | 5/7 | 0 | 10 | 0 | 488 | 89 | 238,247 | 9.2 | 0 / 0 |
| LLM summary | 37.0% (10/27) | 5/10 | 4/8 | 1/2 | 0/7 | 0 | 16 | 1 | 500 | 86 | 126,273 | 0.0 | 0 / 0 |
| Top-K (BM25) | 92.6% (25/27) | 9/10 | 7/8 | 2/2 | 7/7 | 0 | 2 | 0 | 375 | 0 | 0 | 0.3 | 0 / 0 |
| Recent window | 11.1% (3/27) | 2/10 | 0/8 | 0/2 | 1/7 | 0 | 22 | 2 | 495 | 0 | 0 | 3.7 | 0 / 0 |

Run time 0.0 min; 0 new LLM calls, 283 served from cache.
