# Memory comparison: DSPM hybrid, Full history

Model (memory and answers): `groq/openai/gpt-oss-120b`

Same token budget for every system (dspm token counter). DSPM also gets its fixed tag legend (outside the budget), as the Claude Code hook sends it. Top-K = BM25 over ~100-token chunks of the raw turns. Answers are scored by keyword match (long chats) or against the gold belief state (MultiWOZ). DSPM extraction: 8 turn(s) per call, grouped layout. Window systems (hybrid, summary + recent turns, Top-K + recent turns): the budget is the size of the whole history part of the prompt, recent turns included.

## Long conversations (2 chats, 156 turns, 50 questions, budget 20000 tokens)

| System | Accuracy | Stable facts | Changed values | Cancelled items | Exact values | Stale answers | Unknown | Wrong | Context tokens (avg) | LLM calls (memory) | LLM tokens (memory) | Query ms | Failed turns / answer errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DSPM hybrid | 100.0% (50/50) | 18/18 | 16/16 | 4/4 | 12/12 | 0 | 0 | 0 | 3962 | 0 | 0 | 0.1 | 0 / 0 |
| Full history | 100.0% (50/50) | 18/18 | 16/16 | 4/4 | 12/12 | 0 | 0 | 0 | 3962 | 0 | 0 | 0.0 | 0 / 0 |

Run time 0.0 min; 0 new LLM calls, 100 served from cache.
