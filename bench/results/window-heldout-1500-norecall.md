# Memory comparison: DSPM hybrid

Model (memory and answers): `groq/openai/gpt-oss-120b`

Same token budget for every system (dspm token counter). DSPM also gets its fixed tag legend (outside the budget), as the Claude Code hook sends it. Top-K = BM25 over ~100-token chunks of the raw turns. Answers are scored by keyword match (long chats) or against the gold belief state (MultiWOZ). DSPM extraction: 8 turn(s) per call, grouped layout. Window systems (hybrid, summary + recent turns, Top-K + recent turns): the budget is the size of the whole history part of the prompt, recent turns included. 

## Long conversations (1 chats, held-out set, 74 turns, 25 questions, budget 1500 tokens)

| System | Accuracy | Stable facts | Changed values | Cancelled items | Exact values | Stale answers | Unknown | Wrong | Context tokens (avg) | LLM calls (memory) | LLM tokens (memory) | Query ms | Failed turns / answer errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DSPM hybrid | 96.0% (24/25) | 7/8 | 8/8 | 3/3 | 6/6 | 0 | 1 | 0 | 1358 | 8 | 25,944 | 0.1 | 0 / 0 |

Run time 0.5 min; 24 new LLM calls, 9 served from cache.
