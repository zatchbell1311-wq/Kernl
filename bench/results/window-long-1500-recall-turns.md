# Memory comparison: DSPM hybrid, Summary + recent turns, Top-K + recent turns, Recent window, Full history

Model (memory and answers): `groq/openai/gpt-oss-120b`

Same token budget for every system (dspm token counter). DSPM also gets its fixed tag legend (outside the budget), as the Claude Code hook sends it. Top-K = BM25 over ~100-token chunks of the raw turns. Answers are scored by keyword match (long chats) or against the gold belief state (MultiWOZ). DSPM extraction: 8 turn(s) per call, grouped layout. DSPM hybrid: recall=turns (what is relevant to the question and not in the prompt yet: excerpts of the turns moved into the memory, in the room the window has left, at the end of the prompt). Window systems (hybrid, summary + recent turns, Top-K + recent turns): the budget is the size of the whole history part of the prompt, recent turns included.

## Long conversations (2 chats, 156 turns, 50 questions, budget 1500 tokens)

| System | Accuracy | Stable facts | Changed values | Cancelled items | Exact values | Stale answers | Unknown | Wrong | Context tokens (avg) | LLM calls (memory) | LLM tokens (memory) | Query ms | Failed turns / answer errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DSPM hybrid | 96.0% (48/50) | 18/18 | 14/16 | 4/4 | 12/12 | 0 | 1 | 1 | 1447 | 22 | 81,536 | 1.7 | 0 / 0 |
| Summary + recent turns | 76.0% (38/50) | 12/18 | 14/16 | 4/4 | 8/12 | 0 | 9 | 3 | 1163 | 13 | 27,527 | 0.0 | 0 / 0 |
| Top-K + recent turns | 90.0% (45/50) | 18/18 | 11/16 | 4/4 | 12/12 | 2 | 3 | 0 | 940 | 0 | 0 | 0.2 | 0 / 0 |
| Recent window | 62.0% (31/50) | 9/18 | 14/16 | 4/4 | 4/12 | 0 | 16 | 3 | 1472 | 0 | 0 | 2.4 | 0 / 0 |
| Full history | 100.0% (50/50) | 18/18 | 16/16 | 4/4 | 12/12 | 0 | 0 | 0 | 3962 | 0 | 0 | 0.0 | 0 / 0 |

Run time 1.4 min; 33 new LLM calls, 252 served from cache.
