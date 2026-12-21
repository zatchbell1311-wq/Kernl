# Memory comparison: DSPM, LLM summary, Top-K (BM25), Recent window

Model (memory and answers): `groq/openai/gpt-oss-120b`

Same token budget for every system (dspm token counter). DSPM also gets its fixed tag legend (about 170 tokens, outside the budget), as the Claude Code hook sends it. Top-K = BM25 over ~100-token chunks of the raw turns. Answers are scored by keyword match (long chats) or against the gold belief state (MultiWOZ).

## MultiWOZ 2.2 test (1 dialogues, 14 turns, budget 150 tokens)

| System | Joint goal | Joint goal, dialogues with changes (1) | Slot recall | Slot precision | Stale values given | Context tokens (avg) | LLM calls / dialogue (memory) | LLM tokens / dialogue (memory) | Query ms | Failed turns / answer errors |
|---|---|---|---|---|---|---|---|---|---|---|
| DSPM | 0.0% | 0.0% | 33.3% | 100.0% | 0/1 | 142 | 14.0 | 21,125 | 1.4 | 0 / 0 |
| LLM summary | 0.0% | 0.0% | 77.8% | 100.0% | 0/1 | 92 | 14.0 | 8,615 | 0.0 | 0 / 0 |
| Top-K (BM25) | 0.0% | 0.0% | 22.2% | 66.7% | 1/1 | 93 | 0.0 | 0 | 0.1 | 0 / 0 |
| Recent window | 0.0% | 0.0% | 22.2% | 100.0% | 0/1 | 143 | 0.0 | 0 | 0.3 | 0 / 0 |

Run time 3.5 min; 32 new LLM calls, 0 served from cache.
