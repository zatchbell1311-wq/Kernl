# Memory comparison: DSPM, LLM summary, Top-K (BM25), Recent window

Model (memory and answers): `groq/openai/gpt-oss-20b`

Same token budget for every system (dspm token counter). DSPM also gets its fixed tag legend (about 170 tokens, outside the budget), as the Claude Code hook sends it. Top-K = BM25 over ~100-token chunks of the raw turns. Answers are scored by keyword match (long chats) or against the gold belief state (MultiWOZ).

## MultiWOZ 2.2 test (12 dialogues, 200 turns, budget 150 tokens)

| System | Joint goal | Joint goal, dialogues with changes (7) | Slot recall | Slot precision | Stale values given | Context tokens (avg) | LLM calls / dialogue (memory) | LLM tokens / dialogue (memory) | Query ms | Failed turns / answer errors |
|---|---|---|---|---|---|---|---|---|---|---|
| DSPM | 8.3% | 0.0% | 59.6% | 83.1% | 0/9 | 134 | 18.8 | 29,066 | 3.1 | 0 / 0 |
| LLM summary | 0.0% | 0.0% | 65.7% | 81.2% | 0/9 | 91 | 16.7 | 12,749 | 0.0 | 7 / 0 |
| Top-K (BM25) | 0.0% | 0.0% | 25.3% | 78.1% | 3/9 | 100 | 0.0 | 0 | 1.4 | 0 / 0 |
| Recent window | 8.3% | 0.0% | 24.2% | 82.8% | 1/9 | 143 | 0.0 | 0 | 0.4 | 0 / 0 |

Run time 7.8 min; 302 new LLM calls, 171 served from cache.
