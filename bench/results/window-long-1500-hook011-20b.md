# Memory comparison: Full history, Summary + recent turns, Summary + recent turns + DSPM hook memory, Summary + recent turns + DSPM hook memory and quoted turns

Model (memory and answers): `groq/openai/gpt-oss-20b`

Same token budget for every system (dspm token counter). DSPM also gets its fixed tag legend (outside the budget), as the Claude Code hook sends it. Top-K = BM25 over ~100-token chunks of the raw turns. Answers are scored by keyword match (long chats) or against the gold belief state (MultiWOZ). DSPM extraction: 8 turn(s) per call, grouped layout. Window systems (hybrid, summary + recent turns, Top-K + recent turns): the budget is the size of the whole history part of the prompt, recent turns included. Summary + recent turns + DSPM hook memory: Claude Code after a compaction with the DSPM hook, i.e. summary + recent turns plus the block the hook injects with the question (its default settings: 600 tokens, ranked by the question), on top of the window. With quoted turns: the same, plus the excerpts of the compacted turns the hook quotes for the question (2,000 tokens for a question, 400 for an instruction).

## Long conversations (2 chats, 156 turns, 50 questions, budget 1500 tokens)

| System | Accuracy | Stable facts | Changed values | Cancelled items | Exact values | Stale answers | Unknown | Wrong | Context tokens (avg) | LLM calls (memory) | LLM tokens (memory) | Query ms | Failed turns / answer errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Full history | 100.0% (50/50) | 18/18 | 16/16 | 4/4 | 12/12 | 0 | 0 | 0 | 3962 | 0 | 0 | 0.0 | 0 / 0 |
| Summary + recent turns | 46.0% (23/50) | 9/18 | 8/16 | 2/4 | 4/12 | 2 | 20 | 5 | 1028 | 8 | 24,387 | 0.0 | 82 / 0 |
| Summary + recent turns + DSPM hook memory | 98.0% (49/50) | 17/18 | 16/16 | 4/4 | 12/12 | 0 | 1 | 0 | 1745 | 51 | 187,523 | 8.1 | 88 / 0 |
| Summary + recent turns + DSPM hook memory and quoted turns | 100.0% (50/50) | 18/18 | 16/16 | 4/4 | 12/12 | 0 | 0 | 0 | 1877 | 39 | 138,300 | 6.8 | 95 / 0 |

Run time 9.2 min; 285 new LLM calls, 21 served from cache.
