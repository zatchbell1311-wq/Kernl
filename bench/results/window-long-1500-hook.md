# Memory comparison: Summary + recent turns, Summary + recent turns + DSPM hook memory, DSPM hybrid, Full history

Model (memory and answers): `groq/openai/gpt-oss-120b`

Same token budget for every system (dspm token counter). DSPM also gets its fixed tag legend (outside the budget), as the Claude Code hook sends it. Top-K = BM25 over ~100-token chunks of the raw turns. Answers are scored by keyword match (long chats) or against the gold belief state (MultiWOZ). DSPM extraction: 8 turn(s) per call, grouped layout. DSPM hybrid: recall=both (what is relevant to the question and not in the prompt yet: memory items the frozen block left out, then excerpts of the turns moved into the memory, in the room the window has left, at the end of the prompt). Window systems (hybrid, summary + recent turns, Top-K + recent turns): the budget is the size of the whole history part of the prompt, recent turns included. Summary + recent turns + DSPM hook memory: Claude Code after a compaction with the DSPM hook, i.e. summary + recent turns plus the block the hook injects with the question (its default settings: 600 tokens, ranked by the question), on top of the window.

## Long conversations (2 chats, 156 turns, 50 questions, budget 1500 tokens)

| System | Accuracy | Stable facts | Changed values | Cancelled items | Exact values | Stale answers | Unknown | Wrong | Context tokens (avg) | LLM calls (memory) | LLM tokens (memory) | Query ms | Failed turns / answer errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Summary + recent turns | 76.0% (38/50) | 12/18 | 14/16 | 4/4 | 8/12 | 0 | 9 | 3 | 1163 | 13 | 27,527 | 0.0 | 0 / 0 |
| Summary + recent turns + DSPM hook memory | 96.0% (48/50) | 17/18 | 16/16 | 4/4 | 11/12 | 0 | 0 | 2 | 1885 | 43 | 140,756 | 12.8 | 0 / 0 |
| DSPM hybrid | 96.0% (48/50) | 18/18 | 14/16 | 4/4 | 12/12 | 0 | 1 | 1 | 1450 | 22 | 81,536 | 4.4 | 0 / 0 |
| Full history | 100.0% (50/50) | 18/18 | 16/16 | 4/4 | 12/12 | 0 | 0 | 0 | 3962 | 0 | 0 | 0.0 | 0 / 0 |

Run time 5.7 min; 80 new LLM calls, 198 served from cache.
