# Memory comparison: DSPM hybrid, Top-K + recent turns, filling the window, Top-K + recent turns, Summary + recent turns, Summary + recent turns + DSPM hook memory, Recent window, Full history

Model (memory and answers): `groq/openai/gpt-oss-120b`

Same token budget for every system (dspm token counter). DSPM also gets its fixed tag legend (outside the budget), as the Claude Code hook sends it. Top-K = BM25 over ~100-token chunks of the raw turns. Answers are scored by keyword match (long chats) or against the gold belief state (MultiWOZ). DSPM extraction: 8 turn(s) per call, grouped layout. DSPM hybrid: recall=both (what is relevant to the question and not in the prompt yet: memory items the frozen block left out, then excerpts of the turns moved into the memory, in the room the window has left, at the end of the prompt). Window systems (hybrid, summary + recent turns, Top-K + recent turns): the budget is the size of the whole history part of the prompt, recent turns included. Summary + recent turns + DSPM hook memory: Claude Code after a compaction with the DSPM hook, i.e. summary + recent turns plus the block the hook injects with the question (its default settings: 600 tokens, ranked by the question), on top of the window.

## Long conversations (1 chats, held-out set, 74 turns, 25 questions, budget 1500 tokens)

| System | Accuracy | Stable facts | Changed values | Cancelled items | Exact values | Stale answers | Unknown | Wrong | Context tokens (avg) | LLM calls (memory) | LLM tokens (memory) | Query ms | Failed turns / answer errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DSPM hybrid | 100.0% (25/25) | 8/8 | 8/8 | 3/3 | 6/6 | 0 | 0 | 0 | 1430 | 8 | 25,944 | 1.6 | 0 / 0 |
| Top-K + recent turns, filling the window | 100.0% (25/25) | 8/8 | 8/8 | 3/3 | 6/6 | 0 | 0 | 0 | 903 | 0 | 0 | 0.4 | 0 / 0 |
| Top-K + recent turns | 100.0% (25/25) | 8/8 | 8/8 | 3/3 | 6/6 | 0 | 0 | 0 | 862 | 0 | 0 | 0.3 | 0 / 0 |
| Summary + recent turns | 100.0% (25/25) | 8/8 | 8/8 | 3/3 | 6/6 | 0 | 0 | 0 | 1376 | 3 | 5,704 | 0.0 | 0 / 0 |
| Summary + recent turns + DSPM hook memory | 100.0% (25/25) | 8/8 | 8/8 | 3/3 | 6/6 | 0 | 0 | 0 | 2103 | 16 | 49,663 | 6.1 | 0 / 0 |
| Recent window | 68.0% (17/25) | 2/8 | 8/8 | 3/3 | 4/6 | 0 | 7 | 1 | 1461 | 0 | 0 | 6.0 | 0 / 0 |
| Full history | 100.0% (25/25) | 8/8 | 8/8 | 3/3 | 6/6 | 0 | 0 | 0 | 2961 | 0 | 0 | 0.0 | 0 / 0 |

Run time 2.2 min; 114 new LLM calls, 88 served from cache.
