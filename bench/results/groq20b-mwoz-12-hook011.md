# Memory comparison: Full history, Summary + recent turns, Summary + recent turns + DSPM hook memory, Summary + recent turns + DSPM hook memory and quoted turns, DSPM

Model (memory and answers): `groq/openai/gpt-oss-20b`

Same token budget for every system (dspm token counter). DSPM also gets its fixed tag legend (outside the budget), as the Claude Code hook sends it. Top-K = BM25 over ~100-token chunks of the raw turns. Answers are scored by keyword match (long chats) or against the gold belief state (MultiWOZ). DSPM extraction: 8 turn(s) per call, grouped layout. Window systems (hybrid, summary + recent turns, Top-K + recent turns): the budget is the size of the whole history part of the prompt, recent turns included. Summary + recent turns + DSPM hook memory: Claude Code after a compaction with the DSPM hook, i.e. summary + recent turns plus the block the hook injects with the question (its default settings: 600 tokens, ranked by the question), on top of the window. With quoted turns: the same, plus the excerpts of the compacted turns the hook quotes for the question (2,000 tokens for a question, 400 for an instruction).

## MultiWOZ 2.2 test (12 dialogues, 200 turns, budget 150 tokens)

| System | Joint goal | Joint goal, dialogues with changes (7) | Slot recall | Slot precision | Stale values given | Context tokens (avg) | LLM calls / dialogue (memory) | LLM tokens / dialogue (memory) | Query ms | Failed turns / answer errors |
|---|---|---|---|---|---|---|---|---|---|---|
| Full history | 25.0% | 28.6% | 76.8% | 85.4% | 0/9 | 323 | 0.0 | 0 | 0.0 | 0 / 0 |
| Summary + recent turns | 8.3% | 0.0% | 39.4% | 84.8% | 0/9 | 119 | 3.8 | 2,980 | 0.0 | 9 / 0 |
| Summary + recent turns + DSPM hook memory | 8.3% | 0.0% | 57.6% | 90.5% | 0/9 | 476 | 9.1 | 15,280 | 3.1 | 9 / 0 |
| Summary + recent turns + DSPM hook memory and quoted turns | 8.3% | 0.0% | 57.6% | 86.4% | 0/9 | 512 | 9.1 | 15,280 | 2.7 | 9 / 0 |
| DSPM | 0.0% | 0.0% | 58.6% | 90.6% | 1/9 | 129 | 2.6 | 7,386 | 4.3 | 0 / 0 |

Run time 2.7 min; 150 new LLM calls, 204 served from cache.
