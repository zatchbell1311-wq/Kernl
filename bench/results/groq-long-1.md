# Memory comparison: DSPM, LLM summary, Top-K (BM25), Recent window

Model (memory and answers): `groq/openai/gpt-oss-120b`

Same token budget for every system (dspm token counter). DSPM also gets its fixed tag legend (about 170 tokens, outside the budget), as the Claude Code hook sends it. Top-K = BM25 over ~100-token chunks of the raw turns. Answers are scored by keyword match (long chats) or against the gold belief state (MultiWOZ).

Run time 25.2 min; 437 new LLM calls, 0 served from cache.
