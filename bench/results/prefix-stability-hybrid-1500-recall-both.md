# HybridMemory and prompt caching

Replay of the long chats (`openai/gpt-oss-120b` extraction, from the reply cache; no new calls) with a 1500-token window. The prompt before every user turn is the memory block plus the recent turns (what `HybridMemory.as_text()` returns), then the recall section for that user message (recall=both) against the full history. *New tokens* = tokens after the longest common prefix with the previous prompt.

| Chat | Turns | Full history: prompt tokens (sum) / new | Hybrid: prompt tokens (sum) / new | Hybrid prompt tokens saved | Hybrid tokens new vs full | Checkpoints | Extraction calls / tokens |
|---|---|---|---|---|---|---|---|
| ledgerly-dev-project | 86 | 100,860 / 4,468 | 53,153 / 17,582 | 47% | 3.9x | 8 | 13 / 54,778 |
| lisbon-family-trip | 70 | 56,475 / 3,148 | 38,374 / 11,208 | 32% | 3.6x | 4 | 9 / 26,758 |

Replay: 22 cached replies, 0 new calls.
