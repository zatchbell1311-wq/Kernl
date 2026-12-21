# HybridMemory and prompt caching

Replay of the long chats (`openai/gpt-oss-120b` extraction, from the reply cache; no new calls) with a 1500-token window. The prompt before every user turn is the memory block plus the recent turns (what `HybridMemory.as_text()` returns) against the full history. *New tokens* = tokens after the longest common prefix with the previous prompt.

| Chat | Turns | Full history: prompt tokens (sum) / new | Hybrid: prompt tokens (sum) / new | Hybrid prompt tokens saved | Hybrid tokens new vs full | Checkpoints | Extraction calls / tokens |
|---|---|---|---|---|---|---|---|
| ledgerly-dev-project | 86 | 100,860 / 4,468 | 47,753 / 12,182 | 53% | 2.7x | 8 | 13 / 54,778 |
| lisbon-family-trip | 70 | 56,475 / 3,148 | 33,817 / 6,651 | 40% | 2.1x | 4 | 9 / 26,758 |

Replay: 22 cached replies, 0 new calls.
