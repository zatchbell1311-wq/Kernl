# DSPM and prompt caching

Replay of the long chats (`openai/gpt-oss-120b` extraction, from the reply cache; no new calls). Budget 500 tokens, the last 2 raw turns after the memory. Prompts are built before every user turn. *New tokens* = tokens after the longest common prefix with the previous prompt, i.e. what a prefix cache cannot reuse.

| Chat | Turns | A: prompt tokens (sum) | A: new tokens | A+C type: prompt / new | A+C stable: prompt / new | Memory prefix reused (type / stable) | Memory lines changed per turn | DSPM extraction tokens (prompt + completion) | of which fixed system prompt |
|---|---|---|---|---|---|---|---|---|---|
| ledgerly-dev-project | 86 | 100,860 | 4,468 | 24,608 / 21,212 | 24,608 / 16,732 | 18% / 41% | 38% | 238,247 | 56,515 |
| lisbon-family-trip | 70 | 56,475 | 3,148 | 18,176 / 14,641 | 18,176 / 13,124 | 26% / 35% | 27% | 173,556 | 45,720 |

Replay: 161 cached replies, 0 new calls.
