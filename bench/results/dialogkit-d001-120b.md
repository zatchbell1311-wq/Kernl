# DialogKit d001: compressed dialogue -> 50 single-choice questions

Reader `qwen/qwen3.8-27b` (reasoning none, temperature 0, 8 answer tokens), DialogKit's prompts, answer shuffling (seed 42) and letter parser. DSPM extraction: `openai/gpt-oss-120b`, 8 turn(s) per call, grouped layout. Tokens counted with the same counter for every text (original: 2,953).

| Method | Tokens | % of original | Accuracy | No answer | Accuracy when answered | Source |
|---|---|---|---|---|---|---|
| Original dialogue (ceiling) | 2,953 | 100% | 100% (50/50) | 0 | 100% | uncompressed |
| Frontier: Sonnet 5.5 Medium (p02) | 995 | 34% | 94% (47/50) | 0 | 94% | compress.Frontier.p02.d001.toml target 600 |
| Frontier: ChatGPT default (p02) | 1,002 | 34% | 92% (46/50) | 0 | 92% | compress.Frontier.p02.d001.toml target 600 |
| DSPM grouped (budget 1000) | 994 | 34% | 76% (38/50) | 0 | 76% | 104 items from 12 extraction calls (8 turns each), mode full, 0 constraints/decisions left out |
| DSPM grouped + prose (budget 1000) | 988 | 33% | 90% (45/50) | 0 | 90% | 104 items from 12 extraction calls (8 turns each); style prose |

Reader: 150 cached, 100 new calls; extraction: 0 cached, 12 new calls; 160s scoring.
