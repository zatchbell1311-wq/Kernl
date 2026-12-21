# DialogKit d001: compressed dialogue -> 50 single-choice questions

Reader `qwen/qwen3.8-27b` (reasoning none, temperature 0, 8 answer tokens), DialogKit's prompts, answer shuffling (seed 42) and letter parser. DSPM extraction: `qwen/qwen3.8-27b`. Tokens counted with the same counter for every text (original: 2,953).

| Method | Tokens | % of original | Accuracy | No answer | Accuracy when answered | Source |
|---|---|---|---|---|---|---|
| Original dialogue (ceiling) | 2,953 | 100% | 100% (50/50) | 0 | 100% | uncompressed |
| Frontier: Sonnet 5.5 Medium (p02) | 995 | 34% | 94% (47/50) | 0 | 94% | compress.Frontier.p02.d001.toml target 600 |
| Frontier: ChatGPT default (p02) | 1,002 | 34% | 92% (46/50) | 0 | 92% | compress.Frontier.p02.d001.toml target 600 |
| Gemma26B: Gemma26B_ThinkOff (p01) | 848 | 29% | 80% (40/50) | 0 | 80% | compress.Gemma26B.toml target 600 |
| DSPM: DSPM/Gemma26B (NA) | 1,082 | 37% | 80% (40/50) | 0 | 80% | compress.DSPM.toml target 1200 |
| DSPM 0.8 (budget 1000) | 991 | 34% | 70% (35/50) | 0 | 70% | 117 items from 96 extraction calls, mode prioritized, 51 constraints/decisions left out |
| DSPM 0.8 (budget 2000) | 1,968 | 67% | 86% (43/50) | 0 | 86% | 117 items from 96 extraction calls, mode prioritized, 7 constraints/decisions left out |

Reader: 350 cached, 0 new calls; extraction: 96 cached, 0 new calls; 0s scoring.
