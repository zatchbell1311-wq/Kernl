# DialogKit d001: compressed dialogue -> 50 single-choice questions

Reader `qwen/qwen3.8-27b` (reasoning none, temperature 0, 8 answer tokens), DialogKit's prompts, answer shuffling (seed 42) and letter parser. DSPM extraction: `qwen/qwen3.8-27b`, 8 turn(s) per call, grouped layout. Tokens counted with the same counter for every text (original: 2,953).

| Method | Tokens | % of original | Accuracy | No answer | Accuracy when answered | Source |
|---|---|---|---|---|---|---|
| Original dialogue (ceiling) | 2,953 | 100% | 100% (50/50) | 0 | 100% | uncompressed |
| Frontier: Sonnet 5.5 Medium (p02) | 995 | 34% | 94% (47/50) | 0 | 94% | compress.Frontier.p02.d001.toml target 600 |
| Frontier: ChatGPT default (p02) | 1,002 | 34% | 92% (46/50) | 0 | 92% | compress.Frontier.p02.d001.toml target 600 |
| Gemma26B: Gemma26B_ThinkOff (p01) | 848 | 29% | 80% (40/50) | 0 | 80% | compress.Gemma26B.toml target 600 |
| DSPM: DSPM/Gemma26B (NA) | 1,082 | 37% | 80% (40/50) | 0 | 80% | compress.DSPM.toml target 1200 |
| DSPM grouped (budget 1000) | 987 | 33% | 80% (40/50) | 0 | 80% | 95 items from a saved memory (bench/results/dialogkit-d001-memory-transcript.json), mode full, 0 constraints/decisions left out |
| DSPM grouped + prose (budget 1000) | 932 | 32% | 88% (44/50) | 0 | 88% | 95 items from a saved memory (bench/results/dialogkit-d001-memory-transcript.json); style prose, 1 item(s) added back |

Reader: 300 cached, 50 new calls; extraction: 0 cached, 0 new calls; 6062s scoring.
