# DialogKit d003: compressed dialogue -> 40 of 134 single-choice questions (fixed sample, seed 42)

Reader `qwen/qwen3.8-27b` (reasoning none, temperature 0, 8 answer tokens), DialogKit's prompts, answer shuffling (seed 42) and letter parser. DSPM extraction: `qwen/qwen3.8-27b`, 8 turn(s) per call, grouped layout. Tokens counted with the same counter for every text (original: 3,909).

| Method | Tokens | % of original | Accuracy | No answer | Accuracy when answered | Source |
|---|---|---|---|---|---|---|
| Original dialogue (ceiling) | 3,909 | 100% | 100% (40/40) | 0 | 100% | uncompressed |
| Frontier-style summary by Claude Opus 5.5 (DialogKit p02 prompt, written without seeing the questions) | 1,065 | 27% | 100% (40/40) | 0 | 100% | d003_frontier_style_opus.txt |
| DSPM grouped + prose (budget 1065) | 1,055 | 27% | 90% (36/40) | 0 | 90% | 102 items from 21 extraction calls (8 turns each); style memory (rewrite lost items that do not fit back) |

Reader: 6 cached, 114 new calls; extraction: 21 cached, 0 new calls; 425s scoring.
