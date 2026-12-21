# DialogKit d001: compressed dialogue -> 50 single-choice questions

Reader `qwen/qwen3.8-27b` (reasoning none, temperature 0, 8 answer tokens), DialogKit's prompts, answer shuffling (seed 42) and letter parser. DSPM extraction: `qwen/qwen3.8-27b`, 8 turn(s) per call, grouped layout. Tokens counted with the same counter for every text (original: 2,953).

| Method | Tokens | % of original | Accuracy | No answer | Accuracy when answered | Source |
|---|---|---|---|---|---|---|
| DSPM grouped + prose (budget 1000) | 913 | 31% | 90% (45/50) | 0 | 90% | 95 items from a saved memory (bench/results/dialogkit-d001-memory-transcript.json); style prose |

Reader: 0 cached, 50 new calls; extraction: 0 cached, 0 new calls; 57s scoring.
