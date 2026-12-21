# DialogKit d003: compressed dialogue -> 40 of 134 single-choice questions (fixed sample, seed 42)

Reader `qwen/qwen3.8-27b` (reasoning none, temperature 0, 8 answer tokens), DialogKit's prompts, answer shuffling (seed 42) and letter parser. DSPM extraction: `openai/gpt-oss-120b`, 8 turn(s) per call, grouped layout. Tokens counted with the same counter for every text (original: 3,909).

| Method | Tokens | % of original | Accuracy | No answer | Accuracy when answered | Source |
|---|---|---|---|---|---|---|
| Original dialogue (ceiling) | 3,909 | 100% | 100% (40/40) | 0 | 100% | uncompressed |
| Frontier-style summary by Claude Opus 5.5 (DialogKit p02 prompt, written without seeing the questions) | 1,065 | 27% | 100% (40/40) | 0 | 100% | dialogkit-d003-frontier-style-opus55.txt |
| DSPM grouped (budget 1065) | 1,045 | 27% | 90% (36/40) | 0 | 90% | 89 items from 21 extraction calls (8 turns each), mode full, 0 constraints/decisions left out |
| DSPM grouped + prose (budget 1065) | 1,048 | 27% | 92% (37/40) | 0 | 92% | 89 items from 21 extraction calls (8 turns each); style prose |

Reader: 80 cached, 80 new calls; extraction: 0 cached, 21 new calls; 145s scoring.
