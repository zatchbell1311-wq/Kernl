# DSPM -- Changelog

## v0.6.5 -- 2026-12-12

### Root cause fixes -- revision tracking + adaptive budget + rate limits

**#1: Revision direction preservation** (`engine.py`)
- `_trim_numeric_first` gives directional words ("changed", "from", "to", "reduced") weight 4, higher than numbers (weight 3).
- Before: "JWT changed from 15 to 30" trimmed to "JWT 15 30 UX" -- agent reversed values (0/3).
- After: trimmed to "changed from 15 to 30" -- agent gets 3/3 correct.
- Verified: four-condition experiment scores 3/3 (was 0/3).

**#2: Adaptive CRITICAL_SHARE** (`engine.py`)
- Detects slot-heavy dialogues (MultiWOZ) and shares budget 50/50 between [CON]/[DEC] and [SLOT].
- Constraint-heavy dialogues (fintech, healthcare) still get full critical budget.
- MultiWOZ dspm_compressed SR improved from 68.42% to 73.68%.

**#3: Rate-limit-aware backoff** (`extractor.py`)
- Backoff extended from [1,2,5] (3 attempts) to [1,2,5,30,60] (5 attempts).
- Detects per-minute (OTPM) errors -> waits 60s. Detects per-day (TPD) -> raises immediately.

**#4: AsyncDSPMMemory on_budget_too_small** (`async_memory.py`)
- Constructor now accepts on_budget_too_small parameter (was missing, caused TypeError).

**Benchmark results (v0.6.5):**
- MultiWOZ: all_patches 89.47% SR at 140 tokens (13% fewer than last-k)
- Four-condition: 3/3 at 408 tokens (same as full history 3/3 at 458)
- 60-turn live: 83.8% TRR, 100% CRR, 0 fragments, byte-identical save/load

---

# DSPM — Changelog

## v0.6.4 — 2026-11-24

### Fixes for Piotr's raised issues (round 2)

**FIX-4: Batch whole-passage compression** (`engine.py`)
- New method: `DSPMEngine.compress_passage(full_text, target_tokens, query="")`
- Compresses a raw passage as one unit (splits into ~40-word chunks with unique
  slot_keys, runs the normal compress pipeline at `target_tokens`).
- This is the apples-to-apples answer to Piotr's batch baselines: feed DSPM
  the full transcript up front, get back a fixed-token summary — instead of
  forcing per-turn streaming extraction.
- Verified: target=100→50 tokens, target=200→153, target=400→204, all fit.

**FIX-5: Fragment quality at tight budgets** (`engine.py`)
- `_fit_criticals` now has a Stage 0: try dense-merge of ORIGINAL payloads
  BEFORE any per-patch trim. Previously Stage 1 trimmed every payload to
  2 words and exited, bypassing dense-merge entirely.
- Stage 1 `target_words` raised from `max(2,...)` to `max(5,...)` so payloads
  stay readable even when trim is unavoidable.
- Measured across budgets (240 criticals):
  | Budget | Before | After |
  |--------|--------|-------|
  | 725 (floor) | 240 fragments | 240 (ultra-dense by design) |
  | 2500 | 240 | 190 |
  | 3500 | 240 | **0** |
  | 5000 | 240 | **0** (dense mode) |

**v0.6.4 Extractor: reasoning-model output stripping** (`extractor.py`)
- New `_strip_reasoning()` runs before JSON parse: drops `⁠…‌`,
  `<reasoning>`, `<analysis>`, `<reflection>`, `<think>`, `antml:` blocks.
- `MAX_EXTRACTION_TOKENS` raised 2000 → 4000 (reasoning models burn tokens
  on thinking; 2000 was truncating JSON mid-array).
- Kills the gpt-oss-20b JSON-parse retry loops that caused 35-58s turns.

**v0.6.4 AsyncDSPMMemory: auto sync/async client support** (`async_memory.py`)
- New file (was missing from v0.6.3 release).
- Auto-detects via `inspect.iscoroutinefunction(client.chat.completions.create)`:
  - AsyncOpenAI clients → `await create(...)` directly
  - Sync OpenAI clients → wrapped with `asyncio.to_thread(...)` so calls
    still run concurrently across turns
- Fixes: `TypeError: object ChatCompletion can't be used in 'await' expression`
- 2-pass design preserved: Pass 1 concurrent extraction (semaphore-bounded),
  Pass 2 sequential merge (order-sensitive within slot_key).

---

## v0.6.3 — 2026-11-23

### Fixes for Piotr's raised issues (round 1)

**FIX-1: Budget floor graceful handling** (`memory.py`)
- New parameter: `DSPMMemory(budget=..., on_budget_too_small="expand")`.
  When budget < CRR floor, auto-expands above floor with logged warning,
  retries compression (up to 2 retries, escalating margin).
  Default stays `"raise"` — backward compatible.
- New method `mem.required_budget()` — check floor BEFORE running a batch.
- `stats` exposes `required_budget`, `budget_expansions`, `dense_mode`.

**FIX-2: Memory merge is O(N), not O(N²)** (`extractor.py`)
- `merge_into_memory` now maintains fingerprint + slot_key indexes.
- Measured: 5000 patches merged in 0.001s; 2500 incremental into 2500-memory
  in 1.2s total (old O(N²) shape was a ceiling for batch pipelines).
- Semantics verified identical: fingerprint dedup, revision-overlap
  replacement, append order. Removals by identity (`is`), not `__eq__`.

**FIX-3: Save/load clean resume** (`memory.py`)
- `load(path, mode="replace"|"merge")` — `replace` clears memory first
  (clean resume), `merge` preserves existing (default, backward compatible).
- Round-trip verified byte-identical: `save → load(replace) → get_context`
  produces the exact same context string.
- `turn_index` and EMA state persisted.

**FIX-6: Tag legend helper + multi-party payloads** (`memory.py`)
- `mem.get_tag_legend()` returns a ready-to-paste legend string for all
  7 tags ([CON], [DEC], [SLOT], [CODE], [EQ], [ENT], [STR]).
- Multi-party speaker-attributed payloads preserved through full pipeline.
