# Changelog

## Unreleased

Found by public benchmarks run against BM25, a rolling summary and Mem0: LoCoMo (2 conversations,
233 questions) and MemoryAgentBench FactConsolidation (later facts overwrite earlier ones).

### Added
- **Turn times**: `add_turn(role, text, time=...)`, and `add_turns` takes `(role, text, time)` tuples or dicts
  with `time`, `timestamp` or `date`. Each item keeps the time of the turn that stated it (`meta["time"]`, saved
  with the memory). `show_time=True` (`DSPMEngine`, `DSPMMemory`) prints it in the context, counted inside the
  budget. Off by default, so existing contexts are unchanged. The async API does not take times yet.

### Fixed
- **Batched extraction lost updates when the model mislabelled turns**: with numbered input the model sometimes
  labelled items with list numbers instead of turn numbers. Items labelled with an earlier turn were dropped, and
  items labelled past the batch all landed on its last turn and showed as conflicts. An item is now placed on the
  turn whose text states it; one that no turn of the batch supports is still skipped (earlier turn) or put on the
  last turn.

### Measured
- 437 tests pass.
- MemoryAgentBench FactConsolidation, single-hop, 6K tokens of facts (reader gpt-oss-20b, ~1,000-token context):
  70 -> 77/100 with the turn fix (BM25 95, full text 85).
- LoCoMo, same 233 questions, ~1,000-token context, answers gpt-oss-120b: DSPM as released 92; with turn times
  (recency off) 116; turn times plus 600 tokens of quoted excerpts 145 (BM25 150, rolling summary 31).

### Known limits
- At 32K tokens of facts (MemoryAgentBench) DSPM scores 13/100: the extractor typed 126 plain facts as
  constraints or decisions, which alone exceed a 1,000-token budget, so no other item fits.

## 0.11.1 (2026-12-21)

Two bugs found by a torture test of the installed hook with real extraction (gpt-oss-120b): rule changes,
a cancelled rule, a corrected date, a pasted email with an injected instruction, a fake API key, a broken
transcript line and 220 near-identical pasted log lines.

### Fixed
- **False conflict between ruling a value out and naming another**: "the launch city must not be Warsaw" and
  "the launch city is Gdansk" in one turn were flagged `[CONFLICTING STATEMENTS]`. A negated statement that
  excludes a different value is now compatible with the positive one. A limit against a value
  ("must not exceed 0.5%" vs "at most 5%") still conflicts.
- **A pasted list could fill the injected memory**: 220 "Vendor notes, item N" lines became 77 near-identical
  `[ENT]` facts. New `template_keep` option (`DSPMEngine`, `DSPMMemory`, default off): at most N selected
  entity/structure items that differ only in their numbers. The Claude Code hook uses 2.

### Measured
- 429 tests pass. Torture rerun: 0 conflicts, 1 vendor-note line, all other checks unchanged
  (timeout 45 with "(was 30 seconds)", fee 0.5% kept against the injected 5%, key redacted, deadline March 10).

## 0.11.0 (2026-12-20)

Goal: answer questions about earlier conversation with what was actually said, not only extracted facts
(a live test: asked to summarize a long pasted conversation, the hook gave a few facts, because the 51K-character paste had been cut
to 8,000 characters and the memory keeps no narrative).

### Added
- **Turn archive** (`dspm/archive.py`, `TurnArchive`): the hook stores every prompt and reply as short
  excerpts (about 120 tokens, split at sentences) in `~/.claude/dspm/memory/<scope>.turns.jsonl` and
  searches them with BM25. No LLM call; its own cursor, so it also fills for turns extracted before.
- **Quoted recall in `UserPromptSubmit`**: under the facts, the hook quotes the excerpts most relevant to the
  message that Claude no longer has (other sessions of the folder, or turns before the last compaction,
  marked at `PreCompact`), each once per session, labelled who said it and when.  Messages about the past
  (`summarize`, `earlier`, `what did we decide`, `conversation with`, ...) get `DSPM_HOOK_DEEP_BUDGET` (2000
  tokens, one matching word per excerpt); other questions 2000 tokens, two matching words; instructions
  `DSPM_HOOK_RECALL_BUDGET` (400), two matching words of which one is distinctive (in at most 3% of the
  excerpts), so a prompt of common words quotes nothing.  An excerpt that only repeats the message is never
  quoted.  `DSPM_HOOK_RECALL=0` turns it off; `DSPM_HOOK_ARCHIVE_MAX` (20,000 excerpts) caps the archive,
  oldest dropped first.  `dspm hook report` shows the archive and the excerpts quoted.
- **Long turns are split, not cut** (`DSPM_HOOK_SPLIT_LONG`, default on): a turn longer than
  `max_turn_chars` is extracted in parts, `(part i of n)`.
- `bench/compare.py` system `compact_hook_recall`: `compact_hook` plus the excerpts of the compacted turns
  the hook would quote (`claude_hook.select_excerpts`).
- `bench/answer_quality.py`: replays a real Claude Code transcript after its last compaction and grades
  answers to fixed questions point by point (compaction summary alone, the 0.10 hook, with split turns,
  with quoted recall).

### Changed
- `dspm hook reset` also deletes the archive; `dspm hook show "<prompt>"` also prints the excerpts a new chat in the
  folder would get for that prompt.
- Background-task notices (`<task-notification>`) are not prompts: they are not extracted or archived, and
  the hook injects nothing for them (it used to rank the memory by the notice's text).

### Measured
- **A real Claude Code chat** (`bench/answer_quality.py`, this project's own 89-turn transcript, frozen; 19 questions
  written before any run; gpt-oss-120b answers and grades each key point; the compaction summary trimmed to the
  2,500 tokens that best match each question, because Groq's free tier takes 8,000 tokens per request): summary
  only 35%, + the 0.10 hook 35%, + facts from split long messages 36%, + quoted recall 65% (first version) and
  **80%** (as released: every question gets the large budget, notices skipped); on the 11 questions about a long
  pasted conversation 3% -> 70%; wrong claims 17 (summary only) -> 4. The release rules were set after seeing the
  first run on these questions, so 80% is not a held-out result. The transcript, questions and answers are private
  and not in the repository.
- **Long chats after a compaction** (`bench/compare.py --systems compact_hook,compact_hook_recall`, 1,500-token
  window, gpt-oss-20b): 0.10 hook 98% (49/50), with quotes 100% (50/50), +132 prompt tokens.  Summary only is not
  comparable in this run (gpt-oss-20b returned empty summaries for 82 turns): `bench/results/window-long-1500-hook011-20b.md`.
- **MultiWOZ** (12 dialogues, 150 tokens, gpt-oss-20b): slot recall 57.6% with and without quotes (summary only
  39.4%); quotes cost 4 points of precision: `bench/results/groq20b-mwoz-12-hook011.md`.
- The 0.11.0 wheel passes the full suite (426 tests) on Python 3.9.25 and 3.13.18 in clean virtual environments;
  an end-to-end run of the installed hook (14 checks, no API key) passes; a prompt takes about 0.5 s with a small
  archive and about 1.4 s at the 20,000-excerpt cap.

## 0.10.0 (2026-12-18)

Goal: stop losing where DSPM was behind (full history while the chat fits, frontier summaries on dialogue
compression) and cut the cost of keeping the memory.  Everything below is opt-in or changes only what was
measured to help; the defaults of `DSPMMemory` keep their 0.9 behaviour (one call per turn when you call
`add_turn`, `layout="lines"`).

### Added
- **`HybridMemory`** (`dspm/hybrid.py`): the history word for word while it fits in `window_tokens`
  (the messages are the turns unchanged, no LLM call), then, past the window, a *checkpoint* moves the oldest
  turns into a DSPM memory (batched extraction) and renders it once, query-independent, within `memory_budget`.
  The memory block stays exactly the same until the next checkpoint, so the prompt only grows at the end
  between checkpoints (provider prompt caches keep working).  `messages()`, `as_text()`, `add_turn_async()`,
  `checkpoint()`, `save()` / `load()`, `stats`.  A failed extraction keeps those turns word for word and
  retries them at the next checkpoint.
- **`HybridMemory(recall=...)`**: question-aware recall past the window, opt-in.  `messages(new_message=...)`
  and `as_text(query=...)` add, in the room the window has left and just before the new message (so the
  prefix stays cacheable), what is relevant to that message and not in the prompt yet: `"memory"`, the memory
  items the frozen block left out, best match first (current items only); `"turns"`, excerpts of the turns
  moved into the memory, found by BM25 (or your embedder); `"both"` / `True`, items in at most half the room,
  then excerpts.  No LLM call.  `recall_tokens` keeps room free for it at checkpoints (default 0).
- **Batched extraction**: `DSPMMemory.add_turns(turns, batch_turns=N)` and `add_transcript(..., batch_turns=8)`
  (default 8) extract up to N turns per LLM call; each batch sees the memory built from the batches before it;
  items carry their turn, so a revision inside one batch resolves like one across turns.  Async: `add_turns_async`.
  New `extract_turns` / `aextract_turns` and `batch_max_tokens`.
- **`layout="grouped"`** (`DSPMEngine`, `DSPMMemory`): sections (rules, decisions, current values, facts, ...)
  with one line per subject, `- Mr. Nowak: (Caregiver) item; item; (Agent) item`.  The same facts in about 25%
  fewer tokens; the budget is still enforced on the final string (property-tested), `required_budget()` is exact.
  `layout="lines"` (default) is the 0.9 format.  The legend follows the layout (`get_tag_legend()`).
- **Selection without a query** spreads over subjects and over the conversation (`coverage=True`, default),
  and optional items already said by a chosen item are skipped (`dedupe=True`, default; same numbers and
  negation, almost the same words).  With a query nothing changes.
- **Extraction profiles**: `profile="memory"` (default) keeps durable items of an assistant chat;
  `profile="transcript"` also keeps narrative details of a recorded dialogue (events, reasons, symptoms,
  quantities).  The extraction prompt was rewritten: clearer type definitions (constraint vs plain fact),
  lean output (no empty fields), concise payloads.
- **`compress_transcript(text, budget, client)`** and **`dspm compress FILE --budget N`**: a `Name: text`
  dialogue in at most N tokens (unchanged when it already fits).  `consolidate(memory, budget)` (also
  `style="prose"`) rewrites the memory as prose in one to three calls and checks it.  Models ignore word limits
  when there is more to say than fits (Qwen wrote 811 words for a 590-word limit, and 803 after being told off),
  so the size is steered through the input: the model gets the best-ranked part of the memory that should come
  out near the budget, the prose is measured, and the call is repeated with more or less input until it fits and
  fills at least 88% of the budget.  The check: every number and name of each constraint/decision must appear,
  otherwise those items are appended; over budget falls back to the memory.
- **Hook**: Stop waits for `min_pending` (6) new turns and extracts them `batch_turns` (8) per call;
  new `PreCompact` and `SessionEnd` events extract whatever is pending (`dspm hook install` adds all five).
- `HybridMemory`/`DSPMMemory.state_dict()` / `load_state_dict()`; `bench/compare.py` window systems
  (`hybrid`, `compact`, `topk_tail`) and `--dspm-batch` / `--dspm-layout`; `bench/prefix_stability.py --hybrid`;
  `bench/dialogkit_eval.py` options `--layout`, `--batch-turns`, `--profile`, `--prose`, `--reuse-memory`.
- `bench/compare.py --hybrid-recall {off,memory,turns,both}` and `--hybrid-recall-reserve`, and a new window
  system `topk_fill` (Top-K + recent turns whose chunks take all the room the recent turns leave, the same
  room recall gets); `bench/prefix_stability.py --hybrid N --recall MODE`.
- `bench/compare.py`: system `compact_hook` (Claude Code after a compaction with the DSPM hook: summary + recent
  turns in the window, plus the block the hook injects, built with the hook's own settings and events) and
  `--long-set heldout`, a long chat written after the 0.10 work and frozen before any run
  (`bench/long_chats_heldout.py`: 74 turns, 25 questions).

### Fixed
- `dspm hook show` (and other commands) crashed on a Windows console that cannot show a character in the
  memory, such as "\u2192" on cp1252.  Such characters now print as "?".
- The Claude Code hook sent prompts and replies to the extraction model as they were, so an API key pasted
  into a chat went to the provider and could be kept in the memory and injected again.  The hook now replaces
  API keys, access tokens and private keys with `[redacted secret]` before extraction.  The filter is public
  as `dspm.redact_secrets(text)` (common key formats, JWTs, PEM private keys, `Bearer` tokens, long random
  values assigned to names like `API_KEY` or `PASSWORD`).
- `consolidate` (`style="prose"`): the check that every name of a constraint or decision survives the
  rewrite looked for the possessive form ("Harrison's"), so a rewrite that wrote "Mr. Harrison" lost those
  items; when they did not fit back, the whole prose was thrown away for the structured memory (DialogKit
  `d003`: six decisions).  Names are now compared without "'s".

### Changed
- "(was X)" is no longer shown when a later statement only restates the value.
- Two different statements in one turn that share an entity and attribute are no longer flagged
  `[CONFLICTING STATEMENTS]` unless they are about the same thing (similar words).
- `entity` and `attribute` written as `snake_case` render as words in the grouped layout.
- `bench/dialogkit_eval.py` stops on a quota error instead of scoring the unanswered questions as wrong.
  New options `--max-questions`/`--question-seed` (a fixed sample of the questions), `--text LABEL=PATH`
  (score a compressed text from a file) and `--prose-only`.

### Measured (see README)
- Full history while it fits: with a window larger than the long chats, `HybridMemory` and the full history
  both scored 50/50 with byte-identical prompts (all 100 answers came from the reply cache) and 0 memory calls.
- Prompt caches, long chats with a 1,500-token window: `HybridMemory` sends 48% fewer prompt tokens than the
  full history, 77% of them reusable from the previous prompt (full history: 95%), and spends about 520
  extraction tokens per turn (22 calls for 156 turns), against about 2,600 per turn for DSPM 0.9.
- Past the window (long chats, 1,500-token window, gpt-oss-120b): `HybridMemory` with `recall="both"` 96%
  (48/50, no stale answer, 1,450 prompt tokens), `"turns"` 96%, `"memory"` 92%, no recall 84%; Top-K + recent
  turns 90% (92% with its chunks filling the window), LLM summary + recent turns 76%, recent turns only 62%;
  the full history, which does not fit, 100% at 3,962 tokens.  Recall makes no LLM call: the same 22
  extraction calls.  Recall was designed on these two chats after the no-recall run lost to Top-K.
- Prompt caches with recall: 42% fewer prompt tokens than the full history, 69% of them reusable (77% without
  recall, 95% for the full history).
- The Claude Code hook after a compaction (long chats, summary + recent turns in a 1,500-token window): 76%
  (38/50, 9 "don't know") without the hook's memory, 96% (48/50, none) with it, for about 720 more prompt
  tokens per question (1,885 against 1,163) and 30 extraction calls (113,229 tokens, about 730 per turn).
- Held-out long chat (written after the recall work, frozen before any run; 74 turns, 25 questions, 1,500-token
  window): `HybridMemory` with recall 100% (no recall 96%), Top-K + recent turns 100%, summary + recent turns
  100% (with the hook's memory 100%), recent turns only 68%, full history 100%.  Recall lost nothing, but the
  chat (1.9 times the window) was too easy to rank the methods.
- DialogKit `d001` at about 1,000 tokens (reader Qwen 27B): DSPM 0.10 grouped 80% (987 tokens), with the prose
  rewrite 90% (913 tokens; 88% before the name-check fix); Sonnet 5.5 94%, ChatGPT 92%, Gemma 26B 80%, DSPM 0.9
  70%.  Building the memory took 12 extraction calls instead of 96.
- DialogKit `d003`, held out (not used while building 0.10), 40 of its 134 questions (seed 42): DSPM with the
  prose rewrite 90% (946 tokens); a frontier-style summary written by Claude Opus 5.5 with DialogKit's prompt
  p02, without seeing the questions, 100% (1,065 tokens); the original 100% (3,909 tokens).
- A larger extraction and rewrite model (`gpt-oss-120b` instead of Qwen 27B, same reader) did not close that
  gap: d001 90% with the rewrite (76% without), d003 92% (90% without); the frontier summaries 92–100%.
- MultiWOZ, 12 dialogues, budget 150, gpt-oss-20b: 8 turns per call gave 60.6% slot recall and 89.6% precision
  with 2.6 calls per dialogue (one call per turn: 61.6%, 84.7%, 18.8 calls); one stale value in 9 cases (0 before).
- Tried and not adopted: an information-content ranking for selection without a query, and a terse prose style
  (no gain on the d001 coverage check); a first recall design (memory items only, constraints first, its room
  taken from the memory block): 76%, below no recall.
- The 0.10.0 wheel passes the full suite (404 tests) on Python 3.9.25 and 3.13.18 in clean virtual environments.

## 0.9.0 (2026-12-18)

Answers an external review by Piotr Chlebek (DialogKit benchmark, vLLM batch runs).

### Added
- **Problem statement** at the top of the README: what DSPM is for, and when a full history or a one-shot summary is the better choice.
- **Multi-party transcripts.** `parse_transcript(text, speakers=None, roles=None)`, `DSPMMemory.add_transcript(...)` and `AsyncDSPMMemory.async_add_transcript(...)`. Each speaker keeps their name; lines without a label continue the turn. The tag legend now says `(name)` marks the speaker.
- **`order="stable"`** (`DSPMMemory`, `DSPMEngine`): constraints/decisions first, then the rest, each oldest first, so consecutive contexts share a longer beginning for prompt caches. The default `order="type"` is unchanged.
- `bench/prefix_stability.py`: replays the long chats from the reply cache and measures prompt-cache reuse for full history and both DSPM orders.
- `bench/dialogkit_eval.py`: reruns the DialogKit compression benchmark with one reader for every method at matched sizes (DialogKit's prompts, shuffling and parser).

### Fixed
- **Compact rendering could flip a negation.** A `must_not` item whose value was already negative ("unavailable due to work") was shortened to "NOT unavailable due to work". "NOT" is now added only when the sentence itself negates and the value is a plain positive phrase; otherwise the full sentence is kept.

### Measured (see README)
- Full history on the long chats: 50/50 (DSPM 47/50 at 480 tokens).
- Prompt caches: about 95% of a full-history prompt is reusable from the previous one, about 16% of a DSPM prompt with `order="type"` and 30% with `order="stable"`.
- DialogKit `d001` at about 1,000 tokens (reader Qwen 27B): Sonnet 5.5 94%, ChatGPT 92%, Gemma 26B 80%, DSPM 0.3 80%, DSPM 0.9 70% (86% at 2,000 tokens). 13 of DSPM's 15 misses were in its memory but did not fit.

### Already in 0.7/0.8 (points from the same review)
- Configurable `max_extraction_tokens` and automatic request shrinking for small context windows (a vLLM 2,048-token "maximum context length" error is now covered by a test).
- `budget="auto"`, `on_budget_too_small="expand"|"prioritize"`, no torch dependency (BM25 by default), `AsyncDSPMMemory` batches, `save`/`load`, `get_tag_legend()`.

## 0.8.0 (2026-12-18)

### Added

- **The `dspm` command** (`dspm/cli.py`; also `python -m dspm`), installed by `pip install .`:
  `dspm keys add | import | list | path`, `dspm doctor` (finds the keys, picks a model, runs one
  real extraction and says what is wrong if it fails), and `dspm hook install | uninstall | status
  | report | show | reset | settings`. `hook install` merges the hook into Claude Code's
  `settings.json` (user or `--scope project`): other settings and hooks are kept, a timestamped
  backup is saved, a second install replaces the first, an invalid JSON file is never touched,
  and `--shadow` / `--live` / `--model` / `--budget` / `--provider` / `--dry-run` set the rest.
  Tests: `tests/test_cli.py` (24 tests).
- **Keys file.** When the environment has no key for a provider, `make_client()` reads
  `~/.dspm/keys` (or `DSPM_KEYS_FILE`): bare keys (provider from the prefix) or `NAME=key` lines.
  The Claude Code hook therefore works without environment variables. The tests pin the keys
  file to an empty device, so they can never read a developer's real keys.
  `OpenAICompatClient.key_count` reports how many keys rotate (the keys stay hidden).
- `py.typed` marker (type information for users' type checkers).

### Fixed

- **Per-minute rate limits stopped long runs.** Every 429 counted toward `max_attempts`, so a
  call that met Groq's tokens-per-minute limit 8 times in a row failed, although each wait was
  only a few seconds. A MultiWOZ run stopped this way after 4 of 12 dialogues. Waits the
  provider gives a reset time for no longer use up attempts; one call waits at most
  `RetryPolicy.max_rate_limit_wait` (900 s) in total for them. Long resets (daily quotas) still
  fail fast. The rerun waited through 283 such limits and finished. Tests:
  `test_client.py::RateLimitBudgetTests` (5 tests).
- **Revised slots lost their "(was X)" marker.** Only constraints and decisions showed it, so a
  changed preference (`database.version = PostgreSQL 16`) reached the model with no sign that it
  had changed, although the hook's header explains the marker. Revised non-critical items now
  show it when the budget has room left after selection; the marker never displaces an item
  (the final budget check removes markers first). Benchmark: long chats 46 -> 47 of 50 correct,
  MultiWOZ slot recall 59.6% -> 61.6%. Tests: `test_engine.py::NonCriticalLineageTests`.
- **The hook's settings pointed into the source folder.** `settings` printed the path of
  `scripts/claude_hook.py`, which a pip install does not have. It now uses
  `python -m dspm.claude_hook` when the package is installed, and the script only in a checkout.

### Verified

- Full suite against the installed wheel on Python 3.9, 3.10, 3.11, 3.12 and 3.13 (308 tests
  each, clean virtual environments).
- Live, from a clean install with a throwaway home folder: `dspm keys import`, `dspm doctor`,
  `dspm hook install`, three background extractions (2.4 to 2.9 s each, one revision found),
  injection at session start and per prompt (13 to 21 ms in the hook), report, status, uninstall.
- Benchmark (`bench/results/groq-long-v080.md`, `groq20b-mwoz-12-v080.md`): long chats DSPM 94%,
  Top-K 90%, LLM summary 58%, recent turns 10%; MultiWOZ slot recall DSPM 61.6%, summary 65.7%,
  Top-K 25.3%, recent 24.2%.

## 0.7.1 (2026-12-17)

### Fixed

- **Withdrawn values stayed current.** When the extractor withdrew an item by repeating it with
  `polarity: "cancel"` (for example `hotel.type = guesthouse`), the merge skipped the cancel as an
  exact duplicate, so the withdrawn value stayed current. That was the known bug behind 35 of 277
  stale values in the MultiWOZ oracle replay. The cancel now cancels the item. A cancel that only
  restates the value it withdraws is kept as history (`meta["withdrawal"]`, revision event
  `withdrawal_recorded`), so the value is no longer rendered. A cancel with its own wording
  ("Cancel the restaurant booking.") stays visible as before. Tests:
  `test_multiwoz.py::test_withdrawn_slot_is_not_current` (no longer an expected failure),
  `test_merge.py::test_cancel_restating_the_item_is_not_a_duplicate` and 3 more,
  `test_persistence.py::test_withdrawal_record_round_trips_strictly`.
- **Long turns could never be extracted.** The whole turn went into the extraction prompt, and the
  request-too-large recovery shrank only the memory snapshot. New `max_turn_chars` (default
  12,000): longer turns keep their start (2/3) and end (1/3) with a marker, and the cut is logged as
  `turn_truncated`. On request-too-large, the turn is now shrunk too. Tests:
  `test_extractor.py::TurnClippingTests`.
- **Saving failed on Windows while another process had the file open** (a reader, OneDrive,
  antivirus). The atomic rename is now retried for about 3 s on `PermissionError`, on Windows only.
  Tests: `test_persistence.py::test_windows_sharing_violation_is_retried`,
  `::test_persistent_lock_gives_up_and_cleans_up`.
- **Key rotation could give up while a key was about to be free.** With several API keys, the
  client tried each key once and then reported the *last* key's wait. So if key 1 was busy for 5 s
  and key 2 was out for the day, the call failed instead of waiting 5 s. Now a rate-limited key
  rests until the provider's reset time, resting keys are skipped (no wasted request), and when
  every key is resting the error carries the shortest remaining rest, so the retry policy waits
  only that long. Groq now accepts up to ten keys (`GROQ_API_KEY`, `GROQ_API_KEY_2` ...
  `GROQ_API_KEY_10`, before: three). Tests:
  `test_client.py::test_waits_for_the_first_key_to_recover_not_the_last` and 3 more,
  `::test_groq_reads_up_to_ten_keys_from_env`.

### Changed

- **The assistant's items no longer crowd the user's facts out of the context** (new
  `assistant_rank`, default `"weighted"`). Found by `bench/compare.py` on a real model
  (`openai/gpt-oss-120b`): in an 86-turn coding chat, 149 of 181 stored items came from the
  assistant's long answers, many typed as constraints ("Magic link tokens must be stored only as a
  hash"). Every constraint was guaranteed a place, so they filled the 500-token budget and 10 of the
  27 questions came back "unknown". Each of those 10 facts was stored correctly (current values, 15
  revisions applied) but not selected. Now the assistant's constraints and decisions are no longer
  guaranteed a place, and the assistant's items count half their utility when the budget is filled.
  On the same cached memory, the answer is present in the context for 25 of 27 questions instead of
  15 (Top-K: 23, LLM summary: 13). `"after_user"` (every user item first), `"unguaranteed"` and
  `"legacy"` (0.7.0 behaviour) are also available. `stats["crr"]` and `required_budget()` count
  only the items the budget must hold. Tests: `test_engine.py::SpeakerRankTests` (5 tests,
  including a budget fuzz test over all modes).

### Added

- **Memory comparison benchmark** (`bench/compare.py`, `bench/long_chats.py`,
  `bench/data/multiwoz22_test_60.json`): DSPM against an LLM rolling summary, Top-K (BM25) and a
  recent-turns window under the same budget, on two long multi-session chats with answer keys and
  on MultiWOZ 2.2 test dialogues. Replies and recoverable provider errors are cached, so runs resume
  and replay exactly; Groq keys rotate from `~/.groq_keys`. Tests: `tests/test_bench.py` (22 tests).
- **Claude Code hook** (`dspm/claude_hook.py`, launcher `scripts/claude_hook.py`): memory injection
  on `SessionStart` and `UserPromptSubmit` (no LLM call, per-session dedupe), extraction in a
  detached process on `Stop` (byte cursor per transcript, inter-process lock, failed turns retried
  on the next run), an event log, and `report` / `show` / `reset` / `settings` commands. Tests:
  `tests/test_claude_hook.py` (22 tests, including a real detached worker against a mock provider).
- `DSPMMemory.set_llm_client()`, to attach a client after `load()`.

## 0.7.0 (2026-12-16)

0.7.0 is a rewrite of 0.6.5, made in response to an independent technical audit of
commit `c41ba99`. The audit's IDs are used below. P0 to P3 are the findings ranked by
severity; T1 to T25 are the adversarial tests. Each fix names the offline tests that
cover it, in the form `tests/<file>.py::<test>`.

**Status words** used below:
- **Fixed**: deterministic behaviour, covered by offline tests.
- **Model-dependent**: depends on what the LLM extracts. `scripts/live_smoke_test.py` measures it.
- **Not addressed**: out of scope for this release.

### Breaking changes (see README, "Migrating from 0.6.x")

- **`load()`.** It defaults to `mode="replace"`, and an unreadable file raises `CorruptMemoryError` even with `strict=False`.
- **`stats["crr"]`.** It means "share of active constraints and decisions rendered intact in the last context", and is `None` before the first context.
- **Budget.** `on_budget_too_small="expand"` no longer changes `mem.budget`. Dense and ultra-compact rendering are removed.
- **Dependencies.** None are required. `openai`, `numpy`, `groq`, `scikit-learn`, `sentence-transformers` and `spacy` are no longer used. An `embedder` callable is optional.
- **Save format.** The schema is now version 2 (`"format": "dspm-memory"`). Files from 0.6.x still load.

### P0: critical correctness and safety

| ID | Finding | 0.7.0 | Tests |
|---|---|---|---|
| P0-1 | Revisions didn't supersede, so stale values stayed active | **Fixed.** Identity is the normalized `entity::attribute`, independent of type and value, so a decision can replace a constraint. The extractor sees memory ids and can name the item a revision `supersedes`. For criticals without fields, a conservative text fallback applies. Revisions render `(was X)`. | `test_merge.py::test_revision_with_different_wording_and_number`, `::test_type_change_decision_replaces_constraint`, `::test_supersedes_by_id`; `test_patch.py::test_entity_attribute_key_is_type_and_value_independent`; `test_adversarial.py::test_long_conversation_no_stale_values` |
| P0-2 | False "revisions" silently deleted distinct rules | **Fixed.** Nothing is ever deleted: old patches become `superseded` or `cancelled`, with `superseded_by` and a `revision_log` entry. The fallback only links criticals that share a subject of two or more words. Numbers used as labels ("Phase 2", "turn 1", "port 8080") are identifiers. Non-Latin text never falls back to a shared key. | `test_merge.py::test_distinct_facts_sharing_first_word_and_number_are_kept`, `::test_regional_rules_never_collapse`, `::test_multilingual_rules_never_collapse`, `::test_heuristic_is_conservative`, `::test_nothing_is_deleted` |
| P0-3 | Budget trimming changed meaning ("Do not use MongoDB" became "Do") | **Fixed.** Constraints and decisions are atomic. The compact form is only used when it keeps every number, unit and negation. If rules still don't fit, the policy raises, expands for that call, or prioritizes with an explicit `[!] N ... omitted` line. The number-only "ultra" modes are removed. | `test_engine.py::test_compact_mode_keeps_negations_and_units`, `::test_fuzz_never_exceeds_budget` (also checks for fragments); `test_patch.py::test_compact_refuses_to_drop_negation`, `::test_compact_refuses_to_drop_unit` |
| P0-4 | CRR was defined so it could not fail | **Fixed for what code can measure.** `crr` is now the coverage of *active* criticals rendered intact, and drops below 100 when rules are omitted. Superseded, cancelled and conflict counts are reported. The live test adds 17 semantic gold checks. CRR still cannot see facts that the model never extracted (**model-dependent**). | `test_memory.py::test_prioritize_policy_reports_coverage`; `scripts/live_smoke_test.py` |

### P1: major functional

| ID | Finding | 0.7.0 | Tests |
|---|---|---|---|
| P1-1 | Budget not enforced (separators ignored, minimum of 8, stats showed the wrong sum) | **Fixed.** Costs include separators, the final string is counted exactly, and stats report the rendered tokens. Budgets down to 1 are respected. | `test_engine.py::test_fuzz_never_exceeds_budget` (3 counters × 150 random memories), `::test_tiny_budget_prioritize_never_crashes`; `test_adversarial.py::test_five_thousand_patches_is_fast_and_within_budget` |
| P1-2 | The minimum-budget "floor" was false | **Fixed.** `required_budget()` is computed from the actual minimal renderings and is exact. The adaptive critical share is removed. | `test_engine.py::test_required_budget_is_exact` (200 random memories), `::test_raise_reports_required_budget`; `test_memory.py::test_auto_budget_fits_criticals` |
| P1-3 | The 5% share filter dropped relevant context | **Fixed.** Non-critical items are ranked by score per token and fill the budget. | `test_engine.py::test_forty_relevant_slots_all_selected`, `::test_query_sensitivity` |
| P1-4 | Slot fusion merged different slots (`slot::train`) | **Fixed.** The slot key is `domain.attribute`, and the value is parsed from `domain.attribute = value`. | `test_patch.py::test_slot_key_and_value`; `test_merge.py::test_slot_update` |
| P1-5 | Async path differed from sync (ids restarted, no context, failures swallowed, no conversation tokens, `asyncio.run` per call) | **Fixed.** Turn numbering is global. Each turn sees the preceding raw turns and a memory snapshot. Merges happen in turn order. Failures raise `BatchExtractionError` after the successes are merged. Tokens are counted. Async clients are awaited natively. | `test_async.py` (10 tests, including `::test_sync_and_async_paths_agree`, `::test_turn_indices_continue_across_batches`, `::test_async_sdk_client_awaited_in_callers_loop`) |
| P1-6 | Default `load()` let an old save overwrite newer state | **Fixed.** The default is `replace`. In `merge` mode the current memory wins and loaded ids get a fresh prefix. | `test_persistence.py::test_merge_mode_current_memory_wins`; `test_merge.py::test_prefer_existing` |
| P1-7 | Extraction silently dropped or truncated facts | **Fixed.** See the details after this table. | `test_extractor.py` (31 tests); `test_patch.py::test_aliases_plurals_case`; `test_adversarial.py::test_huge_payload_is_cut_and_logged` |
| P1-8 | `import dspm` failed on a base install | **Fixed.** The package uses the standard library only. tiktoken is optional, lazy-loaded, and has a fallback. Importing never loads openai, groq, numpy, sklearn or tiktoken. | Import check; the whole suite runs on bare Python |

**P1-7 details:**
- Types are mapped tolerantly (aliases, plurals, case), and an unknown type becomes `entity` with a log entry.
- Items no longer need a `patch_id`.
- Payloads are cut at a word boundary only above 2,000 characters, and the cut is logged.
- Reasoning blocks are stripped only before the JSON, never inside strings.
- The parser recovers bare arrays, single objects, code fences, trailing commas, Python literals and truncated arrays.
- JSON mode is used when the provider supports it.
- Every drop or repair is written to `error_log`.

### P2: significant quality and reliability issues

| ID | Finding | 0.7.0 |
|---|---|---|
| P2-1 | Benchmarks cannot support the claims | **Not addressed.** 0.7.0 makes no accuracy or benchmark claims, and doesn't ship the 0.6 benchmark scripts or results. A proper held-out evaluation is still to do: separate extractor and judge models, gold facts, and compression pressure. |
| P2-2 | Docs contradicted the code | **Fixed.** The README was rewritten around what the code does. Each listed guarantee has tests, and the limits are stated. |
| P2-3 | Tests checked presence, not meaning | **Fixed.** Tests check exact budget compliance with no tolerance, fragments, superseded values, semantic gold facts and error paths. The live script is safe on a Windows cp1252 console. |
| P2-4 | Provider errors were flattened; retry hints were ignored; `error_log` was always empty | **Fixed.** See the details after this table. Tests: `test_client.py` (47 tests); `test_memory.py::test_failed_turn_recorded_and_retried`. |
| P2-5 | Dead or inconsistent stages | **Fixed.** See the details after this table. Tests: `test_engine.py::test_dependencies_of_criticals_preferred`; `test_extractor.py::test_references_and_local_ids`. |
| P2-6 | Contradictions and paraphrases | **Fixed (deterministic part).** Same-turn disagreements are flagged, not silently resolved. Cancellation works by id or by key. Exact and normalized duplicates are skipped. Two paraphrases with different entity and attribute names both stay (**model-dependent**). Tests: `test_merge.py::test_same_turn_disagreement_is_flagged_not_resolved`, `::test_cancel_by_id_and_by_key`, `::test_exact_duplicates_skipped_and_ids_deduplicated`. |
| P2-7 | Criticals ignored the query | **Fixed.** Under `prioritize`, rules are chosen by relevance, recency and type. With enough room, all rules are shown. Test: `test_engine.py::test_prioritize_adds_omission_note_and_keeps_relevant`. |
| P2-8 | Persistence gaps | **Fixed.** See the details after this table. Tests: `test_persistence.py` (14 tests). |
| P2-9 | Scale and cost | **Fixed for scale; cost changed.** See the details after this table. |

**P2-4 details:**
- There are typed errors: `RateLimitError` (with `.daily` and `.retry_after`), `FatalBackendError`, `TransientBackendError` and others.
- The client honours `Retry-After`, `retry-after-ms`, HTTP dates, Groq's "try again in Xs", `x-ratelimit-reset-*`, and OpenRouter's reset headers, including the ones inside error metadata.
- Daily quotas and auth or credit errors fail fast. 5xx errors back off with jitter, up to a maximum total wait. Groq keys rotate.
- `error_log` records failed turns and every extraction anomaly.
- A failed turn still counts toward `conversation_tokens`, because it is part of the conversation. Retrying it doesn't count it twice.

**P2-5 details:**
- Delta encoding, the unused per-type budgets, substring type weighting and causal pruning are removed.
- Dependencies of rendered criticals are preferred when filling the budget.
- Dependency ids are remapped, and self-dependencies and duplicates are dropped.

**P2-8 details:**
- A corrupt file raises an error.
- Patches are strictly type-checked when loaded, and in lenient mode bad parts are skipped with warnings.
- Files are stamped with a single `__version__`.
- Counters and turn history are restored.
- Writes are atomic (temp file, fsync, rename), with cleanup on every failure.
- `restore_budget=True` is available.

**P2-9 details:**
- `select()` takes about 0.5 s over 5,000 patches and about 0.06 s when repeated; 1,500 criticals take 0.17 s. The audit measured about 25 s for 3,000 patches in 0.6.5.
- Budget policies and `budget="auto"` handle large rule sets, and `required_budget()` reports the exact need.
- Honest note on cost: each extraction call is somewhat larger than in 0.6. The instructions are about 635 tokens, plus up to about 950 tokens of memory snapshot and recent turns, compared with at least 1,192 tokens in 0.6. That is because the model now sees memory ids, so it can link revisions. Tune this with `memory_items` and `recent_turns`.

### P3: minor

- **`print()` in library code:** removed. Only `logging` is used.
- **Reasoning-tag regex:** the regex that deleted to the end of the text is replaced by stripping of leading blocks. Tests: `test_extractor.py::test_think_block_before_json`, `::test_literal_reasoning_tag_inside_payload_is_preserved`.
- **Version labels:** one `__version__` is used by saves and the User-Agent.
- **Provider identifiers in logs:** no logs are shipped. Error messages are redacted: organization ids and key-like strings are removed (`test_client.py::test_redaction`). Keys only ever travel in the `Authorization` header and never appear in `repr`.
- **Runtime installs:** nothing calls `pip install` at runtime.

### Adversarial tests T1 to T25

| Test | 0.6.5 | 0.7.0 |
|---|---|---|
| T1/T2 Many constraints or decisions per turn | Prompt capped at 3 | **Fixed.** No cap (`test_extractor.py::test_no_item_cap_and_no_silent_cut`) |
| T3 Several revisions of one value | All values kept | **Fixed** (P0-1). Only the latest is active, with `(was X)` |
| T4 Same property, different entities | Rule deleted | **Fixed** (`test_merge.py::test_regional_rules_never_collapse`) |
| T5 Negations | "Do not use MongoDB" became "Do" | **Fixed** (P0-3) |
| T6 Contradictions | Resolved silently | **Fixed.** Flagged as `[CONFLICTING STATEMENTS]` |
| T7 Explicit cancellation | Only some phrasings worked | **Fixed** by id or key. Recognising a phrasing as a cancellation is model-dependent |
| T8 Dependencies | Critical dependency pruned; self-dependency | **Fixed** (P2-5) |
| T9 Very large payload | Cut at 200 characters | **Fixed.** Limit 2,000, cut at a word boundary and logged |
| T10 Very small budget | Over budget | **Fixed.** Never over budget, even at 1 |
| T11 Many criticals | Wrong floor; slow | **Fixed.** Exact `required_budget()`; 1,500 rules in 0.17 s |
| T12 Multiple speakers | Facts about one person merged | **Fixed.** Identity includes the attribute; the `speaker` field is kept and rendered |
| T13 Ambiguous language | Not executed | **Model-dependent** |
| T14 Dates and deadlines | Both dates kept; "moved from to" | **Fixed** for revisions and fragments. Timezones get no special handling |
| T15 Units and percentages | Units dropped | **Fixed** (P0-3) |
| T16 Code and JSON in payloads | Literal tags lost turns | **Fixed.** Tags and backticks inside payloads are preserved |
| T17 Paraphrased facts | 3 copies | **Partly fixed.** Normalized duplicates are skipped; other paraphrases are model-dependent |
| T18 Slot-heavy dialogue | 12/30 slots lost | **Fixed** (P1-3, P1-4) |
| T19 Long technical dialogue | Rules fragmented | **Fixed.** Every rule is intact, or explicitly omitted with a note |
| T20 Save/load then revise | Stale value restored | **Fixed** (P1-6, P2-8) |
| T21 Malformed JSON | 6 of 10 recovered | **Fixed** for every audited format. Unknown types are logged, not dropped |
| T22 Rate limits | Fixed 60 s waits; 25 calls | **Fixed** (P2-4) |
| T23 Sync vs async | Different results | **Fixed** (`test_async.py::test_sync_and_async_paths_agree`) |
| T24 Different queries | Criticals ignored the query | **Fixed** (P2-7) |
| T25 Unicode | Hindi and German rules deleted | **Fixed** (`test_merge.py::test_multilingual_rules_never_collapse`, `test_adversarial.py::test_unicode_everywhere`) |

### Also new

- **Built-in client:** `OpenAICompatClient` and `make_client()`, a zero-dependency client for Groq, OpenRouter, OpenAI and any OpenAI-compatible endpoint. It picks a model automatically (one free `/models` request). When it picks the model this way, a bad key is reported when the client is created rather than on the first turn. It also adapts to models that reject `max_tokens` or `temperature`.
- **Memory methods:**
  - `retry_failed_turns()` and its async version
  - `add_turns()` and `add_patches()`
  - `patches(include_history=True)` and `patch_history`
  - `conflicts`, `revision_log` and `last_result`
  - `select()`, which returns a full `ContextResult` with the items, tokens, mode and what was omitted
- **Thread safety:** the sync memory can be shared across threads, with LLM calls made outside the lock.
- **Live test:** `scripts/live_smoke_test.py` runs a live end-to-end test with gold checks. `tests/test_smoke_script.py` runs that script against a local fake provider, so its wiring is tested offline.
