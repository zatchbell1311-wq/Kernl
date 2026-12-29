<h1 align="center">DSPM</h1>

<p align="center"><strong>Your AI remembers the rule. DSPM helps it remember the current one.</strong></p>

<p align="center">DSPM (Dynamic Semantic Patch Memory) is open-source memory for LLM apps. It keeps the rules and decisions that are true now, within a fixed token budget.</p>

<p align="center">
  <a href="https://pypi.org/project/dspm-memory/"><img src="https://img.shields.io/pypi/v/dspm-memory" alt="PyPI version"></a>
  <a href="https://pypi.org/project/dspm-memory/"><img src="https://img.shields.io/pypi/pyversions/dspm-memory" alt="Python versions"></a>
  <a href="https://pepy.tech/projects/dspm-memory"><img src="https://static.pepy.tech/personalized-badge/dspm-memory?period=total&amp;units=INTERNATIONAL_SYSTEM&amp;left_color=BLACK&amp;right_color=GREEN&amp;left_text=downloads" alt="PyPI downloads"></a>
  <a href="https://github.com/zatchbell1311-wq/Kernl/blob/main/pyproject.toml"><img src="https://img.shields.io/badge/dependencies-0-brightgreen" alt="Zero required dependencies"></a>
  <a href="https://github.com/zatchbell1311-wq/Kernl/blob/main/LICENSE"><img src="https://img.shields.io/github/license/zatchbell1311-wq/Kernl" alt="MIT license"></a>
  <a href="https://doi.org/10.5281/zenodo.19438636"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.19438636.svg" alt="DOI of the preprint"></a>
  <a href="https://github.com/zatchbell1311-wq/Kernl/commits/main"><img src="https://img.shields.io/github/last-commit/zatchbell1311-wq/Kernl" alt="Last commit"></a>
  <a href="https://github.com/zatchbell1311-wq/Kernl/stargazers"><img src="https://img.shields.io/github/stars/zatchbell1311-wq/Kernl?style=flat" alt="GitHub stars"></a>
</p>

<p align="center">
  <a href="#install">Install</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#use-as-a-claude-code-hook">Claude Code</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#limitations">Limitations</a>
</p>

<!-- DEMO: when the 20-second clip is ready, add it to the repo as docs/demo.gif and replace this comment with:
<p align="center"><img src="https://raw.githubusercontent.com/zatchbell1311-wq/Kernl/main/docs/demo.gif" width="720" alt="A refund rule changes from 14 to 30 days and DSPM answers 30"></p>
-->

A rule changes in the middle of a long chat:

```
Turn 5     "Refunds must be processed within 14 days."
Turn 200   "Change of policy: refunds within 30 days."
```

DSPM replaces the old value, so the model gets the current one:

```
[DEC] Refunds must be processed within 30 days. (was 14 days)
```

- **Fixed size.** The memory never goes over the token budget you set.
- **Works with your setup.** Groq, OpenRouter, OpenAI, Ollama, vLLM, LM Studio and any other OpenAI-compatible server.
- **Light.** Python 3.9+, no required dependencies, no training and no GPU.
- **Sync and async.** Thread-safe, with atomic save and load.
- **Works in Claude Code.** An optional hook adds memory that survives compaction and new sessions.

## Results at a glance

Two long chats, 156 turns, 50 questions. The same model (`gpt-oss-120b`) answers from each memory:

| Method | Correct | Outdated answers | Memory sent (avg) |
|---|---|---|---|
| Whole chat, no memory | **50/50** | 0 | 3,962 tokens |
| **DSPM** | **47/50** | **0** | **480 tokens** |
| Keyword search (Top-K, BM25) | 45/50 | 1 | 338 tokens |
| Rolling LLM summary | 29/50 | 0 | 500 tokens |
| Recent turns only | 5/50 | 0 | 495 tokens |

With its tag legend, DSPM sends about 650 tokens: 84% fewer than the whole chat, not counting the model calls that update the memory. This is our own test on two chats.

**Where it loses.** On two public benchmarks, keyword search beat the released version: 95 to 70 out of 100 on MemoryAgentBench FactConsolidation, and 150 to 92 out of 233 on LoCoMo. If the whole chat still fits in the context window, sending it is more accurate. See [Benchmarks](#benchmarks) and [Limitations](#limitations).

## Install

```bash
pip install dspm-memory
dspm keys add        # paste a Groq, OpenRouter or OpenAI key; it is stored in ~/.dspm/keys
dspm doctor          # checks the key, picks a model, runs one real extraction
```

`dspm doctor` ends with `OK: DSPM is ready.` or says what is wrong (no key, bad key, unknown model).
`python -m dspm` works the same as `dspm`.
Optional, for exact OpenAI-style token counts: `pip install tiktoken`.

To work from the source:

```bash
git clone https://github.com/zatchbell1311-wq/Kernl.git
cd Kernl
pip install .
```

The scripts in `scripts/` and `examples/` find the package themselves, so they run from a clone without installing.

## Quickstart

Skip this step if you already ran `dspm keys add`.

```bash
export GROQ_API_KEY="gsk_..."            # macOS and Linux
```

```powershell
$env:GROQ_API_KEY = "gsk_..."            # Windows PowerShell
```

```python
from dspm import DSPMMemory

mem = DSPMMemory(budget=400)          # the LLM client is created from your env keys on first use
mem.add_turn("user", "Never store raw card numbers. Refunds must be processed within 14 days.")
mem.add_turn("user", "Change of policy: refunds within 30 days.")

print(mem.get_context("refund policy"))
```

Typical output (the exact wording comes from the model):

```
[CON] Never store raw card numbers.
[DEC] Refunds must be processed within 30 days. (was 14 days)
```

Put the memory into your own prompt:

```python
context = mem.get_context(user_message, with_legend=True)   # the legend explains the tags (not counted in the budget)
messages = [{"role": "system", "content": "You are a helpful assistant.\n\n" + context},
            {"role": "user", "content": user_message}]
```

### Choosing the provider and model

```python
from dspm import DSPMMemory, make_client

client = make_client("groq", "llama-3.3-70b-versatile")
client = make_client("openrouter", "openai/gpt-4o-mini")
client = make_client("custom", "llama3.1", base_url="http://localhost:11434/v1")   # Ollama, no key

mem = DSPMMemory(budget=400, llm_client=client)
```

Existing clients also work:
- `DSPMMemory(llm_client=OpenAI(), model="gpt-4o-mini")`, and likewise `AsyncOpenAI`, `Groq` and `AsyncGroq`.
- Any object with `.chat(messages=...)`.
- A plain function `fn(messages, **kw)` that returns a string, an OpenAI-like response, or an awaitable of either.

Without `model`, `make_client` picks one from the provider's `/models` list. That request is free. The preferred models are:
- **Groq:** `llama-3.3-70b-versatile`, then `openai/gpt-oss-120b`, then `qwen/qwen3-32b`, and so on.
- **OpenRouter:** `openai/gpt-4o-mini`, then `google/gemini-2.0-flash-001`, and so on.

On OpenRouter without credits, pass a free model id (one ending in `:free`, see openrouter.ai/models).

### API keys

DSPM looks for keys in this order, per provider:

1. Environment variables: `GROQ_API_KEY` (and `GROQ_API_KEY_2` ... `_10`, rotated when one is rate limited), `OPENROUTER_API_KEY`, `OPENAI_API_KEY`.
2. The keys file, `~/.dspm/keys` (or the path in `DSPM_KEYS_FILE`). One key per line; the provider is read from the prefix (`gsk_`, `sk-or-`, `sk-`). `NAME=key` lines and `.env`-style files also work.

| Command | What it does |
|---|---|
| `dspm keys add [--provider P] [--stdin]` | Store a key (typed without echo, or read from standard input). |
| `dspm keys import FILE` | Copy the keys from a file, for example an old `~/.groq_keys`. |
| `dspm keys list` | Show the keys DSPM can see, masked, and where each comes from. |
| `dspm keys path` | Print the keys file in use. |

Keys are only sent in the `Authorization` header. They are never logged or printed in full. On Linux and macOS the keys file is created with mode 600.

## The problem it solves

An LLM only knows what is in its prompt. In a long conversation the facts that matter (rules, decisions, chosen values) are spread over many turns, and some of them change ("make it 30 days instead"). Each usual way of feeding the history back fails differently:

| Approach | What goes wrong (numbers from the long-chat benchmark below) |
|---|---|
| Send the whole history | Best while it fits: 50/50 correct on chats of about 4,000 tokens. It stops working when the chat outgrows the context window, is cut or compacted, or continues in a new session, and every turn re-sends everything. |
| Rolling LLM summary | Rewritten every turn, it loses details: 29/50. |
| Retrieval (Top-K chunks) | Finds old and new versions of a fact alike and can answer with the outdated one: 45/50, 1 stale. |
| Last N turns | Forgets everything older: 5/50. |

DSPM keeps a short list of the facts that are true now. One LLM call per turn (or per 8 turns, batched) turns the conversation into typed items; a changed value replaces the old one (shown as "(was X)"); the list is rendered under a fixed token budget, rules and decisions first. On the same chats: 47/50 correct from 480 tokens of memory (about 650 with the tag legend) instead of about 4,000 tokens of history.

- **Use it** when a conversation is longer than the model's context window or its compaction limit, when memory must survive into a new session (the Claude Code hook), or when the prompt has a fixed budget and facts change over time.
- **If the conversation may or may not outgrow the window**, use [`HybridMemory`](#hybrid-memory-the-full-history-while-it-fits): it sends the whole history unchanged while it fits (same prompt, same answers, same prompt-cache reuse, no extraction) and moves only the oldest turns into the memory once it does. Past a 1,500-token window, with `recall="both"`, it answered 96% on the long chats, against 90–92% for Top-K retrieval + recent turns and 76% for a rolling summary + recent turns (see [Past the window](#past-the-window-hybridmemory-with-recall)). A plain `DSPMMemory` prompt changes every turn, so a prefix cache reuses only about 30% of it, against about 95% of a full history (see [Prompt caches](#prompt-caches)).
- **Summarising a finished transcript in one go:** `compress_transcript(..., style="prose")` came within one to two questions of frontier models' summaries on DialogKit `d001` (90% against 92–94%), and scored 90% against 100% for a frontier-style summary on the held-out `d003`: a frontier model reading the whole text is still denser (see [Dialogue compression (DialogKit)](#dialogue-compression-dialogkit)).

DSPM works on text, before the model: no training, no GPU, nothing inside the model changes. It sits in front of any OpenAI-compatible server, vLLM included.

## Use as a Claude Code hook

`dspm/claude_hook.py` gives Claude Code chats a long-term memory, per project folder.

| Claude Code event | What happens | Cost |
|---|---|---|
| `SessionStart` | The memory is injected at startup, resume, `/clear` and after compaction. | No LLM call |
| `UserPromptSubmit` | The memory is ranked by the prompt and injected. Only lines not yet shown in this session are sent. | No LLM call, about 250 ms on Windows |
| `Stop` | A detached background process waits until 6 new turns have piled up (`min_pending`), then extracts them 8 per call (`batch_turns`) and saves the memory. The chat is not blocked. | One extraction call per 8 turns |
| `PreCompact`, `SessionEnd` | Extract whatever is still pending, so the memory is complete before Claude Code compacts the conversation or the session ends. | One call per 8 pending turns |

Setup (after `dspm keys add` and `dspm doctor`):

```powershell
dspm hook install --shadow     # try it first: memory is built, nothing is injected
dspm hook install              # or inject memory right away
```

`install` adds five entries to `~/.claude/settings.json` (`--scope project` writes
`.claude/settings.local.json` in the current folder instead). It keeps your other settings and
hooks, saves a timestamped backup, replaces an earlier DSPM entry instead of adding a second one,
and refuses to touch a settings file that is not valid JSON. `--model`, `--budget` and
`--provider` set the hook's options; `--dry-run` shows the result without writing.

Start a new Claude Code chat (or open `/hooks`). After a few turns:

```powershell
dspm hook report               # memory, latency, tokens, revisions, problems
dspm hook show "refund policy" # what would be injected for this prompt
dspm hook status               # installed where, with which settings and keys
dspm hook install --live       # switch shadow mode to injecting
dspm hook uninstall            # remove the entries (memory files stay)
dspm hook reset --yes          # delete this folder's memory
```

Measured live from a clean install (Groq `gpt-oss-120b`, 0.8.0, one call per turn): `Stop` returns in
about 0.3 s, the background extraction takes 2.4 to 2.9 s per turn, and injection takes 13 to 21 ms
inside the hook (about 0.3 s including Python start-up). Since 0.10.0 the extraction is batched (set
`DSPM_HOOK_BATCH_TURNS=1` and `DSPM_HOOK_MIN_PENDING=1` for the old one-call-per-turn behaviour).

**What the hook adds, measured.** A hook cannot shrink Claude Code's own history: it adds memory to the
prompt, and that pays off once Claude Code has compacted the chat. `bench/compare.py --systems
compact,compact_hook` replays that situation on the long chats: a summary plus the recent turns in a
1,500-token window, with and without the block the hook injects (its default settings: a 600-token budget,
ranked by the question), with `gpt-oss-120b` answering (`bench/results/window-long-1500-hook.md`):

| Long chats, after a compaction (1,500-token window) | Correct | "Don't know" answers | Prompt tokens (avg) | Memory upkeep |
|---|---|---|---|---|
| Summary + recent turns (what Claude Code keeps) | 76% (38/50) | 9 | 1,163 | 13 summary calls |
| The same + DSPM hook memory | **96% (48/50)** | 0 | 1,885 | + 30 extraction calls, 113,229 tokens (about 730 per turn) |
| Full history (does not fit: shown for scale) | 100% (50/50) | 0 | 3,962 | none |

The summary here is the benchmark's own rolling summary (written by `gpt-oss-120b` inside the window), a
stand-in for Claude Code's compaction summary, which Claude writes and which is usually longer; how much the
hook adds in a live chat depends on what that summary keeps. Each question is answered from a fresh prompt;
in a live chat the hook sends only lines it has not shown yet in that session. The hook extracts every turn
from the start of the chat, 6 to 8 per call, which costs more per turn than `HybridMemory` (about 520), whose
extraction starts only when the window is full. On the held-out chat (see [Past the window](#past-the-window-hybridmemory-with-recall)) the
summary alone already answered 25/25, so the hook could not add anything there (25/25, 2,103 against
1,376 prompt tokens).

**Quoting what was said, not only facts.** The memory keeps facts (rules, decisions, values), which is
not enough for "summarize my chat with X" or "why did we decide Y". So the hook also keeps the turns
themselves, split into short excerpts, in a local archive (`~/.claude/dspm/memory/<scope>.turns.jsonl`,
no LLM call), and quotes the most relevant ones under the facts. It quotes only text Claude no longer has:
turns of other sessions in the same folder, or turns from before the last compaction of this one. Nothing
is quoted while the whole chat is still in context, and an excerpt is quoted once per session.

| Your message | Excerpt budget | Match needed per excerpt |
|---|---|---|
| About the past ("summarize", "earlier", "what did we decide", "why did we", "conversation with", ...) | `DSPM_HOOK_DEEP_BUDGET`, 2000 tokens | one word of the message |
| A question ("What bug did Marta find?", ends in `?` or starts with what/which/how/did/...) | 2000 tokens | two words |
| An instruction ("fix the archive test", "show me the results") | `DSPM_HOOK_RECALL_BUDGET`, 400 tokens | two words, one of them distinctive (in at most 3% of the excerpts), so "show me the results once done" quotes nothing |

Background-task notices are not your messages: the hook skips them. An excerpt that only repeats your
message is never quoted.

Long messages (a pasted document, a long reply) are no longer cut at `DSPM_HOOK_MAX_TURN_CHARS`
(8,000 characters) before extraction: they are sent in parts, so facts at the end are kept too
(`DSPM_HOOK_SPLIT_LONG=0` for the old cut). `DSPM_HOOK_RECALL=0` turns the archive off. A folder's archive
keeps the newest 20,000 excerpts (`DSPM_HOOK_ARCHIVE_MAX`, about 17 MB); at that size loading and searching
it takes about 1.1 s per prompt on Windows, and a typical folder is far smaller. The archive holds
your prompts and Claude's replies as plain text on your disk (secrets redacted as below); `dspm hook reset
--yes` deletes it with the memory. A memory built before this version fills its archive from the start of
the transcript on the next turn.

**What quoting adds, measured.** On this project's own Claude Code chat, after its last compaction, 19 fixed
questions (`bench/answer_quality.py`; gpt-oss-120b answers and grades): the compaction summary alone 35%, with
the 0.10 hook (facts) 35%, with 0.11 quoting 80%; on questions about a long pasted conversation the summary had
dropped, 3% against 70%; wrong claims 17 against 4. The quoting rules were set after a first run on the same
questions (65%), so treat 80% as tuned, not held out. On the long chats above, quotes took the hook from 49/50 to
50/50 (gpt-oss-20b); on MultiWOZ they added nothing (slot recall 57.6% either way), as its query names no
specific topic.

Memory, cursors and logs live in `~/.claude/dspm/`. Settings are listed at the top of
`dspm/claude_hook.py` (budget, scope, injection mode, dedupe, user-only extraction, background
mode). The hook never blocks or fails the chat: errors go to the log and show in `report`.

**What leaves your machine.** The hook sends the text of your prompts and of Claude's replies (not tool
output, thinking or subagent work) to the extraction model you configured, e.g. Groq. API keys, access
tokens and private keys in that text are first replaced by `[redacted secret]` (`dspm.redact_secrets`:
Groq, OpenAI, Anthropic, OpenRouter, GitHub, GitLab, AWS, Google, Slack, Stripe and Hugging Face key
formats, JWTs, PEM private keys, `Bearer` tokens and long random values assigned to names like `API_KEY`
or `PASSWORD`). That filter catches accidents; it is not a guarantee (a short password in plain prose is
not found). A session that started before the hook was installed is read from its first message.

## Hybrid memory: the full history while it fits

`HybridMemory` is for chats that are sometimes short and sometimes long. While the history fits in the window you give it, nothing is extracted and the messages are your turns word for word: the same prompt as sending the full history, at no extra cost. When it no longer fits, the oldest turns are moved into a DSPM memory, a few LLM calls for many turns, and the prompt becomes `[memory of the older turns] + [recent turns word for word]`.

```python
from dspm import HybridMemory, make_client

hist = HybridMemory(make_client("groq"), window_tokens=6000,     # the history part of your prompt
                    recall="both")                               # optional, see below
hist.add_turn("user", "Our budget is $50 a month and we deploy on Fly.io.")
hist.add_turn("assistant", "Noted.")
reply = llm.chat(messages=hist.messages(system="You are a helpful assistant.",
                                        new_message="What is the budget?"))
hist.add_turn("user", "What is the budget?")
hist.add_turn("assistant", reply)
```

- **Below the window it is the full history.** `messages()` returns the turns unchanged (tested to be identical, with no LLM call).
- **A checkpoint, not a rewrite every turn.** Past the window, the oldest turns move into the memory until the recent turns take `keep_tokens` (default half the window); the memory is rendered once, without a query, within `memory_budget` (default a quarter of the window), and then stays exactly the same until the next checkpoint. Between checkpoints the prompt only grows at its end, so provider prompt caches work (see [Prompt caches](#prompt-caches)).
- **Recall (opt-in): what the next message needs.** The frozen block is chosen before the next message is known. With `recall`, `messages(new_message=...)` (and `as_text(query=...)`) also sends what is relevant to that message and not in the prompt yet, in the room the window has left: `"memory"` gives the memory items the block left out, best match first (current values only, with their "(was ...)" note); `"turns"` gives excerpts of the turns moved into the memory (a BM25 search over them, as retrieval would); `"both"` (or `True`) gives items first, in at most half the room, then excerpts. It goes just before the new message, so everything before it stays the same for a prefix cache. No LLM call; `recall_tokens` keeps that much of the window free at checkpoints (default 0). Past the window it raised the long-chat score from 84% to 96% (see [Past the window](#past-the-window-hybridmemory-with-recall)).
- **Failures are safe.** If an extraction call fails, those turns stay word for word and are retried at the next checkpoint (`on_extraction_error="raise"` also raises; `"keep"` does not).
- `hist.save(path)` / `hist.load(path)`, `await hist.add_turn_async(...)`, `hist.stats`, `hist.checkpoint()`, `hist.as_text()` for a plain-text prompt.

## Compressing a dialogue

```python
from dspm import compress_transcript, make_client

short = compress_transcript(open("call.txt").read(), 1000, make_client("groq"))        # at most 1000 tokens
short = compress_transcript(text, 1000, client, style="prose")                         # + checked prose rewrite
```

```powershell
dspm compress call.txt --budget 1000 > short.txt
```

A `Name: text` dialogue that already fits is returned unchanged; otherwise it is extracted in batches (8 turns per call) with the `transcript` profile (which keeps narrative details: who did what, why, how many) and rendered with `layout="grouped"` under the budget. `style="prose"` adds one to three more calls that rewrite the memory as prose. Models ignore word limits when there is more to say than fits, so the size is steered through the input: the model gets the best-ranked part of the memory that should come out near the budget, the prose is measured, and the call is repeated with more or less input until it fits and fills at least 88% of the budget. The result is checked (every number and name of each constraint and decision must still appear, otherwise those items are appended) and the structured memory is used instead if nothing fits.

## Multi-party dialogues

A role does not have to be `"user"` or `"assistant"`: any name works, and the memory shows who said what (`(Caregiver) ...`). Plain-text transcripts of `Name: text` lines can be added directly:

```python
mem.add_transcript(open("call.txt").read())                         # every speaker keeps their name
mem.add_transcript(text, speakers=["Agent", "Caregiver", "Patient"])  # only these labels start a turn ("Note: ..." stays text)
mem.add_transcript(text, roles={"Agent": "assistant"})              # rank the agent like an assistant (see assistant_rank)
await amem.async_add_transcript(text)                               # AsyncDSPMMemory
turns = dspm.parse_transcript(text)                                 # just the [(speaker, text), ...] list
```

Lines without a label continue the current turn. Named speakers other than `"assistant"` are treated like the user: their constraints and decisions are guaranteed a place.

## Async

```python
import asyncio
from dspm import AsyncDSPMMemory

mem = AsyncDSPMMemory(budget=400, max_concurrency=4)
asyncio.run(mem.async_add_turns_batch([("user", "..."), ("assistant", "..."), ("user", "...")]))
```

- **Parallel extraction.** Batch turns are extracted in parallel. Each turn sees the memory as it was when the batch started, plus the raw turns before it. Results merge in turn order.
- **Accuracy.** Revisions inside one batch are resolved by entity and attribute keys and by the heuristic. For the most accurate revision tracking, use `max_concurrency=1` or `await mem.add_turn_async(role, text)`.
- **Clients.** Async SDK clients are awaited natively.
- **Partial failures** raise `BatchExtractionError` after the successful turns are merged. Use `await mem.retry_failed_turns_async()`, or pass `on_error="skip"`.

## Persistence

```python
mem.save("memory.json")
mem.load("memory.json")                      # mode="replace" (default): restore exactly
mem.load("older.json", mode="merge")         # combine; on a conflict the current memory wins
mem.load("memory.json", strict=False)        # skip malformed parts, return warnings
mem.load("memory.json", restore_budget=True) # also apply the saved budget
```

Saved files contain conversation text. Treat them as sensitive and don't commit them.

## How it works

1. **Extraction.** Each `add_turn` makes one LLM call that returns JSON items with these fields: `type, payload, entity, attribute, value, polarity, speaker, supersedes, dependencies`.
   - The model sees the most relevant active items (40 by default, with their ids) and the previous two turns, so a revision can name the item it replaces.
   - JSON mode is used when the provider supports it.
   - Broken or truncated JSON is repaired or salvaged. Groq's `json_validate_failed` output is recovered.
2. **Types.** `constraint [CON]` and `decision [DEC]` are *critical* when the user states them (see `assistant_rank`). The others are `slot [SLOT]` (`domain.attribute = value`), `entity [ENT]`, `structure [STR]`, `code [CODE]` and `equation [EQ]`.
3. **Merge.** When an item has the same identity key or an explicit `supersedes` reference, the newer one wins. If the newer item has `polarity: cancel`, the old one is cancelled instead. When one turn disagrees with itself, both items are kept and flagged.
4. **Rendering.** Critical items come first, in full form, then without lineage, then in compact form only where that is needed. Other items are then ranked by relevance to the query, recency and type, and fill the remaining budget. Items the assistant said count half (`assistant_rank="weighted"`), so long assistant answers cannot crowd the user's own facts out. A last exact token count confirms the result is within budget.

## What is guaranteed (deterministic, tested offline)

| Guarantee | Details |
|---|---|
| **The context never exceeds the budget** | Measured on the final rendered string with the active token counter: tiktoken `cl100k_base` if installed, otherwise a conservative estimator. Llama, Gemini and other tokenizers count differently, so leave headroom when the budget is tight. |
| **Rules are never cut into fragments** | Constraints and decisions are rendered whole, or in a compact `entity attribute: value` form that is only used if it keeps every number, unit and negation, or not at all. The 0.6 behaviour of `Do not use MongoDB` becoming `Do` cannot happen. |
| **Budget policy is explicit** | When the rules cannot all fit: `"raise"` (default) raises `BudgetTooSmallError` with the required size; `"expand"` uses a larger budget for that call only; `"prioritize"` keeps the most important rules and adds an `[!] N ... omitted` line when it fits. `mem.required_budget()` gives the exact minimum. |
| **Revisions replace old values, nothing is deleted** | The old patch is marked `superseded` or `cancelled` and kept in `mem.patch_history` and `mem.revision_log`. The new one renders `(was X)`. Stale values are never rendered as current. |
| **Distinct facts are not merged by accident** | Identity is the model's `entity` + `attribute`. The text fallback only links two constraints or decisions that share a subject of two or more words, and treats labels like "Phase 2" or "turn 1" as identifiers. Different entities ("EU refunds" vs "US refunds") stay separate. Hindi, German and Chinese text are tested. |
| **Nothing fails silently** | Failed turns go to `mem.failed_turns` and can be retried with `mem.retry_failed_turns()`. Repaired or dropped items, conflicts and unknown references are listed in `mem.error_log`. |
| **Same-turn contradictions are flagged** | If one turn gives two different values for the same thing and the model doesn't mark either as a correction, both are kept, marked `[CONFLICTING STATEMENTS]` and listed in `mem.conflicts`. |
| **Saves are atomic; loads are validated** | Saving writes a temp file, calls fsync, then renames. Loading checks the schema. Saves from 0.6.x load. A corrupt file raises `CorruptMemoryError` instead of loading nothing. |
| **Rate limits are handled correctly** | The client honours `Retry-After`, the provider's reset headers and Groq's "try again in Xs". Daily quotas, bad keys and missing credits fail fast. 5xx errors back off with jitter. Up to ten Groq keys rotate: a rate-limited key rests until it resets, and the call moves on to the next key at once. |

## What depends on the model (measure it)

- **Extraction quality.** The memory is only as good as what the model extracts. The best results come when every fact is extracted, entity and attribute names stay consistent across turns, and a revision names the item it replaces (`supersedes`). If a model names the same fact differently in two turns, the old value can stay active. The fallback heuristic catches common cases, not all of them.
- **Paraphrases.** Exact and normalized duplicates are skipped. Two different phrasings of one fact, with different entity and attribute names, are both kept.
- **Relevance.** Ranking is lexical (BM25) unless you pass an `embedder`.
- **`stats["crr"]`.** This is the share of active constraints and decisions rendered intact in the last context. It cannot see facts the model never extracted. The gold checks in `scripts/live_smoke_test.py` measure that.

## Configuration

**Environment variables**

| Variable | Meaning |
|---|---|
| `GROQ_API_KEY`, `GROQ_API_KEY_2` ... `GROQ_API_KEY_10` | Groq keys (up to ten). Extra keys rotate when one is rate limited. |
| `OPENROUTER_API_KEY`, `OPENAI_API_KEY` | Provider keys. |
| `DSPM_PROVIDER` | Force `groq`, `openrouter`, `openai` or `custom`. Without it, the first provider with a key wins: OpenRouter, then Groq, then OpenAI. |
| `DSPM_MODEL`, or `GROQ_MODEL` / `OPENROUTER_MODEL` / `OPENAI_MODEL` | Model id. Without one, it is chosen automatically. |
| `GROQ_BASE_URL`, `OPENROUTER_BASE_URL`, `OPENAI_BASE_URL`; `DSPM_API_KEY` | Endpoint overrides; the key for `custom`. |
| `DSPM_TOKENIZER=estimate` | Use the built-in estimator even if tiktoken is installed. |

**`DSPMMemory(...)` parameters**

| Parameter | Default | Meaning |
|---|---|---|
| `budget` | `400` | Token budget for `get_context`, or `"auto"`: about 5% of the usable context window (64 to 500 tokens), raised to `required_budget()` when the rules need more, and capped by the window. |
| `llm_client`, `model` | `None` | Client or SDK object. When `None`, `make_client()` uses your env keys. |
| `on_budget_too_small` | `"raise"` | `"raise"`, `"expand"` or `"prioritize"` (see above). |
| `on_extraction_error` | `"raise"` | `"skip"` records the failure and continues. |
| `max_extraction_tokens` | `1500` | Output cap per extraction call. It doubles automatically, up to 8192, if the output was truncated. |
| `memory_items`, `recent_turns` | `40`, `2` | What the extractor sees. |
| `lineage` | `True` | Render `(was X)` after revised values. |
| `json_mode` | `"auto"` | `True`, `False` or `"auto"` (detected and remembered). |
| `parse_retries` | `2` | Extra calls when the model's JSON cannot be parsed. |
| `token_counter`, `embedder` | `None` | Custom counter `str -> int`; embedder `list[str] -> vectors`. |
| `heuristic_merge` | `True` | Text-based revision fallback for constraints and decisions. |
| `history_limit`, `max_payload_chars` | `200`, `2000` | Raw turns kept; longest stored item (cut at a word boundary and logged). |
| `max_turn_chars` | `12000` | Longest turn text sent to the extractor. Longer turns keep their start and end, and the cut is logged. `0` disables it. |
| `order` | `"type"` | Line order of the memory. `"type"`: grouped by type. `"stable"`: constraints/decisions first, then the rest, each oldest first; consecutive contexts share a longer beginning, which suits prompt caches (see [Prompt caches](#prompt-caches)). |
| `layout`, `profile` | `"lines"`, `"memory"` | Memory layout (`"grouped"`) and extraction instructions (`"transcript"`); see [Layouts, profiles and batching](#layouts-profiles-and-batching). |
| `coverage`, `dedupe` | `True`, `True` | Selection without a query: spread over subjects and time; skip restatements. |
| `assistant_rank` | `"weighted"` | How the assistant's items compete with the user's for the budget. `"weighted"`: they count half and the assistant's constraints/decisions are not guaranteed a place. `"after_user"`: every user item first. `"unguaranteed"`: not guaranteed, no other preference. `"legacy"`: speaker ignored, as in 0.7.0. |
| `retry` | `RetryPolicy()` | Retry and backoff settings. Waits the provider gives a reset time for (per-minute limits) do not use up `max_attempts`; one call waits at most `max_rate_limit_wait` (900 s) in total for them. |

## Layouts, profiles and batching

| | Default | Option | Effect |
|---|---|---|---|
| Layout | `layout="lines"`: one tagged line per item (the 0.9 format) | `layout="grouped"` | Sections and one line per subject, `- Mr. Nowak: (Caregiver) skipped his pills; (Agent) must not ...`. About 25% fewer tokens for the same facts. Used by `HybridMemory` and `compress_transcript`. The Claude Code hook keeps `lines` (it dedupes by line). |
| Profile | `profile="memory"`: durable items (rules, decisions, current values, facts) | `profile="transcript"` | Also keeps narrative details of a recorded dialogue. Use it to compress a call or a story, not an assistant chat. |
| Batching | `add_turn`: one call per turn | `add_turns(turns, batch_turns=8)`, `add_transcript` (8 by default) | Up to 8 turns per extraction call: about 8 times fewer calls, each batch sees the memory built so far. |
| Selection without a query | `coverage=True`, `dedupe=True` | `False` | Spread over subjects and over the conversation; skip items another chosen item already says. With a query, relevance decides as before. |

## Prompt caches

Providers and servers such as vLLM reuse the computed prefix of a prompt that starts like the previous one. A full history only grows at the end, so almost all of it is reused; DSPM's memory changes from turn to turn, so less of it is. `bench/prefix_stability.py` replays the long benchmark chats (no LLM calls) and measures this:

| Long chats (2 chats, 156 turns) | Prompt tokens sent | New tokens (not reusable from the previous prompt) |
|---|---|---|
| Full history | 157,335 | 7,616 |
| DSPM memory + last 2 turns, `order="type"` (default) | 42,784 | 35,853 |
| DSPM memory + last 2 turns, `order="stable"` | 42,784 | 29,856 |

- `order="stable"` puts constraints and decisions first, oldest first, and new items at the end of their block, so more of the memory stays identical between turns (35–41% of it reused, against 18–26%). Use it when your server has a prefix cache.
- At these lengths (about 4,000 tokens of history) a full history with a prefix cache costs less to process than a memory that changes every turn: DSPM 0.9 also spent about 2,600 extraction tokens per turn. DSPM pays off when the history no longer fits, gets compacted, or must carry over to a new session.

`HybridMemory` (0.10) is the full history until the window is full: same prompt, byte for byte, so the same prefix reuse and no extraction (on these chats with a window larger than them: 50/50, identical prompts, 0 memory calls). With a 1,500-token window, smaller than both chats, `bench/prefix_stability.py --hybrid 1500` gives:

| Long chats, 1,500-token window | Prompt tokens sent | New tokens (not reusable) | Memory upkeep |
|---|---|---|---|
| Full history | 157,335 | 7,616 (95% reusable) | none |
| `HybridMemory` | 81,570 (48% fewer) | 18,833 (77% reusable) | 22 calls, 81,536 tokens: about 520 per turn |
| `HybridMemory`, `recall="both"` | 91,527 (42% fewer) | 28,790 (69% reusable) | the same 22 calls |

The memory block changes only at checkpoints (12 in these 156 turns), so between them the prompt grows at the end like a full history. Extraction runs 8 turns per call, about a fifth of DSPM 0.9's cost per turn. Recall is new for every message and sits at the end, so it is never reused (`--recall both`: 69% reusable instead of 77%).

## Errors

| Exception | When |
|---|---|
| `BudgetTooSmallError` | Rules don't fit and the policy is `"raise"`. Has `.required` and `.budget`. |
| `ExtractionError` | The model's output could not be parsed after retries. Has `.raw_output`. |
| `RateLimitError` | Rate limited and not recoverable in time. `.daily` is True for daily quotas. |
| `FatalBackendError` | Bad key, out of credits (402), bad request or unknown model. Never retried. |
| `TransientBackendError` | 5xx or network errors that persisted through all retries. |
| `BatchExtractionError` | Some batch turns failed. Has `.failed` and `.added`. |
| `CorruptMemoryError` | The save file is unreadable or invalid. |

All derive from `DSPMError`. Backend errors also derive from `RuntimeError`, as in 0.6.

## Benchmarks

### Public benchmarks

These tests were not written by us. The context is about 1,000 tokens in both:

| Benchmark | DSPM 0.11.1 | DSPM, unreleased | Keyword search (BM25) | Other |
|---|---|---|---|---|
| MemoryAgentBench FactConsolidation, single-hop, 6K tokens of facts (out of 100) | 70 | 77 | **95** | Full text: 85 |
| LoCoMo, 2 conversations (out of 233) | 92 | 145 | **150** | Rolling summary: 31 |

"Unreleased" means code on the `main` branch that is not on PyPI yet. The LoCoMo score of 145 uses turn times and 600 extra tokens of quoted excerpts.

DSPM breaks down when there are far more facts than the budget can hold: with 32K tokens of facts it scored 13/100. The measurements are recorded in [CHANGES.md](https://github.com/zatchbell1311-wq/Kernl/blob/main/CHANGES.md); the scripts for these two benchmarks are not in the repo yet.

### Comparing with other memories

`bench/compare.py` runs DSPM next to an LLM rolling summary, Top-K retrieval (BM25 over chunks of the raw turns) and a recent-turns window, all under the same token budget, with the same model answering from each memory:

- `--dataset long`: two long multi-session chats (`bench/long_chats.py`) with answer-keyed questions about the final state: stable facts, changed values, cancelled items, exact values.
- `--dataset multiwoz`: MultiWOZ 2.2 test dialogues (`bench/data/multiwoz22_test_60.json`), scored against the gold belief state (joint goal, slot recall and precision, stale values).

```powershell
# keys come from the environment, ~/.groq_keys (--keys-file) or ~/.dspm/keys; they rotate when one is rate limited
python bench/compare.py --dataset long --model openai/gpt-oss-120b
python bench/compare.py --dataset multiwoz -n 20 --max-wait 900   # wait for daily quota to come back instead of stopping
```

<p align="center"><img src="https://raw.githubusercontent.com/zatchbell1311-wq/Kernl/main/bench/results/dspm-0.10.0-results.png" width="560" alt="DSPM 0.10.0 results with a 1,500-token window: DSPM HybridMemory 96 percent, Top-K 90 to 92 percent, summary 76 percent, recent turns 62 percent on two long chats"></p>

Earlier results in one picture: [DSPM 0.9.0](https://raw.githubusercontent.com/zatchbell1311-wq/Kernl/main/bench/results/dspm-0.9.0-all-results.png).

Results with Groq models (all four systems answered by the same model; DSPM 0.8.0):

| Dataset | Budget | DSPM | LLM summary | Top-K (BM25) | Recent turns |
|---|---|---|---|---|---|
| Long chats, `gpt-oss-120b`: 2 chats, 156 turns, 50 questions (accuracy) | 500 | **94% (47/50)** | 58% (29/50) | 90% (45/50) | 10% (5/50) |
| MultiWOZ 2.2, `gpt-oss-20b`: first 12 test dialogues (slot recall / precision) | 150 | 61.6% / **84.7%** | **65.7%** / 81.2% | 25.3% / 78.1% | 24.2% / 82.8% |
| LLM calls to keep the memory | | 1 per turn | 1 per turn | 0 | 0 |

DSPM never gave a stale value (Top-K gave 1 on the long chats and 3 on MultiWOZ). On short
task dialogues with a very small budget, the rolling summary recalled slightly more slots. On
the long chats, where facts change across sessions, DSPM was the most accurate. Full tables:
`bench/results/groq-long-v080.md` and `bench/results/groq20b-mwoz-12-v080.md`.

For scale: the **full history** (about 3,960 tokens per question, no memory at all) answered **50/50** on
the long chats (`bench/results/groq-long-full-history.md`). DSPM keeps most of that accuracy at an
eighth of the tokens; it does not beat a history that still fits.

### Past the window: HybridMemory with recall

When the whole history fits, `HybridMemory` *is* the full history (50/50, byte-identical prompts, no
memory call: `bench/results/window-long-fits.md`). With a **1,500-token window**, smaller than both
chats (about 3,960 tokens each), every system has to drop or compress something. Same budget for the
whole history part of the prompt, `gpt-oss-120b` answering (`--long-budget 1500`):

| System, 1,500-token window | Correct | Stale answers | Prompt tokens (avg) | Memory upkeep |
|---|---|---|---|---|
| `HybridMemory`, `recall="both"` | **96% (48/50)** | 0 | 1,450 | 22 calls |
| `HybridMemory`, `recall="turns"` | 96% (48/50) | 0 | 1,447 | 22 calls |
| `HybridMemory`, `recall="memory"` | 92% (46/50) | 0 | 1,395 | 22 calls |
| `HybridMemory`, no recall | 84% (42/50) | 0 | 1,341 | 22 calls |
| Top-K (BM25) + recent turns, chunks filling the window | 92% (46/50) | 1 | 1,005 | none |
| Top-K (BM25) + recent turns | 90% (45/50) | 2 | 940 | none |
| LLM summary + recent turns | 76% (38/50) | 0 | 1,163 | 13 calls |
| Recent turns only | 62% (31/50) | 0 | 1,472 | none |
| Full history (does not fit: shown for scale) | 100% | 0 | 3,962 | none |

Without recall, the memory block is chosen before the question is known, and Top-K retrieval, which
searches the old turns for every question, did better. Recall gives the hybrid the same search over
the turns it moved into the memory, while the memory keeps the current value of what changed: 14/16
changed values and no stale answer, against 12/16 and one stale for Top-K filling the window (which
runs out of matching chunks at about 1,000 tokens). Caveats: 50 questions on 2 chats (one question is
2 points: 96% against 92% is two questions), and recall was designed on these chats after the
no-recall run lost. A first design (memory items only, its room taken from the memory block,
constraints first) scored 76% and was replaced (`bench/results/window-long-1500-recall-first-design.md`).
Full tables: `bench/results/window-long-1500.md` (no recall) and `window-long-1500-recall-both.md`,
`-turns.md`, `-memory.md`.

**Held-out check.** To test the recall design on a chat it was not built on, a third long chat was written
afterwards and frozen before any run (`bench/long_chats_heldout.py`, a home renovation over 4 sessions:
74 turns, 2,776 tokens, 25 questions; SHA-256 `4e322815…f99781d`). Same 1,500-token window, same model
(`--long-set heldout`, `bench/results/window-heldout-1500.md`):

| Held-out chat, 1,500-token window | Correct | Prompt tokens (avg) |
|---|---|---|
| `HybridMemory`, `recall="both"` | 100% (25/25) | 1,430 |
| `HybridMemory`, no recall | 96% (24/25) | 1,358 |
| Top-K (BM25) + recent turns (either variant) | 100% (25/25) | 862–903 |
| LLM summary + recent turns | 100% (25/25) | 1,376 |
| Summary + recent turns + DSPM hook memory | 100% (25/25) | 2,103 |
| Recent turns only | 68% (17/25) | 1,461 |
| Full history (does not fit) | 100% (25/25) | 2,961 |

Recall held up (no answer lost, no stale value), but the check does not rank the methods: this chat is
only 1.9 times the window, against 2.6 for the first two, and everything except the recent turns alone
answered every question. The 96% against 90–92% above remains measured on the two chats recall was
designed on; a harder held-out chat is needed to confirm that margin.

### Dialogue compression (DialogKit)

[DialogKit](https://github.com/pcbua/DialogKit) (Piotr Chlebek, MIT) asks a reader model 50 single-choice
questions about a 96-turn, three-speaker home-care call (`d001`), given only a compressed version of it.
`bench/dialogkit_eval.py` reruns it with one reader for every method, at matched real sizes, using
DialogKit's own prompts, answer shuffling and letter parser, and the other methods' texts from its repo:

| Method (reader `qwen/qwen3.8-27b`, no reasoning) | Tokens | Correct |
|---|---|---|
| Original dialogue (ceiling) | 2,953 | 100% |
| Sonnet 5.5, whole dialogue, DialogKit prompt p02 | 995 | **94%** |
| ChatGPT, whole dialogue, prompt p02 | 1,002 | 92% |
| Gemma 26B, whole dialogue, prompt p01 | 848 | 80% |
| DSPM 0.3 (Gemma 26B extractor, from DialogKit) | 1,082 | 80% |
| DSPM 0.9 (Qwen 27B extractor), budget 1000 | 991 | 70% |
| DSPM 0.9, budget 2000 | 1,968 | 86% |
| DSPM 0.10 (Qwen 27B, 8 turns per call, `transcript` profile, grouped), budget 1000 | 987 | 80% |
| DSPM 0.10, same memory + `style="prose"` rewrite, budget 1000 | 913 | **90%** |
| DSPM 0.10 with `gpt-oss-120b` extracting and rewriting: grouped / + prose, budget 1000 | 994 / 988 | 76% / 90% |

In 0.9 the memory held most of the facts it missed at budget 1000, but one line per fact made it about
as long as the call itself, so at a third of the size most lines had to go. 0.10 groups the lines by
subject (80%), and the opt-in prose rewrite turns the same memory into dense prose: 90%, one to two
questions behind the frontier summaries at a slightly smaller size, with a 27B model doing the
extraction and the rewrite. 50 questions is a small sample (one question is 2 points), and this
dialogue was used while building 0.10. Full tables: `bench/results/dialogkit-d001.md` (0.9),
`bench/results/dialogkit-d001-v3.md` (0.10; its prose row, 88%, was scored before the name-check fix
below) and `bench/results/dialogkit-d001-prose-fix.md` (the prose row with the fix).

**Held-out check.** `d003` (161 turns, the same three roles, 3,909 tokens, 134 questions) was not used
while building 0.10. DialogKit has no frontier summaries of it, so the reference is a summary written
by Claude Opus 5.5 with DialogKit's prompt p02 at DSPM's size, before and without seeing the questions
(`bench/data/dialogkit-d003-frontier-style-opus55.txt`). Same reader, 40 questions sampled with seed 42:

| Method (reader `qwen/qwen3.8-27b`, no reasoning) | Tokens | Correct |
|---|---|---|
| Original dialogue (ceiling) | 3,909 | 100% (40/40) |
| Frontier-style summary (Claude Opus 5.5, prompt p02) | 1,065 | **100%** (40/40) |
| DSPM 0.10 + `style="prose"`, budget 1065 | 946 | 90% (36/40) |
| DSPM 0.10 with `gpt-oss-120b` extracting and rewriting: grouped / + prose, budget 1065 | 1,045 / 1,048 | 90% / 92% (37/40) |

A frontier model reading the whole dialogue still keeps more than DSPM extracting it in batches of 8
turns: three to four questions in 40 here. A model four times larger for the extraction and the rewrite
(`gpt-oss-120b` instead of Qwen 27B, same reader) changed the scores by one or two questions either way
(d001: 90% with the rewrite, 76% without; d003: 92%, 90%), so the size of the extraction model is not
what holds it back on these dialogues (`bench/results/dialogkit-d001-120b.md`,
`bench/results/dialogkit-d003-heldout-120b.md`); a frontier model as DSPM's extractor was not tested.
The held-out run also found a bug: the check that every name of a
constraint or decision survives the rewrite looked for "Harrison's" and not "Harrison", so six
decisions counted as lost and the prose was thrown away for the structured memory (which also scored
90%, `bench/results/dialogkit-d003-heldout.md`). Fixed in 0.10.0: `bench/results/dialogkit-d003-heldout-fix.md`.

Every reply, and every provider error the memory recovers from, is cached in `bench/results/cache`, so a stopped run resumes where it left off and a rerun replays exactly. Results go to `bench/results/<name>.md` and `.json`; chats finished before a stop are kept and marked partial. Offline tests: `tests/test_bench.py`.

## Testing

**Offline:** no keys, no network, about 15 s. The tests never read your keys file. Run from the package folder:

```powershell
python -m unittest discover -s tests
```

**Live:** uses your API key and a few cents' worth of tokens (free tiers work):

```powershell
$env:GROQ_API_KEY = "gsk_..."
python scripts/live_smoke_test.py --provider groq --qa
```

```powershell
$env:OPENROUTER_API_KEY = "sk-or-v1-..."
python scripts/live_smoke_test.py --provider openrouter --qa
```

The script plays a 13-turn conversation through the memory and checks the result:
- **17 gold facts:** revisions replaced the old values; negations and units survived; the cancelled plan is not shown as active; the stale date is gone.
- **Budget enforcement** at five budgets.
- **Save/load round trip.**
- With `--qa`, it also asks the model a question that can only be answered from memory.

It prints the chosen model, every revision, the error log and token usage. Exit code `0` means everything passed, `1` means some checks failed (the output shows which), and `2` means a setup or provider problem such as a missing key or no credits.

Options:
- `--model ID` and `--budget N`.
- `--async --concurrency N`: batch mode.
- `--save FILE`: keep the memory JSON.
- `--verbose`: debug logs. Your key is never printed.

Cost: one extraction call per turn, about 1.5K to 3K tokens each, so roughly 25K to 45K tokens per run. On Groq's free tier, the client may pause to wait out per-minute token limits; that is expected. Groq's daily token limits are per model, so if one model's quota is used up, try `--model` with another.

## Status and history

0.7.0 is a rewrite of 0.6.5, made after an independent audit. [CHANGES.md](https://github.com/zatchbell1311-wq/Kernl/blob/main/CHANGES.md)
maps every audit finding to what changed. 0.7.1 added a Claude Code hook. 0.8.0 added the `dspm`
command (keys, `doctor`, one-step hook install). 0.9.0 answers an external review (DialogKit and
vLLM tests by Piotr Chlebek): a plain [problem statement](#the-problem-it-solves), multi-party
transcripts, a cache-friendly line order, a fix for compact rules that could flip a negation, and
honest measurements against full history, prompt caches and frontier-model compression. 0.10.0 works on
the three places where those measurements showed DSPM behind: `HybridMemory` (the full history while it
fits, question-aware recall past it), extraction of 8 turns per call, a grouped layout and an opt-in prose
rewrite.

| | |
|---|---|
| **Tested offline** | 437 tests on `main` (426 in the 0.11.1 release): stdlib `unittest`, scripted fake LLMs and a local mock HTTP server. They cover merging and revisions, budget enforcement, rendering, persistence, retries and rate limits, async ordering, adversarial inputs and the live-test script itself. About 20 s, no network. |
| **Not provable offline** | How well a particular *model* extracts facts. That is what `scripts/live_smoke_test.py` measures against a real provider. Run it with your keys before relying on a model. |
| **Python versions** | Full suite run against the installed wheel in clean virtual environments (Windows): 0.11.1, 0.11.0, 0.10.0 and 0.9.0 on Python 3.9 and 3.13, 0.8.0 on 3.9, 3.10, 3.11, 3.12 and 3.13. |
| **Tested live** | Groq `openai/gpt-oss-120b`, `openai/gpt-oss-20b` and `qwen/qwen3.8-27b`: the benchmarks below and `dspm doctor`. The hook end to end from a clean install in 0.9 (install, three background extractions, injection, report, uninstall); the 0.10 batched hook is tested offline only. |
| **Tested with stand-ins only** | `openai` and `groq` SDK client objects, because those packages were not installed in the test environment. The built-in HTTP client is the fully tested path, and it is what `make_client()` returns. |

## Performance

Measured on the test machine with the estimator tokenizer:

- `select()` over 5,000 patches: about 0.5 s on the first call and 0.06 s on later calls, which hit the cache. 1,500 constraints: 0.17 s. For comparison, the audit measured about 25 s for 3,000 patches in 0.6.5.
- Extraction prompt per turn: about 635 tokens of instructions, plus up to about 950 tokens of memory snapshot and recent turns, plus the output.

## Migrating from 0.6.x

- **Dependencies.** `openai`, `numpy`, `groq`, `scikit-learn` and `sentence-transformers` are no longer needed. `import dspm` works on a bare Python install.
- **`load()` mode.** It now defaults to `mode="replace"`. Merging an older file can no longer overwrite newer state, and in `"merge"` mode the current memory wins.
- **Unreadable save file.** It raises `CorruptMemoryError`, even with `strict=False`. 0.6 silently loaded nothing.
- **`stats["crr"]`.** It is now the share of active constraints and decisions rendered intact in the last context, and `None` before the first `get_context`. Other stats keys are kept, and new ones were added.
- **Budget.** `on_budget_too_small="expand"` no longer permanently changes `mem.budget`. The dense and ultra-compact modes, which reduced rules to bare numbers, are gone.
- **Logs.** `error_log` now actually records problems. Normal supersessions go to `revision_log`.
- **Saves.** 0.6.x save files load and are re-merged with the 0.7 rules, so revisions that 0.6 missed are fixed on load.
- **Async.** Turn numbering continues across batches, and failures are reported instead of swallowed.
- **Unchanged.** The legacy names (`LLMClient`, `extract_patches`, `CorruptNotebookError`, `DSPMEngine.compress`) are still available. When several keys are set, provider preference is still OpenRouter, then Groq, then OpenAI.

## Limitations

- On two public benchmarks, plain keyword search (BM25) beat DSPM (see [Public benchmarks](#public-benchmarks)). If your facts rarely change, start with keyword search: it is simpler and needs no extra model calls.
- Extraction costs LLM tokens as the conversation grows: about 2,600 tokens per turn with one call per turn (`add_turn`, as in 0.9), about 400–650 with 8 turns per call (`add_turns`, `HybridMemory`) on the long-chat benchmark, about 730 for the Claude Code hook (every turn, 6 to 8 per call), and nothing while `HybridMemory` still holds the full history.
- The Claude Code hook adds to Claude Code's prompt; it cannot shrink Claude Code's own history. On the long chats after a compaction it added about 720 prompt tokens per question (1,885 against 1,163) and lifted the answers from 76% to 96%. Before a compaction, the memory it adds repeats what is still in Claude Code's context (it comes from the same turns); there it helps only by carrying memory into a new session.
- On short task dialogues with a very small budget (MultiWOZ, 150 tokens), an LLM rolling summary recalled slightly more slots than DSPM (65.7% against 61.6%; 60.6% with 8 turns per call, which needs 7 times fewer calls).
- `DSPMMemory` alone does not beat a full history that still fits in the context window (50/50 against 47/50 on the long chats). `HybridMemory` is that full history until it stops fitting; past a window smaller than the chat it answered 96% with recall (84% without), and its prompts are less reusable from a prefix cache (69% with recall, 77% without, against 95%; see [Prompt caches](#prompt-caches)). Its recall was tuned on the same two chats it was measured on; on a held-out chat it scored 100%, but so did Top-K and the summary, so that margin is not confirmed yet.
- Compressing a finished, detail-heavy dialogue to a third of its size or less, frontier models' summaries still kept more: 92–94% against 90% with the prose rewrite (80% without) on DialogKit `d001`, and 100% against 90–92% on the held-out `d003`, with Qwen 27B or `gpt-oss-120b` doing the extraction and the rewrite.
- With the default `assistant_rank="weighted"`, an item the assistant said needs about twice the relevance of one the user said to win the same space. Facts that only the assistant states (a booking reference, a suggested name) can be left out under a very small budget.
- The budget is measured with cl100k or the estimator, not each provider's own tokenizer.
- This is a memory of facts, not a document retrieval system or vector database.
- Turns longer than `max_turn_chars` are shortened before extraction (start and end kept, logged), so facts in the middle of a very long message can be missed.
- Stopword-based subject matching is tuned for English. For other languages, revisions rely on the model's entity and attribute output. Distinct facts in other languages are not merged by accident.

## Feedback

DSPM needs testers with real long chats. If it keeps an outdated rule or drops one that matters, please [open an issue](https://github.com/zatchbell1311-wq/Kernl/issues) with a short example and private details removed.

## Citation

```bibtex
@misc{dubey2026dspm,
  author    = {Dubey, Dhruv},
  title     = {DSPM: Dynamic Semantic Patch Memory for Token-Efficient Long-Dialogue LLM Context Management},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.19438636}
}
```

The preprint (April 2026) describes an early version. Its numbers come from a different test, so use the results in this README for the current release.

## License

MIT. See [LICENSE](https://github.com/zatchbell1311-wq/Kernl/blob/main/LICENSE). Built by Dhruv Dubey at Kernl.
