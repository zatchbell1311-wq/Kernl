"""The ``dspm`` command: keys, a health check, and the Claude Code hook.

    dspm keys add                 store an API key in ~/.dspm/keys (typed, not echoed)
    dspm keys import FILE         copy keys from a file (one per line, or NAME=key lines)
    dspm keys list                the keys DSPM can see, masked, and where they come from
    dspm keys path                the keys file in use
    dspm doctor                   check Python, keys, provider, model and one real extraction
    dspm compress FILE --budget N shrink a "Name: text" dialogue to N tokens (FILE or - for stdin)
    dspm hook install [--shadow]  add the Claude Code hook to ~/.claude/settings.json
    dspm hook uninstall           remove it (the memory files stay)
    dspm hook status              is it installed, with which settings, keys and memory
    dspm hook report | show | reset | settings    (same as python -m dspm.claude_hook ...)

``python -m dspm`` runs the same command.
"""
from __future__ import annotations

import argparse
import getpass
import json
import os
import platform
import shutil
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import claude_hook
from ._version import __version__
from .client import (PROVIDERS, _provider_from_key, key_sources, keys_file_path, make_client,
                     parse_keys_text, read_keys_file)
from .errors import BackendError, DSPMError
from .persistence import atomic_write_text

KEY_NAMES = {"groq": "GROQ_API_KEY", "openrouter": "OPENROUTER_API_KEY", "openai": "OPENAI_API_KEY"}
HOOK_PASSTHROUGH = ("report", "show", "reset", "settings")
DOCTOR_TURN = "Our refund window is 14 days, and we never store raw card numbers."


def _mask(key: str) -> str:
    return (key[:4] + "..." + key[-4:]) if len(key) > 12 else "****"


def _err(msg: str) -> None:
    print(f"dspm: {msg}", file=sys.stderr)


# =========================================================================== keys
def _write_keys(path: str, keys: Dict[str, List[str]]) -> None:
    lines = ["# dspm API keys: one NAME=key per line. Read by dspm when the environment has none.",
             "# Keep this file private; never commit it."]
    for provider, values in keys.items():
        lines += [f"{KEY_NAMES[provider]}={k}" for k in values]
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    atomic_write_text(path, "\n".join(lines) + "\n")
    if os.name != "nt":
        os.chmod(path, 0o600)


def _merge_keys(path: str, new: Dict[str, List[str]]) -> Tuple[int, Dict[str, List[str]]]:
    have = read_keys_file(path)
    added = 0
    for provider, values in new.items():
        bucket = have.setdefault(provider, [])
        for k in values:
            if k not in bucket:
                bucket.append(k)
                added += 1
    return added, have


def cmd_keys(args: argparse.Namespace) -> int:
    path = keys_file_path()
    if args.keys_cmd == "path":
        print(path)
        return 0
    if args.keys_cmd == "list":
        found = False
        for provider, cfg in PROVIDERS.items():
            env = [(n, os.environ[n].strip()) for n in cfg["key_envs"] if (os.environ.get(n) or "").strip()]
            if env:
                found = True
                print(f"{provider:11s} environment: " + ", ".join(f"{n}={_mask(v)}" for n, v in env))
                continue
            keys = read_keys_file(path).get(provider, [])
            if keys:
                found = True
                print(f"{provider:11s} {path}: " + ", ".join(_mask(k) for k in keys))
        if not found:
            print("No keys found. Add one with: dspm keys add")
        return 0 if found else 1
    if args.keys_cmd == "add":
        key = sys.stdin.readline().strip() if args.stdin else getpass.getpass("API key (input hidden): ").strip()
        provider = args.provider or _provider_from_key(key)
        if not key or " " in key:
            _err("no key given")
            return 2
        if provider not in KEY_NAMES:
            _err("cannot tell the provider from this key; pass --provider groq|openrouter|openai")
            return 2
        added, merged = _merge_keys(path, {provider: [key]})
        _write_keys(path, merged)
        print(f"{'Added' if added else 'Already present:'} {provider} key {_mask(key)} in {path}"
              f" ({len(merged[provider])} {provider} key(s) in the file)")
        return 0
    if args.keys_cmd == "import":
        try:
            with open(os.path.expanduser(args.file), encoding="utf-8-sig") as fh:
                new = parse_keys_text(fh.read())
        except OSError as exc:
            _err(f"cannot read {args.file}: {exc.strerror or exc}")
            return 2
        if not new:
            _err(f"no keys found in {args.file}")
            return 2
        added, merged = _merge_keys(path, new)
        _write_keys(path, merged)
        print(f"Imported {added} new key(s) into {path}: "
              + ", ".join(f"{p} {len(v)}" for p, v in merged.items()))
        return 0
    return 2


# =========================================================================== doctor
def cmd_doctor(args: argparse.Namespace) -> int:
    from .memory import DSPMMemory
    from .tokens import get_default_counter

    counter = get_default_counter()
    print(f"dspm {__version__} | Python {platform.python_version()} | {platform.system()}")
    print(f"token counter: {'tiktoken (cl100k)' if 'tiktoken' in getattr(counter, '__name__', '') else 'built-in estimator'}")
    sources = key_sources()
    for provider in PROVIDERS:
        where, n = sources.get(provider, ("-", 0))
        print(f"keys  {provider:11s} {n if n else 'none'}" + (f"  ({where})" if n else ""))
    if not sources and not args.base_url:
        print("\nNo API key found. Add one with: dspm keys add")
        return 1
    try:
        t0 = time.perf_counter()
        client = make_client(args.provider or "auto", args.model, base_url=args.base_url)
        print(f"provider {client.provider} | model {client.model} | {client.key_count} key(s) "
              f"| ready in {time.perf_counter() - t0:.1f}s")
        if args.no_call:
            print("\nOK (no test call made)")
            return 0
        mem = DSPMMemory(budget=200, llm_client=client, on_extraction_error="raise")
        t0 = time.perf_counter()
        mem.add_turn("user", DOCTOR_TURN)
        secs = time.perf_counter() - t0
        context = mem.get_context("refund policy")
    except (BackendError, DSPMError, ValueError) as exc:
        print(f"\nFAILED: {type(exc).__name__}: {exc}")
        print("Check the key (dspm keys list), the model name, or try another with --model.")
        return 1
    print(f"test extraction: {secs:.1f}s, {mem.stats['active_patches']} item(s)")
    for line in context.splitlines():
        print("  " + line)
    if not mem.stats["active_patches"]:
        print("\nFAILED: the model returned no facts; try another model with --model")
        return 1
    print("\nOK: DSPM is ready.")
    return 0


def cmd_compress(args: argparse.Namespace) -> int:
    from .compress import compress_transcript

    try:
        if args.file == "-":
            text = sys.stdin.read()
        else:
            with open(args.file, "r", encoding="utf-8") as fh:
                text = fh.read()
    except (OSError, UnicodeDecodeError) as exc:
        _err(f"cannot read {args.file}: {exc}")
        return 1
    if not text.strip():
        _err("the dialogue is empty")
        return 1
    try:
        client = make_client(args.provider or "auto", args.model, base_url=args.base_url)
        out = compress_transcript(text, args.budget, client, speakers=args.speakers or None, layout=args.layout,
                                  style=args.style, profile=args.profile, legend=args.legend,
                                  batch_turns=args.batch_turns)
    except (BackendError, DSPMError, ValueError) as exc:
        _err(f"{type(exc).__name__}: {exc}")
        return 1
    if args.output:
        atomic_write_text(args.output, out + "\n")
        print(f"wrote {args.output} ({len(out)} characters)", file=sys.stderr)
    else:
        print(out)
    return 0


# =========================================================================== hook
def settings_path(scope: str, cwd: Optional[str] = None) -> str:
    if scope == "project":
        return os.path.join(cwd or os.getcwd(), ".claude", "settings.local.json")
    return os.path.join(os.path.expanduser("~"), ".claude", "settings.json")


def _is_ours(entry: Any) -> bool:
    command = entry.get("command", "") if isinstance(entry, dict) else ""
    return any(m in str(command) for m in claude_hook.HOOK_MARKERS)


def strip_hook(settings: Dict[str, Any]) -> int:
    """Remove DSPM's entries from ``settings["hooks"]`` in place; returns how many were removed."""
    hooks = settings.get("hooks")
    if not isinstance(hooks, dict):
        return 0
    removed = 0
    for event in list(hooks):
        groups = hooks[event]
        if not isinstance(groups, list):
            continue
        kept_groups = []
        for group in groups:
            if isinstance(group, dict) and isinstance(group.get("hooks"), list):
                kept = [h for h in group["hooks"] if not _is_ours(h)]
                removed += len(group["hooks"]) - len(kept)
                if kept:
                    kept_groups.append({**group, "hooks": kept})
            else:
                kept_groups.append(group)
        if kept_groups:
            hooks[event] = kept_groups
        else:
            del hooks[event]
    if not hooks:
        del settings["hooks"]
    return removed


def add_hook(settings: Dict[str, Any], snippet: Dict[str, Any]) -> None:
    hooks = settings.setdefault("hooks", {})
    for event, groups in snippet["hooks"].items():
        hooks.setdefault(event, []).extend(groups)


def _load_settings(path: str) -> Dict[str, Any]:
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8-sig") as fh:
        text = fh.read()
    if not text.strip():
        return {}
    data = json.loads(text)
    if not isinstance(data, dict) or not isinstance(data.get("hooks", {}), dict):
        raise ValueError("expected a JSON object with an optional \"hooks\" object")
    return data


def _save_settings(path: str, data: Dict[str, Any]) -> Optional[str]:
    backup = None
    if os.path.exists(path):
        backup = f"{path}.dspm-backup-{time.strftime('%Y%m%d-%H%M%S')}"
        shutil.copy2(path, backup)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    atomic_write_text(path, json.dumps(data, indent=2) + "\n")
    return backup


def _update_hook_config(args: argparse.Namespace) -> Optional[str]:
    changes: Dict[str, Any] = {}
    if getattr(args, "shadow", False):
        changes["inject"] = "off"
    if getattr(args, "live", False):
        changes["inject"] = "prompt"
    for name in ("model", "provider", "budget"):
        value = getattr(args, name, None)
        if value:
            changes[name] = value
    if not changes:
        return None
    home = claude_hook.Config.load().home
    path = os.path.join(home, "config.json")
    current: Dict[str, Any] = {}
    if os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as fh:
                loaded = json.load(fh)
            current = loaded if isinstance(loaded, dict) else {}
        except (OSError, ValueError):
            current = {}
    current.update(changes)
    if not args.dry_run:
        os.makedirs(home, exist_ok=True)
        atomic_write_text(path, json.dumps(current, indent=2) + "\n")
    return path + "  " + json.dumps(changes)


def cmd_hook(args: argparse.Namespace) -> int:
    path = settings_path(args.scope, args.cwd)
    if args.hook_cmd == "status":
        return _hook_status(args)
    try:
        settings = _load_settings(path)
    except (OSError, ValueError) as exc:
        _err(f"cannot read {path}: {exc}. Fix or move it; nothing was changed.")
        return 2
    removed = strip_hook(settings)
    if args.hook_cmd == "uninstall":
        if not removed:
            print(f"The DSPM hook is not in {path}; nothing to do.")
            return 0
        if args.dry_run:
            print(f"Would remove {removed} DSPM hook entries from {path}")
            return 0
        backup = _save_settings(path, settings)
        print(f"Removed {removed} DSPM hook entries from {path} (backup: {backup}).")
        print("The memory files stay; delete a folder's memory with: dspm hook reset --yes")
        return 0

    snippet = claude_hook.settings_snippet(args.launcher)
    add_hook(settings, snippet)
    config_note = _update_hook_config(args)
    if args.dry_run:
        print(f"Would write {path}:\n" + json.dumps(settings, indent=2))
        if config_note:
            print(f"Would update {config_note}")
        return 0
    backup = _save_settings(path, settings)
    verb = "Updated" if removed else "Installed"
    print(f"{verb} the DSPM hook in {path}" + (f" (backup: {backup})" if backup else ""))
    if config_note:
        print(f"Hook settings: {config_note}")
    cfg = claude_hook.Config.load()
    mode = {"off": "shadow mode (memory is built, nothing is injected)",
            "session": "inject at session start only", "prompt": "inject at session start and every prompt"}
    print(f"Mode: {mode.get(cfg.inject, cfg.inject)}; budget {cfg.budget} tokens; memory in {cfg.home}")
    if not key_sources():
        print("\nWARNING: no API key found, so nothing will be extracted. Run: dspm keys add")
    print("\nRestart Claude Code (or open /hooks) to load it. Check it with: dspm hook report")
    return 0


def _hook_status(args: argparse.Namespace) -> int:
    installed = False
    for scope in ("user", "project"):
        path = settings_path(scope, args.cwd)
        try:
            settings = _load_settings(path)
        except (OSError, ValueError) as exc:
            print(f"{scope:8s} {path}: unreadable ({exc})")
            continue
        commands = [h.get("command") for groups in settings.get("hooks", {}).values() if isinstance(groups, list)
                    for g in groups if isinstance(g, dict) for h in g.get("hooks", []) if _is_ours(h)]
        installed = installed or bool(commands)
        print(f"{scope:8s} {path}: " + (f"installed ({len(commands)} events)" if commands else "not installed"))
    cfg = claude_hook.Config.load()
    print(f"settings inject={cfg.inject} budget={cfg.budget} scope={cfg.scope} "
          f"model={cfg.model or 'auto'} home={cfg.home}")
    sources = key_sources()
    print("keys     " + (", ".join(f"{p} {n} ({w})" for p, (w, n) in sources.items()) or "none: run dspm keys add"))
    paths = claude_hook.Paths.of(cfg, claude_hook.scope_id(cfg, args.cwd or os.getcwd(), ""))
    if os.path.exists(paths.memory):
        print(f"memory   {paths.memory} ({os.path.getsize(paths.memory):,} bytes); details: dspm hook report")
    else:
        print("memory   none yet for this folder")
    return 0 if installed else 1


# =========================================================================== entry point
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="dspm", description="DSPM memory: keys, health check, compress, Claude Code hook.")
    p.add_argument("--version", action="version", version=f"dspm {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    k = sub.add_parser("keys", help="manage API keys in ~/.dspm/keys")
    ks = k.add_subparsers(dest="keys_cmd", required=True)
    a = ks.add_parser("add", help="add a key (asked for, not echoed)")
    a.add_argument("--provider", choices=sorted(KEY_NAMES))
    a.add_argument("--stdin", action="store_true", help="read the key from standard input")
    i = ks.add_parser("import", help="import keys from a file")
    i.add_argument("file")
    ks.add_parser("list", help="show the keys DSPM can see (masked)")
    ks.add_parser("path", help="print the keys file path")

    d = sub.add_parser("doctor", help="check keys, provider, model and one real extraction")
    d.add_argument("--provider", default="")
    d.add_argument("--model", default=None)
    d.add_argument("--base-url", default=None)
    d.add_argument("--no-call", action="store_true", help="skip the test extraction call")

    c = sub.add_parser("compress", help='shrink a "Name: text" dialogue to a token budget')
    c.add_argument("file", help="the dialogue (a text file) or - for standard input")
    c.add_argument("--budget", type=int, default=1000, help="most tokens in the result (default 1000)")
    c.add_argument("--profile", choices=("transcript", "memory"), default="transcript",
                   help="transcript keeps narrative details (default); memory keeps durable items only")
    c.add_argument("--layout", choices=("grouped", "lines"), default="grouped")
    c.add_argument("--style", choices=("memory", "prose"), default="memory",
                   help="prose adds one LLM call that rewrites the memory as checked prose")
    c.add_argument("--speakers", nargs="+", metavar="NAME", help="only these speaker labels start a turn")
    c.add_argument("--batch-turns", type=int, default=8, help="turns per extraction call (default 8)")
    c.add_argument("--legend", action="store_true", help="put the format legend in front")
    c.add_argument("--output", "-o", default=None, help="write to this file instead of standard output")
    c.add_argument("--provider", default="")
    c.add_argument("--model", default=None)
    c.add_argument("--base-url", default=None)

    h = sub.add_parser("hook", help="Claude Code hook: install, uninstall, status, report, show, reset")
    hs = h.add_subparsers(dest="hook_cmd", required=True)
    for name, text in (("install", "add the hook to Claude Code settings (keeps a backup)"),
                       ("uninstall", "remove the hook from Claude Code settings"),
                       ("status", "show whether and how the hook is installed")):
        c = hs.add_parser(name, help=text)
        c.add_argument("--scope", choices=("user", "project"), default="user",
                       help="user: ~/.claude/settings.json (default); project: .claude/settings.local.json")
        c.add_argument("--cwd", default=None, help="project folder (default: current folder)")
        c.add_argument("--dry-run", action="store_true", help="print the result, change nothing")
        if name == "install":
            mode = c.add_mutually_exclusive_group()
            mode.add_argument("--shadow", action="store_true", help="build memory but inject nothing")
            mode.add_argument("--live", action="store_true", help="inject memory (the default mode)")
            c.add_argument("--model", default=None, help="extraction model, e.g. openai/gpt-oss-20b")
            c.add_argument("--provider", default=None, choices=("groq", "openrouter", "openai", "custom"))
            c.add_argument("--budget", type=int, default=None, help="token budget of the injected memory")
            c.add_argument("--launcher", default=None, help=argparse.SUPPRESS)
    for name in HOOK_PASSTHROUGH:
        hs.add_parser(name, help=f"same as: python -m dspm.claude_hook {name} ...", add_help=False)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    claude_hook.safe_console()
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) >= 2 and argv[0] == "hook" and argv[1] in HOOK_PASSTHROUGH:
        return claude_hook.main(argv[1:])
    args = build_parser().parse_args(argv)
    if args.cmd == "keys":
        return cmd_keys(args)
    if args.cmd == "doctor":
        return cmd_doctor(args)
    if args.cmd == "compress":
        return cmd_compress(args)
    if args.cmd == "hook":
        return cmd_hook(args)
    return 2


if __name__ == "__main__":
    sys.exit(main())
