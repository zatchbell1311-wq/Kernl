"""Saving and loading memory: atomic writes, schema validation, legacy files.

File format (schema version 2)::

    {"format": "dspm-memory", "schema_version": 2, "dspm_version": "0.7.0",
     "saved_at": "2026-12-16T12:00:00Z", "next_turn": 12, "budget": 400,
     "patches": [...], "turn_history": [...], "failed_turns": [...], "counters": {...}}

Files written by dspm 0.6.x (``{"version": "0.6.x", "turn_index": ..., "patches": [...]}``)
are still readable; their patches are re-merged with the current revision rules.
"""
from __future__ import annotations

import datetime as _dt
import json
import os
import tempfile
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union

from ._version import __version__
from .errors import CorruptMemoryError
from .patch import SemanticPatch

FORMAT_NAME = "dspm-memory"
SCHEMA_VERSION = 2
PathLike = Union[str, "os.PathLike[str]"]

# Windows refuses to replace a file another process has open (a concurrent reader,
# OneDrive, an antivirus scan).  Those locks are brief, so the rename is retried.
REPLACE_RETRY_DELAYS = (0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0)


def _replace(tmp: str, path: str) -> None:
    delays = REPLACE_RETRY_DELAYS if os.name == "nt" else ()
    for delay in delays:
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(delay)
    os.replace(tmp, path)


def atomic_write_text(path: PathLike, text: str) -> None:
    """Write ``text`` to ``path`` atomically.

    The data goes to a temporary file in the same directory, is flushed and
    fsync'ed, then moved over the target with :func:`os.replace`.  A crash or
    error at any point leaves either the old file or the new file, never a
    partial one, and the temporary file is removed on failure.  On Windows the
    rename is retried for about 3 s while another process holds the target open.
    """
    path = os.fspath(path)
    directory = os.path.dirname(os.path.abspath(path)) or "."
    fd, tmp = tempfile.mkstemp(prefix="." + os.path.basename(path) + ".", suffix=".tmp", dir=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        _replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    if hasattr(os, "O_DIRECTORY"):                # POSIX: make the rename itself durable
        try:
            dfd = os.open(directory, os.O_DIRECTORY)
            try:
                os.fsync(dfd)
            finally:
                os.close(dfd)
        except OSError:
            pass


def build_state(*, patches: List[SemanticPatch], next_turn: int, budget: Any,
                turn_history: List[dict], failed_turns: List[dict],
                counters: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "format": FORMAT_NAME,
        "schema_version": SCHEMA_VERSION,
        "dspm_version": __version__,
        "saved_at": _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "next_turn": int(next_turn),
        "budget": budget,
        "patches": [p.to_dict() for p in patches],
        "turn_history": [dict(t) for t in turn_history],
        "failed_turns": [dict(t) for t in failed_turns],
        "counters": dict(counters),
    }


def save_state(path: PathLike, state: Dict[str, Any]) -> None:
    atomic_write_text(path, json.dumps(state, ensure_ascii=False, indent=1))


@dataclass
class LoadedState:
    patches: List[SemanticPatch]
    next_turn: int = 0
    budget: Any = None
    turn_history: List[dict] = field(default_factory=list)
    failed_turns: List[dict] = field(default_factory=list)
    counters: Dict[str, Any] = field(default_factory=dict)
    legacy: bool = False
    warnings: List[str] = field(default_factory=list)


def _int(value: Any, default: int = 0) -> int:
    if isinstance(value, bool):
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _turn_records(raw: Any, strict: bool, what: str, warnings: List[str]) -> List[dict]:
    if raw is None:
        return []
    if not isinstance(raw, list):
        if strict:
            raise CorruptMemoryError(f"'{what}' must be a list")
        warnings.append(f"ignored malformed '{what}'")
        return []
    out = []
    for i, rec in enumerate(raw):
        if (isinstance(rec, dict) and isinstance(rec.get("text"), str)
                and not isinstance(rec.get("turn_index"), bool) and isinstance(rec.get("turn_index"), int)):
            item = {"turn_index": rec["turn_index"], "role": str(rec.get("role") or "user"), "text": rec["text"]}
            for extra in ("error", "error_type", "attempts"):
                if extra in rec:
                    item[extra] = rec[extra]
            out.append(item)
        elif strict:
            raise CorruptMemoryError(f"'{what}[{i}]' is malformed")
        else:
            warnings.append(f"skipped malformed '{what}[{i}]'")
    return out


def read_state(path: PathLike, strict: bool = True) -> LoadedState:
    """Read and validate a saved memory file.

    ``strict=True`` raises :class:`CorruptMemoryError` on any problem.
    ``strict=False`` skips malformed parts and reports them in ``warnings``
    (an unreadable file still raises: there is nothing to load).
    """
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except FileNotFoundError:
        raise
    except (OSError, ValueError) as exc:     # JSONDecodeError and UnicodeDecodeError are ValueErrors
        raise CorruptMemoryError(f"cannot read {os.fspath(path)}: {exc}") from exc
    return parse_state(data, strict=strict)


def parse_state(data: Any, strict: bool = True) -> LoadedState:
    """Validate a memory state already parsed from JSON (see :func:`read_state`)."""
    if not isinstance(data, dict):
        raise CorruptMemoryError("memory file must contain a JSON object")

    warnings: List[str] = []
    legacy = data.get("format") is None and "patches" in data and "schema_version" not in data
    if not legacy:
        if data.get("format") != FORMAT_NAME:
            raise CorruptMemoryError(f"not a dspm memory file (format={data.get('format')!r})")
        version = data.get("schema_version")
        if isinstance(version, bool) or not isinstance(version, int) or version < 1:
            raise CorruptMemoryError(f"invalid schema_version {version!r}")
        if version > SCHEMA_VERSION:
            msg = (f"file uses schema_version {version}; this dspm ({__version__}) understands "
                   f"up to {SCHEMA_VERSION}")
            if strict:
                raise CorruptMemoryError(msg + " - upgrade dspm-memory or load with strict=False")
            warnings.append(msg)

    raw_patches = data.get("patches")
    if not isinstance(raw_patches, list):
        raise CorruptMemoryError("'patches' must be a list")
    patches: List[SemanticPatch] = []
    seen_ids: Dict[str, int] = {}
    for i, d in enumerate(raw_patches):
        try:
            if legacy and isinstance(d, dict):
                d = {k: d[k] for k in ("patch_id", "turn_index", "patch_type", "payload", "dependencies")
                     if k in d}
            p = SemanticPatch.from_dict(d)
        except (ValueError, TypeError, KeyError) as exc:
            if strict:
                raise CorruptMemoryError(f"patch #{i} is invalid: {exc}") from exc
            warnings.append(f"skipped invalid patch #{i}: {exc}")
            continue
        if p.patch_id in seen_ids:
            if strict:
                raise CorruptMemoryError(f"duplicate patch id {p.patch_id!r} (patches #{seen_ids[p.patch_id]} and #{i})")
            new_id = f"{p.patch_id}_dup{i}"
            warnings.append(f"renamed duplicate patch id {p.patch_id!r} to {new_id!r}")
            p.patch_id = new_id
        seen_ids[p.patch_id] = i
        patches.append(p)

    ids = set(seen_ids)
    for p in patches:
        dangling = [r for r in ([p.superseded_by] if p.superseded_by else []) if r not in ids]
        if dangling:
            warnings.append(f"patch {p.patch_id!r} refers to missing patch {dangling[0]!r}")
        if (p.status != "active" and not p.superseded_by and strict and not legacy
                and not (p.status == "cancelled" and p.meta.get("withdrawal"))):
            raise CorruptMemoryError(f"patch {p.patch_id!r} is {p.status} but has no superseded_by")

    if legacy:
        next_turn = _int(data.get("turn_index"), 0)
    else:
        next_turn = _int(data.get("next_turn"), 0)
    if patches:
        next_turn = max(next_turn, max(p.turn_index for p in patches) + 1)
    counters = data.get("counters") if isinstance(data.get("counters"), dict) else {}
    return LoadedState(
        patches=patches, next_turn=next_turn, budget=data.get("budget"),
        turn_history=_turn_records(data.get("turn_history"), strict and not legacy, "turn_history", warnings),
        failed_turns=_turn_records(data.get("failed_turns"), strict and not legacy, "failed_turns", warnings),
        counters={k: v for k, v in counters.items() if isinstance(v, (int, float)) and not isinstance(v, bool)},
        legacy=legacy, warnings=warnings,
    )


def reid_patches(patches: List[SemanticPatch], prefix: str) -> None:
    """Prefix every id (and every reference to it) so loaded patches cannot collide."""
    mapping = {p.patch_id: f"{prefix}{p.patch_id}" for p in patches}
    for p in patches:
        p.patch_id = mapping[p.patch_id]
        p.dependencies = [mapping.get(d, d) for d in p.dependencies]
        p.supersedes = [mapping.get(d, d) for d in p.supersedes]
        p.conflict_with = [mapping.get(d, d) for d in p.conflict_with]
        if p.superseded_by:
            p.superseded_by = mapping.get(p.superseded_by, p.superseded_by)
