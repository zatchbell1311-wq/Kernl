"""Split a plain-text transcript ("Name: text" lines) into turns.

Dialogues often come as plain text with any number of participants::

    Agent:  Hello, this is Marta from the Home Care Support Program.
    Caregiver:  Hi Marta, it's Julia, his daughter.
    Patient:  I'm fine, really.

:func:`parse_transcript` turns that into ``[(speaker, text), ...]`` for
:meth:`DSPMMemory.add_turns`.  Each speaker keeps their own name, so the memory
records who said what (``(Caregiver) ...``); nobody is forced into "user" or
"assistant".  Pass ``roles`` to rename speakers, e.g. ``{"Agent": "assistant"}``
when one participant is your assistant and should rank below the people it serves.
"""
from __future__ import annotations

import re
from typing import Dict, Iterable, List, Mapping, Optional, Tuple

# A speaker label: starts with a letter, at most 4 words / 40 characters, then a colon.
_LABEL = re.compile(r"^\s*([^\W\d_][\w .'()|&/-]{0,39}?)\s*:(?:\s+|$)(.*)$", re.UNICODE)
_MAX_LABEL_WORDS = 4


def _label_of(line: str, allowed: Optional[Dict[str, str]]) -> Optional[Tuple[str, str]]:
    m = _LABEL.match(line)
    if not m:
        return None
    label, rest = m.group(1).strip(), m.group(2)
    if len(label.split()) > _MAX_LABEL_WORDS:
        return None
    if allowed is not None:
        key = label.casefold()
        if key not in allowed:
            return None
        label = allowed[key]
    return label, rest


def parse_transcript(text: str, *, speakers: Optional[Iterable[str]] = None,
                     roles: Optional[Mapping[str, str]] = None) -> List[Tuple[str, str]]:
    """Split ``text`` into ``(speaker, text)`` turns.

    - A line ``Name: words`` starts a new turn by ``Name``.  Lines without a
      label continue the current turn (multi-line turns are kept together).
    - ``speakers``: the only labels to accept (case-insensitive).  Use it when the
      text contains other colons at the start of a line ("Note: ...").  Without it,
      any label of at most 4 words that starts with a letter counts.
    - ``roles``: rename speakers, e.g. ``{"Agent": "assistant"}`` (case-insensitive).
    - Text before the first label is returned as a turn by ``"user"``.

    Raises :class:`ValueError` if ``text`` holds no words at all.
    """
    allowed = None
    if speakers is not None:
        allowed = {s.strip().casefold(): s.strip() for s in speakers if s and s.strip()}
        if not allowed:
            raise ValueError("speakers must name at least one speaker")
    rename = {k.strip().casefold(): v for k, v in (roles or {}).items()}

    turns: List[Tuple[str, List[str]]] = []
    for line in str(text or "").splitlines():
        if not line.strip():
            if turns:
                turns[-1][1].append("")
            continue
        hit = _label_of(line, allowed)
        if hit is not None:
            turns.append((hit[0], [hit[1].strip()]))
        elif turns:
            turns[-1][1].append(line.strip())
        else:
            turns.append(("user", [line.strip()]))

    out: List[Tuple[str, str]] = []
    for speaker, parts in turns:
        body = "\n".join(parts).strip()
        body = re.sub(r"\n{3,}", "\n\n", body)
        if not body:
            continue
        out.append((rename.get(speaker.casefold(), speaker), body))
    if not out:
        raise ValueError("the transcript contains no turns")
    return out


def speakers_of(turns: Iterable[Tuple[str, str]]) -> List[str]:
    """Distinct speakers in order of first appearance."""
    seen: Dict[str, None] = {}
    for speaker, _ in turns:
        seen.setdefault(speaker, None)
    return list(seen)
