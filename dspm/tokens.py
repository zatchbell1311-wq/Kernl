"""Token counting.

Budget enforcement is exact *with respect to the counter in use*:

* If ``tiktoken`` is installed, DSPM uses the ``cl100k_base`` encoding.  It is
  loaded lazily on the first count, never at import time.  If loading fails
  (for example no network to fetch the encoding file), DSPM logs one message
  and falls back to the estimator below.
* Otherwise DSPM uses :func:`estimate_tokens`, a deterministic estimator that
  mirrors the cl100k pre-tokenizer and tends to over-count English text, which
  is the safe direction for budgets.
* Set ``DSPM_TOKENIZER=estimate`` to force the estimator, or pass your own
  ``token_counter`` (e.g. your model's tokenizer) to ``DSPMMemory``/``DSPMEngine``.

Groq/OpenRouter models (Llama, Qwen, ...) use their own tokenizers, so any
cl100k-style count is an approximation of what the provider bills.
"""
from __future__ import annotations

import logging
import math
import os
import re
import threading
from collections import OrderedDict
from typing import Callable, Optional

logger = logging.getLogger(__name__)

TokenCounter = Callable[[str], int]

_PIECE = re.compile(
    r"'(?:[sdmt]|ll|ve|re)"        # English contractions
    r"|[^\r\n\w]?[^\W\d_]+"        # optional leading space/punctuation + letters
    r"|\d{1,3}"                    # digit groups (cl100k splits numbers in 3s)
    r"|_+"                         # underscores
    r"| ?[^\s\w]+[\r\n]*"          # punctuation runs
    r"|\s*[\r\n]+"                 # newlines
    r"|\s+",                       # any other whitespace
    re.UNICODE,
)


def estimate_tokens(text: str) -> int:
    """Deterministic, dependency-free token estimate (cl100k-like, conservative)."""
    if not text:
        return 0
    n = 0
    for m in _PIECE.finditer(text):
        piece = m.group(0)
        core = piece.strip()
        if not core:                       # whitespace / newline piece
            n += 1
            continue
        if core[0].isdigit() or core[0] == "_":
            n += 1
            continue
        if core[0] == "'" and core[1:].lower() in ("s", "d", "m", "t", "ll", "ve", "re"):
            n += 1                                    # contraction
            continue
        i = 0
        while i < len(core) and not core[i].isalpha():
            i += 1
        letters = core[i:]
        if letters:
            lead_punct = 1 if i > 0 else 0
            non_ascii = sum(1 for ch in letters if ord(ch) > 127)
            if non_ascii:
                n += lead_punct + non_ascii + math.ceil((len(letters) - non_ascii) / 4)
            else:
                length = len(letters)
                n += lead_punct + (1 if length <= 8 else 1 + math.ceil((length - 8) / 4))
            continue
        n += max(1, math.ceil(len(core) / 2))         # punctuation run
    return n


def _load_tiktoken() -> Optional[TokenCounter]:
    if os.environ.get("DSPM_TOKENIZER", "").strip().lower() in ("estimate", "estimator", "heuristic", "off", "none"):
        return None
    try:
        import tiktoken  # type: ignore
        enc = tiktoken.get_encoding("cl100k_base")
        enc.encode("warm up")
    except Exception as exc:  # ImportError, network errors, corrupt cache ...
        if not isinstance(exc, ImportError):
            logger.warning("dspm: tiktoken unavailable (%s: %s); using the built-in token estimator",
                           type(exc).__name__, exc)
        return None

    def _count(text: str) -> int:
        return len(enc.encode(text, disallowed_special=()))

    _count.__name__ = "tiktoken_cl100k"
    return _count


_default_lock = threading.Lock()
_default_counter: Optional[TokenCounter] = None


def get_default_counter() -> TokenCounter:
    """The process-wide default counter (tiktoken if usable, else the estimator)."""
    global _default_counter
    if _default_counter is None:
        with _default_lock:
            if _default_counter is None:
                _default_counter = _load_tiktoken() or estimate_tokens
    return _default_counter


def set_default_counter(counter: Optional[TokenCounter]) -> None:
    """Override (or with ``None`` reset) the process-wide default counter."""
    global _default_counter
    with _default_lock:
        _default_counter = counter


def count_tokens(text: str) -> int:
    """Count tokens with the default counter."""
    return get_default_counter()(text or "")


class CachedCounter:
    """Wraps a counter with a bounded LRU cache (rendered lines repeat a lot)."""

    def __init__(self, counter: Optional[TokenCounter] = None, maxsize: int = 50_000):
        self._counter = counter
        self._cache: "OrderedDict[str, int]" = OrderedDict()
        self._maxsize = maxsize
        self._lock = threading.Lock()

    @property
    def counter(self) -> TokenCounter:
        return self._counter or get_default_counter()

    def __call__(self, text: str) -> int:
        text = text or ""
        with self._lock:
            hit = self._cache.get(text)
            if hit is not None:
                self._cache.move_to_end(text)
                return hit
        value = int(self.counter(text))
        if value < 0:
            raise ValueError("token counter returned a negative count")
        with self._lock:
            self._cache[text] = value
            if len(self._cache) > self._maxsize:
                self._cache.popitem(last=False)
        return value
