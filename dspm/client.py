"""Dependency-free client for OpenAI-compatible chat APIs.

Works with Groq, OpenRouter, OpenAI and local OpenAI-compatible servers
(vLLM, Ollama, LM Studio, ...) using only the Python standard library.

You can also hand DSPM an OpenAI/Groq SDK client (sync or async) or any
object with a ``.chat(messages=...)`` method; :func:`ensure_chat_client`
wraps it so it gets the same retry and error handling.

Error handling
--------------
Every provider failure is raised as a subclass of :class:`BackendError`:

* :class:`RateLimitError` (HTTP 429).  The wait the provider asks for
  (``retry-after`` header, Groq ``x-ratelimit-reset-*`` headers or a
  "try again in 7.5s" message) is honoured up to ``RetryPolicy.max_wait``.
  Daily quotas that cannot be waited out fail fast with ``daily=True``.
* :class:`TransientBackendError` - timeouts, connection errors, 5xx and
  malformed responses; retried with exponential backoff and jitter.
* :class:`FatalBackendError` - bad key, unknown model, invalid request,
  no credits; never retried.  Subclasses: :class:`ResponseFormatUnsupported`,
  :class:`RequestTooLargeError`.
* :class:`JSONGenerationError` - Groq rejected the model's JSON-mode output;
  carries ``failed_generation`` so the extractor can still use it.

API keys are only ever placed in the ``Authorization`` header.  They are
never logged, never included in exception messages and never shown by
``repr()``.
"""
from __future__ import annotations

import asyncio
import email.utils
import http.client
import inspect
import json
import logging
import os
import random
import re
import socket
import ssl
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Awaitable, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from ._version import __version__
from .errors import (BackendError, FatalBackendError, JSONGenerationError, RateLimitError,
                     RequestTooLargeError, ResponseFormatUnsupported, TransientBackendError)

logger = logging.getLogger(__name__)

USER_AGENT = f"dspm-memory/{__version__} (python-urllib)"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
# GROQ_API_KEY, GROQ_API_KEY_2 ... GROQ_API_KEY_10: used in rotation when one is rate limited
GROQ_KEY_ENVS = ("GROQ_API_KEY",) + tuple(f"GROQ_API_KEY_{i}" for i in range(2, 11))
OPENAI_BASE_URL = "https://api.openai.com/v1"

PROVIDERS: Dict[str, Dict[str, Any]] = {
    "groq": {
        "base_url": GROQ_BASE_URL,
        "key_envs": GROQ_KEY_ENVS,
        "model_env": "GROQ_MODEL",
        "preferred": ("llama-3.3-70b-versatile", "openai/gpt-oss-120b", "qwen/qwen3-32b",
                      "meta-llama/llama-4-maverick-17b-128e-instruct", "openai/gpt-oss-20b",
                      "llama-3.1-8b-instant"),
        "score_fallback": True,
        "headers": {},
    },
    "openrouter": {
        "base_url": OPENROUTER_BASE_URL,
        "key_envs": ("OPENROUTER_API_KEY",),
        "model_env": "OPENROUTER_MODEL",
        "preferred": ("openai/gpt-4o-mini", "google/gemini-2.0-flash-001",
                      "meta-llama/llama-3.3-70b-instruct", "openai/gpt-4.1-mini"),
        "score_fallback": False,      # huge catalogue with paid models: never guess
        "headers": {"X-Title": "dspm-memory"},
    },
    "openai": {
        "base_url": OPENAI_BASE_URL,
        "key_envs": ("OPENAI_API_KEY",),
        "model_env": "OPENAI_MODEL",
        "preferred": ("gpt-4o-mini", "gpt-4.1-mini", "gpt-4.1-nano"),
        "score_fallback": False,
        "headers": {},
    },
}
AUTO_PROVIDER_ORDER = ("openrouter", "groq", "openai")   # same priority as dspm <= 0.6

_CHAT_EXCLUDES = ("whisper", "tts", "guard", "embed", "moderation", "safety", "playai", "orpheus",
                  "rerank", "flux", "stable-diffusion", "diffusion", "sora", "dall-e", "image",
                  "transcribe", "speech", "audio", "compound", "prompt-guard")


def _looks_like_chat(model_id: str) -> bool:
    m = model_id.lower()
    return not any(x in m for x in _CHAT_EXCLUDES)


def _chat_score(model_id: str) -> int:
    m = model_id.lower()
    s = 0
    for tag, pts in (("405b", 40), ("120b", 30), ("70b", 30), ("90b", 30), ("32b", 20),
                     ("versatile", 15), ("instruct", 10), ("latest", 5)):
        if tag in m:
            s += pts
    for tag in ("1b", "3b", "4b", "8b", "9b", "mini", "small", "tiny", "instant"):
        if tag in m:
            s -= 15
    return s


# --------------------------------------------------------------------------- results
@dataclass
class ChatResult:
    """One chat completion."""

    content: str
    usage: Dict[str, int] = field(default_factory=dict)
    model: str = ""
    finish_reason: Optional[str] = None
    reasoning: str = ""

    def to_openai_like(self) -> Any:
        """An object shaped like an OpenAI ``ChatCompletion`` (for dspm <= 0.6 callers)."""
        message = SimpleNamespace(content=self.content, role="assistant", reasoning=self.reasoning)
        choice = SimpleNamespace(index=0, message=message, finish_reason=self.finish_reason)
        usage = SimpleNamespace(**{k: int(self.usage.get(k, 0)) for k in
                                   ("prompt_tokens", "completion_tokens", "total_tokens")})
        return SimpleNamespace(choices=[choice], usage=usage, model=self.model)


# --------------------------------------------------------------------------- errors
_DURATION_RE = re.compile(
    r"(?:(\d+(?:\.\d+)?)h)?(?:(\d+(?:\.\d+)?)m(?!s))?(?:(\d+(?:\.\d+)?)s)?(?:(\d+(?:\.\d+)?)ms)?")
_TRY_AGAIN_RE = re.compile(r"try again in\s+((?:\d+(?:\.\d+)?(?:ms|h|m|s))+)", re.IGNORECASE)
_DAILY_RE = re.compile(r"per[\s-]day|\bdaily\b|\bTPD\b|\bRPD\b|per-day", re.IGNORECASE)
_ORG_RE = re.compile(r"\borg[_-][A-Za-z0-9]{6,}")
_KEYLIKE_RE = re.compile(r"\b(?:gsk_|sk-or-v1-|sk-proj-|sk-)[A-Za-z0-9_\-]{8,}")


def parse_duration(text: Any) -> Optional[float]:
    """``"7.5"`` / ``"9.28s"`` / ``"13m31.2s"`` / ``"250ms"`` / ``"1h2m"`` -> seconds."""
    if text is None:
        return None
    s = str(text).strip().lower()
    if not s:
        return None
    try:
        return max(0.0, float(s))
    except ValueError:
        pass
    m = _DURATION_RE.fullmatch(s)
    if not m or not any(m.groups()):
        return None
    h, mnt, sec, ms = (float(g) if g else 0.0 for g in m.groups())
    return h * 3600 + mnt * 60 + sec + ms / 1000.0


def _retry_after(headers: Mapping[str, str], message: str) -> Optional[float]:
    h = {str(k).lower(): str(v) for k, v in (headers or {}).items()}
    if "retry-after-ms" in h:
        try:
            return max(0.0, float(h["retry-after-ms"]) / 1000.0)
        except ValueError:
            pass
    if "retry-after" in h:
        value = parse_duration(h["retry-after"])
        if value is not None:
            return value
        try:
            when = email.utils.parsedate_to_datetime(h["retry-after"])
            return max(0.0, when.timestamp() - time.time())
        except (TypeError, ValueError, IndexError, OverflowError):
            pass
    m = _TRY_AGAIN_RE.search(message or "")
    if m:
        value = parse_duration(m.group(1))
        if value is not None:
            return value
    low = (message or "").lower()
    resets = []
    for name, applies in (("x-ratelimit-reset-tokens", "token" in low),
                          ("x-ratelimit-reset-requests", "request" in low)):
        if name in h and applies:
            value = parse_duration(h[name])
            if value is not None:
                resets.append(value)
    if resets:
        return max(resets)
    if "x-ratelimit-reset" in h:                       # OpenRouter: epoch milliseconds
        try:
            raw = float(h["x-ratelimit-reset"])
        except ValueError:
            raw = None
        if raw is not None:
            if raw > 1e12:
                return max(0.0, raw / 1000.0 - time.time())
            if raw > 1e9:
                return max(0.0, raw - time.time())
            return max(0.0, raw)
    return None


def clean_provider_message(message: Any, limit: int = 600) -> str:
    """Single-line provider message with org ids and anything key-like redacted."""
    text = " ".join(str(message or "").split())
    text = _KEYLIKE_RE.sub("[redacted-key]", text)
    text = _ORG_RE.sub("org_[redacted]", text)
    if len(text) > limit:
        text = text[: limit - 1] + "…"
    return text


def _mentions_response_format(low: str) -> bool:
    return any(s in low for s in ("response_format", "response format", "json mode", "json_object",
                                  "json_schema is not supported"))


def _too_large(low: str) -> bool:
    return any(s in low for s in ("context length", "context_length", "maximum context",
                                  "too many tokens", "reduce the length", "request too large",
                                  "prompt is too long", "reduce your message size",
                                  "maximum input length"))


def classify_http_error(status: int, message: str = "", headers: Optional[Mapping[str, str]] = None,
                        code: Any = None, failed_generation: Optional[str] = None) -> BackendError:
    """Map an HTTP status + provider message to the right :class:`BackendError`."""
    msg = clean_provider_message(message) or f"HTTP {status}"
    low = msg.lower()
    code_s = str(code or "").lower()
    if failed_generation is not None or code_s == "json_validate_failed":
        return JSONGenerationError(f"model output failed JSON validation (HTTP {status}): {msg}",
                                   status, msg, failed_generation=failed_generation or "")
    if status == 429:
        if code_s == "insufficient_quota" or "exceeded your current quota" in low:
            return FatalBackendError(f"quota exhausted (HTTP 429): {msg}", status, msg)
        return RateLimitError(f"rate limited (HTTP 429): {msg}", status, msg,
                              retry_after=_retry_after(headers or {}, msg),
                              daily=bool(_DAILY_RE.search(msg)))
    if status in (400, 404, 422) and _mentions_response_format(low):
        return ResponseFormatUnsupported(f"JSON mode not supported here (HTTP {status}): {msg}",
                                         status, msg)
    if status == 413 or (status in (400, 422) and _too_large(low)):
        return RequestTooLargeError(f"request too large (HTTP {status}): {msg}", status, msg)
    if status == 401:
        return FatalBackendError(f"authentication failed (HTTP 401) - check the API key: {msg}",
                                 status, msg)
    if status == 402:
        return FatalBackendError(f"payment required / out of credits (HTTP 402): {msg}", status, msg)
    if status == 403:
        hint = ""
        if "<html" in low or "cloudflare" in low or "error code: 1010" in low:
            hint = (" (the request was blocked before reaching the API; if this persists, pass an "
                    "openai SDK client to DSPM instead of the built-in client)")
        return FatalBackendError(f"forbidden (HTTP 403){hint}: {msg}", status, msg)
    if status == 404:
        return FatalBackendError(f"not found (HTTP 404) - check the model name and base_url: {msg}",
                                 status, msg)
    if status in (408, 409, 425) or status >= 500:
        return TransientBackendError(f"provider error (HTTP {status}): {msg}", status, msg)
    if 400 <= status < 500:
        return FatalBackendError(f"request rejected (HTTP {status}): {msg}", status, msg)
    return TransientBackendError(f"unexpected HTTP {status}: {msg}", status, msg)


def _error_fields(err: Any) -> Tuple[str, Any, Optional[str], Dict[str, str]]:
    """(message, code, failed_generation, extra headers) from an ``error`` object."""
    if isinstance(err, str):
        return err, None, None, {}
    if not isinstance(err, dict):
        return str(err), None, None, {}
    message = str(err.get("message") or err.get("error") or "")
    code = err.get("code") if err.get("code") is not None else err.get("type")
    failed = err.get("failed_generation")
    meta = err.get("metadata") if isinstance(err.get("metadata"), dict) else {}
    raw = meta.get("raw")
    if raw:
        message = f"{message} (upstream: {str(raw)[:300]})" if message else str(raw)[:300]
    if meta.get("provider_name"):
        message = f"{message} [provider: {meta['provider_name']}]"
    extra_headers = meta.get("headers") if isinstance(meta.get("headers"), dict) else {}
    return message, code, (str(failed) if failed is not None else None), extra_headers


def _parse_error_body(raw: bytes) -> Tuple[str, Any, Optional[str], Dict[str, str]]:
    text = raw.decode("utf-8", "replace") if raw else ""
    try:
        data = json.loads(text)
    except ValueError:
        snippet = " ".join(text.split())[:300]
        if snippet.lower().startswith("<!doctype") or snippet.lower().startswith("<html"):
            snippet = "non-JSON (HTML) response: " + snippet[:160]
        return snippet, None, None, {}
    if isinstance(data, dict):
        if data.get("error") is not None:
            return _error_fields(data["error"])
        if data.get("message"):
            return str(data["message"]), data.get("code"), None, {}
    return text[:300], None, None, {}


# --------------------------------------------------------------------------- retry policy
@dataclass
class RetryPolicy:
    """When and how long to wait before retrying a failed call.

    * rate limits: wait exactly what the provider asks (plus a small pad), as long
      as that is at most ``max_wait`` seconds; without a hint, back off exponentially;
      a daily quota without a short hint fails immediately.  Waits the provider gave a
      reset time for do not use up ``max_attempts``: a per-minute token limit can need
      many short waits.  Instead one call waits at most ``max_rate_limit_wait`` seconds
      in total for them.
    * transient errors (timeouts, 5xx, malformed responses): exponential backoff
      ``base_delay * 2**(n-1)`` capped at ``max_delay``, with +-``jitter``.
    * fatal errors: never retried.
    """

    max_attempts: int = 6
    base_delay: float = 1.0
    max_delay: float = 60.0
    max_wait: float = 120.0
    max_rate_limit_wait: float = 900.0
    jitter: float = 0.2
    sleep: Callable[[float], None] = time.sleep
    async_sleep: Callable[[float], Awaitable[None]] = asyncio.sleep
    rng: random.Random = field(default_factory=random.Random)

    def delay(self, attempt: int, exc: BaseException, waited: float = 0.0) -> Optional[float]:
        """Seconds to wait after failed attempt number ``attempt`` (1-based), or ``None`` to give up.

        ``waited``: seconds this call already spent on rate limits with a reset time."""
        if _hinted_rate_limit(exc):
            if exc.retry_after > self.max_wait:          # type: ignore[union-attr]
                return None
            d = exc.retry_after + self.rng.uniform(0.1, 0.5)   # type: ignore[union-attr]
            return d if waited + d <= self.max_rate_limit_wait else None
        if attempt >= self.max_attempts:
            return None
        if isinstance(exc, RateLimitError):
            if exc.daily:
                return None
            return self._backoff(attempt, floor=2.0)
        if isinstance(exc, TransientBackendError):
            return self._backoff(attempt)
        return None

    def _backoff(self, attempt: int, floor: float = 0.0) -> float:
        d = max(floor, min(self.max_delay, self.base_delay * (2 ** (attempt - 1))))
        return max(0.0, d * (1.0 + self.rng.uniform(-self.jitter, self.jitter)))


def _log_retry(attempt: int, exc: BaseException, delay: float, what: str) -> None:
    logger.warning("dspm: %s failed (attempt %d: %s); retrying in %.1fs", what, attempt,
                   type(exc).__name__, delay)


def _hinted_rate_limit(exc: BaseException) -> bool:
    return isinstance(exc, RateLimitError) and exc.retry_after is not None


def call_with_retries(fn: Callable[[], Any], policy: RetryPolicy, *,
                      on_retry: Optional[Callable[[int, BaseException, float], None]] = None,
                      what: str = "LLM call") -> Any:
    attempt, tries, waited = 1, 1, 0.0
    while True:
        try:
            return fn()
        except BackendError as exc:
            delay = policy.delay(attempt, exc, waited)
            if delay is None:
                raise
            if on_retry:
                on_retry(tries, exc, delay)
            _log_retry(tries, exc, delay, what)
            policy.sleep(delay)
            tries += 1
            if _hinted_rate_limit(exc):
                waited += delay
            else:
                attempt += 1


async def acall_with_retries(fn: Callable[[], Awaitable[Any]], policy: RetryPolicy, *,
                             on_retry: Optional[Callable[[int, BaseException, float], None]] = None,
                             what: str = "LLM call") -> Any:
    attempt, tries, waited = 1, 1, 0.0
    while True:
        try:
            return await fn()
        except BackendError as exc:
            delay = policy.delay(attempt, exc, waited)
            if delay is None:
                raise
            if on_retry:
                on_retry(tries, exc, delay)
            _log_retry(tries, exc, delay, what)
            await policy.async_sleep(delay)
            tries += 1
            if _hinted_rate_limit(exc):
                waited += delay
            else:
                attempt += 1


# --------------------------------------------------------------------------- helpers
def _get(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _content_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, (list, tuple)):
        parts = []
        for part in content:
            text = _get(part, "text")
            if text is None and isinstance(part, str):
                text = part
            if text:
                parts.append(str(text))
        return "".join(parts)
    text = _get(content, "text")
    return str(text) if text is not None else str(content)


def _usage_dict(usage: Any) -> Dict[str, int]:
    if usage is None:
        return {}
    out = {}
    for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
        v = _get(usage, k)
        try:
            out[k] = int(v or 0)
        except (TypeError, ValueError):
            out[k] = 0
    if not out.get("total_tokens"):
        out["total_tokens"] = out.get("prompt_tokens", 0) + out.get("completion_tokens", 0)
    return out


def response_to_result(resp: Any, default_model: str = "") -> ChatResult:
    """Convert an OpenAI-style response object/dict (or a plain string) to :class:`ChatResult`."""
    if isinstance(resp, ChatResult):
        return resp
    if isinstance(resp, str):
        return ChatResult(content=resp, model=default_model)
    if isinstance(resp, Mapping) and resp.get("error"):
        msg, code, failed, hdrs = _error_fields(resp["error"])
        status = code if isinstance(code, int) and 400 <= code < 600 else 502
        raise classify_http_error(status, msg, hdrs, code=code, failed_generation=failed)
    choices = _get(resp, "choices")
    if not choices:
        raise TransientBackendError("provider response contains no choices")
    choice = choices[0]
    if _get(choice, "error"):
        msg, code, failed, hdrs = _error_fields(_get(choice, "error"))
        status = code if isinstance(code, int) and 400 <= code < 600 else 502
        raise classify_http_error(status, msg, hdrs, code=code, failed_generation=failed)
    message = _get(choice, "message") or {}
    return ChatResult(
        content=_content_text(_get(message, "content")),
        usage=_usage_dict(_get(resp, "usage")),
        model=str(_get(resp, "model") or default_model or ""),
        finish_reason=_get(choice, "finish_reason"),
        reasoning=_content_text(_get(message, "reasoning") or _get(message, "reasoning_content")),
    )


class _Stats:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._d = {"calls": 0, "errors": 0, "retries": 0, "rate_limited": 0,
                   "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

    def add(self, **kw: int) -> None:
        with self._lock:
            for k, v in kw.items():
                self._d[k] = self._d.get(k, 0) + int(v)

    def snapshot(self) -> Dict[str, int]:
        with self._lock:
            return dict(self._d)

    def on_retry(self, attempt: int, exc: BaseException, delay: float) -> None:
        self.add(retries=1, rate_limited=int(isinstance(exc, RateLimitError)))

    def on_result(self, res: ChatResult) -> None:
        self.add(calls=1, prompt_tokens=res.usage.get("prompt_tokens", 0),
                 completion_tokens=res.usage.get("completion_tokens", 0),
                 total_tokens=res.usage.get("total_tokens", 0))


class _BackgroundLoop:
    """One shared event loop thread used to run async clients from synchronous code."""

    _lock = threading.Lock()
    _instance: Optional["_BackgroundLoop"] = None

    def __init__(self) -> None:
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self.loop.run_forever, name="dspm-async-bridge",
                                       daemon=True)
        self.thread.start()

    @classmethod
    def run(cls, coro: Awaitable[Any]) -> Any:
        with cls._lock:
            if cls._instance is None or not cls._instance.thread.is_alive():
                cls._instance = cls()
            loop = cls._instance.loop
        return asyncio.run_coroutine_threadsafe(coro, loop).result()  # type: ignore[arg-type]


def map_sdk_exception(exc: BaseException) -> Optional[BackendError]:
    """Translate an exception from the openai/groq SDKs (or similar) into a :class:`BackendError`."""
    if isinstance(exc, BackendError):
        return exc
    status = getattr(exc, "status_code", None)
    response = getattr(exc, "response", None)
    if status is None and response is not None:
        status = getattr(response, "status_code", None)
    headers: Dict[str, str] = {}
    if response is not None:
        try:
            headers = {str(k): str(v) for k, v in dict(getattr(response, "headers", {}) or {}).items()}
        except Exception:
            headers = {}
    message, code, failed = "", None, None
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        err = body.get("error", body)
        if isinstance(err, dict):
            message, code, failed, extra = _error_fields(err)
            headers = {**extra, **headers}
    if not message:
        message = str(getattr(exc, "message", "") or exc)
    if isinstance(status, int):
        return classify_http_error(status, message, headers, code=code, failed_generation=failed)
    name = type(exc).__name__.lower()
    if "timeout" in name or isinstance(exc, (TimeoutError, socket.timeout)):
        return TransientBackendError(f"request timed out: {clean_provider_message(message)}")
    if "connection" in name or isinstance(exc, (ConnectionError, OSError)):
        return TransientBackendError(f"connection error: {clean_provider_message(message)}")
    return None


# --------------------------------------------------------------------------- clients
KEY_REST_MIN = 1.0          # shortest rest for a rate-limited key (guards against "retry after 0s")
KEY_REST_DEFAULT = 10.0     # rest for a rate-limited key when the provider gives no hint
KEY_REST_DAILY = 3600.0     # rest for a key out of its daily quota when the provider gives no hint


class OpenAICompatClient:
    """Minimal, dependency-free client for ``POST {base_url}/chat/completions``.

    Thread-safe.  ``acomplete`` runs each HTTP attempt in a worker thread and
    waits between attempts with ``asyncio.sleep`` (so waits never block the loop).
    With several API keys, a rate-limited key rests until the provider says it resets and
    the call moves on to the next key at once; resting keys are skipped.  When every key
    is resting, the :class:`RateLimitError` carries the shortest remaining rest as
    ``retry_after``, so the retry policy waits only until the first key is usable again.
    """

    def __init__(self, model: str, api_key: Optional[str] = None, base_url: str = OPENAI_BASE_URL,
                 *, provider: str = "custom", api_keys: Optional[Sequence[str]] = None,
                 timeout: float = 60.0, retry: Optional[RetryPolicy] = None,
                 extra_headers: Optional[Mapping[str, str]] = None,
                 extra_body: Optional[Mapping[str, Any]] = None,
                 opener: Optional[urllib.request.OpenerDirector] = None):
        if not model:
            raise ValueError("model is required")
        keys = [k.strip() for k in (api_keys or ([api_key] if api_key else [])) if k and k.strip()]
        self._keys: List[str] = list(dict.fromkeys(keys))
        self._key_index = 0
        self._rest_until: Dict[int, float] = {}     # key index -> clock time when usable again
        self._rest_daily: Dict[int, bool] = {}
        self._clock: Callable[[], float] = time.monotonic
        self.model = model
        self.provider = provider
        self.base_url = base_url.rstrip("/")
        self.timeout = float(timeout)
        self.retry = retry or RetryPolicy()
        self.extra_headers = dict(extra_headers or {})
        self.extra_body = dict(extra_body or {})
        self.supports_json_mode: Optional[bool] = None      # learned at runtime
        self._use_max_completion_tokens = False
        self._drop_temperature = False
        self._opener = opener or urllib.request.build_opener()
        self._lock = threading.Lock()
        self._stats = _Stats()

    def __repr__(self) -> str:
        return (f"OpenAICompatClient(provider={self.provider!r}, model={self.model!r}, "
                f"base_url={self.base_url!r}, api_keys={len(self._keys)})")

    @property
    def key_count(self) -> int:
        """How many API keys this client rotates through (the keys themselves are never exposed)."""
        return len(self._keys)

    # -- stats -------------------------------------------------------------
    @property
    def stats(self) -> Dict[str, int]:
        return self._stats.snapshot()

    @property
    def n_calls(self) -> int:
        return self._stats.snapshot()["calls"]

    # -- HTTP --------------------------------------------------------------
    def _current_key(self) -> Tuple[int, Optional[str]]:
        with self._lock:
            if not self._keys:
                return 0, None
            return self._key_index, self._keys[self._key_index]

    def _rotate_from(self, index: int) -> None:
        with self._lock:
            if self._keys and self._key_index == index:
                self._key_index = (index + 1) % len(self._keys)

    def _rest(self, index: int, exc: RateLimitError) -> None:
        """Mark key ``index`` unusable until the provider's reset time, then move past it."""
        if exc.retry_after is not None:
            wait = exc.retry_after
        else:
            wait = KEY_REST_DAILY if exc.daily else KEY_REST_DEFAULT
        with self._lock:
            until = self._clock() + max(KEY_REST_MIN, wait)
            self._rest_until[index] = max(self._rest_until.get(index, 0.0), until)
            self._rest_daily[index] = bool(exc.daily)
            if self._key_index == index:
                self._key_index = (index + 1) % len(self._keys)

    def _usable_key(self) -> Optional[int]:
        """Index of the first key, from the current one on, that is not resting (``None`` if all are)."""
        with self._lock:
            now = self._clock()
            n = len(self._keys)
            for step in range(n):
                i = (self._key_index + step) % n
                if self._rest_until.get(i, 0.0) <= now:
                    self._key_index = i
                    return i
            return None

    def _request(self, method: str, path: str, payload: Optional[dict], key: Optional[str]) -> bytes:
        url = self.base_url + path
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
        headers = {"Accept": "application/json", "User-Agent": USER_AGENT}
        if data is not None:
            headers["Content-Type"] = "application/json"
        if key:
            headers["Authorization"] = "Bearer " + key
        headers.update(self.extra_headers)
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        host = urllib.parse.urlsplit(url).netloc
        try:
            with self._opener.open(req, timeout=self.timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            try:
                raw = exc.read() or b""
            except Exception:
                raw = b""
            hdrs = {str(k): str(v) for k, v in (exc.headers.items() if exc.headers else [])}
            msg, code, failed, extra = _parse_error_body(raw)
            raise classify_http_error(exc.code, msg, {**extra, **hdrs}, code=code,
                                      failed_generation=failed) from None
        except urllib.error.URLError as exc:
            reason = exc.reason
            if isinstance(reason, ssl.SSLCertVerificationError):
                raise FatalBackendError(f"TLS certificate verification failed for {host}: {reason}. "
                                        "A proxy or antivirus may be intercepting HTTPS.") from None
            if isinstance(reason, (socket.timeout, TimeoutError)):
                raise TransientBackendError(f"request to {host} timed out after {self.timeout:g}s") from None
            raise TransientBackendError(f"connection to {host} failed: {reason}") from None
        except (socket.timeout, TimeoutError):
            raise TransientBackendError(f"request to {host} timed out after {self.timeout:g}s") from None
        except ssl.SSLCertVerificationError as exc:
            raise FatalBackendError(f"TLS certificate verification failed for {host}: {exc}") from None
        except (http.client.HTTPException, ConnectionError, ssl.SSLError, OSError) as exc:
            raise TransientBackendError(f"network error talking to {host}: {type(exc).__name__}: {exc}") from None

    def _attempt(self, payload: dict) -> ChatResult:
        """One HTTP attempt.  With several keys, each usable key is tried once (see the class doc)."""
        if len(self._keys) <= 1:
            _, key = self._current_key()
            return self._parse_chat(self._request("POST", "/chat/completions", payload, key))
        last: Optional[RateLimitError] = None
        for _ in range(len(self._keys)):
            index = self._usable_key()
            if index is None:
                break
            try:
                body = self._request("POST", "/chat/completions", payload, self._keys[index])
            except RateLimitError as exc:
                logger.info("dspm: key #%d rate limited; switching to the next key", index + 1)
                self._rest(index, exc)
                last = exc
                continue
            return self._parse_chat(body)
        with self._lock:
            now = self._clock()
            ends = [self._rest_until.get(i, 0.0) for i in range(len(self._keys))]
            wait = max(0.0, min(ends) - now)
            daily = all(self._rest_daily.get(i, False) for i in range(len(self._keys)))
        detail = last.provider_message if last is not None else ""
        raise RateLimitError(f"all {len(self._keys)} API keys are rate limited; the first is usable again "
                             f"in {wait:.0f}s" + (f": {detail}" if detail else ""), 429, detail,
                             retry_after=wait, daily=daily)

    def _parse_chat(self, body: bytes) -> ChatResult:
        try:
            data = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            snippet = " ".join(body[:200].decode("utf-8", "replace").split())
            raise TransientBackendError(f"provider returned a non-JSON body: {snippet!r}") from None
        if not isinstance(data, dict):
            raise TransientBackendError("provider returned an unexpected JSON shape")
        return response_to_result(data, self.model)

    # -- payload -----------------------------------------------------------
    def _payload(self, messages: List[dict], temperature: Optional[float], max_tokens: Optional[int],
                 json_mode: bool, extra: Dict[str, Any]) -> dict:
        payload: Dict[str, Any] = {"model": self.model, "messages": messages}
        if temperature is not None and not self._drop_temperature:
            payload["temperature"] = temperature
        if max_tokens:
            payload["max_completion_tokens" if self._use_max_completion_tokens else "max_tokens"] = int(max_tokens)
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        payload.update(self.extra_body)
        payload.update(extra)
        return payload

    def _adapt(self, exc: BackendError) -> bool:
        """Adjust parameters some models reject (returns True if a retry makes sense)."""
        if not isinstance(exc, FatalBackendError) or isinstance(exc, ResponseFormatUnsupported):
            return False
        if exc.status_code not in (400, 422):
            return False
        low = (exc.provider_message or str(exc)).lower()
        if ("max_tokens" in low and "max_completion_tokens" in low
                and not self._use_max_completion_tokens):
            self._use_max_completion_tokens = True
            return True
        if ("temperature" in low and any(s in low for s in ("unsupported", "not support", "does not support"))
                and not self._drop_temperature):
            self._drop_temperature = True
            return True
        return False

    # -- public API ---------------------------------------------------------
    def complete(self, messages: List[dict], *, temperature: Optional[float] = 0.0,
                 max_tokens: Optional[int] = 1024, json_mode: bool = False, **extra: Any) -> ChatResult:
        for _ in range(3):
            payload = self._payload(messages, temperature, max_tokens, json_mode, extra)
            try:
                result = call_with_retries(lambda: self._attempt(payload), self.retry,
                                           on_retry=self._stats.on_retry,
                                           what=f"{self.provider} chat call")
            except BackendError as exc:
                if self._adapt(exc):
                    continue
                self._stats.add(errors=1)
                raise
            self._stats.on_result(result)
            if json_mode:
                self.supports_json_mode = True
            return result
        raise FatalBackendError("request rejected after parameter adjustments")

    async def acomplete(self, messages: List[dict], *, temperature: Optional[float] = 0.0,
                        max_tokens: Optional[int] = 1024, json_mode: bool = False,
                        **extra: Any) -> ChatResult:
        for _ in range(3):
            payload = self._payload(messages, temperature, max_tokens, json_mode, extra)
            try:
                result = await acall_with_retries(
                    lambda: asyncio.to_thread(self._attempt, payload), self.retry,
                    on_retry=self._stats.on_retry, what=f"{self.provider} chat call")
            except BackendError as exc:
                if self._adapt(exc):
                    continue
                self._stats.add(errors=1)
                raise
            self._stats.on_result(result)
            if json_mode:
                self.supports_json_mode = True
            return result
        raise FatalBackendError("request rejected after parameter adjustments")

    def list_models(self) -> List[str]:
        """Model ids from ``GET {base_url}/models``."""
        def attempt() -> bytes:
            return self._request("GET", "/models", None, self._current_key()[1])
        policy = RetryPolicy(max_attempts=3, sleep=self.retry.sleep, async_sleep=self.retry.async_sleep,
                             max_wait=min(self.retry.max_wait, 30.0))
        body = call_with_retries(attempt, policy, what=f"{self.provider} model list")
        try:
            data = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            raise TransientBackendError("model list is not valid JSON") from None
        items = data.get("data") if isinstance(data, dict) else data
        if not isinstance(items, list):
            return []
        return [str(m["id"]) for m in items if isinstance(m, dict) and m.get("id")]

    def chat(self, max_retries: Optional[int] = None, **kwargs: Any) -> Any:
        """dspm <= 0.6 interface: returns an OpenAI-like response object."""
        messages = kwargs.pop("messages")
        kwargs.pop("model", None)
        temperature = kwargs.pop("temperature", 0.0)
        max_tokens = kwargs.pop("max_tokens", None) or kwargs.pop("max_completion_tokens", None) or 1024
        rf = kwargs.pop("response_format", None)
        json_mode = isinstance(rf, Mapping) and rf.get("type") == "json_object"
        return self.complete(messages, temperature=temperature, max_tokens=max_tokens,
                             json_mode=json_mode, **kwargs).to_openai_like()

    def ping(self) -> str:
        """Tiny completion to verify key + model (costs a handful of tokens)."""
        return self.complete([{"role": "user", "content": "Reply with the single word: OK"}],
                             max_tokens=16).content.strip()


LLMClient = OpenAICompatClient      # dspm <= 0.6 name


class SDKChatClient:
    """Adapter for OpenAI-SDK-style clients (``client.chat.completions.create``), sync or async.

    Works with ``openai.OpenAI``/``AsyncOpenAI`` (any base_url, e.g. Groq/OpenRouter),
    ``groq.Groq``/``AsyncGroq`` and look-alikes.  SDK exceptions are mapped to
    :class:`BackendError` subclasses and retried with :class:`RetryPolicy`.
    """

    def __init__(self, sdk_client: Any, model: str, *, retry: Optional[RetryPolicy] = None,
                 provider: str = "sdk"):
        if not model:
            raise ValueError("model is required for an SDK client")
        self._sdk = sdk_client
        self.model = model
        self.provider = provider
        self.retry = retry or RetryPolicy()
        self.supports_json_mode: Optional[bool] = None
        create = sdk_client.chat.completions.create
        self.is_async = inspect.iscoroutinefunction(create) or inspect.iscoroutinefunction(
            getattr(create, "__func__", None))
        self._stats = _Stats()

    def __repr__(self) -> str:
        return f"SDKChatClient({type(self._sdk).__name__}, model={self.model!r}, async={self.is_async})"

    @property
    def stats(self) -> Dict[str, int]:
        return self._stats.snapshot()

    @property
    def n_calls(self) -> int:
        return self._stats.snapshot()["calls"]

    def _kwargs(self, messages: List[dict], temperature: Optional[float], max_tokens: Optional[int],
                json_mode: bool, extra: Dict[str, Any]) -> Dict[str, Any]:
        kw: Dict[str, Any] = {"model": self.model, "messages": messages}
        if temperature is not None:
            kw["temperature"] = temperature
        if max_tokens:
            kw["max_tokens"] = int(max_tokens)
        if json_mode:
            kw["response_format"] = {"type": "json_object"}
        kw.update(extra)
        return kw

    def _call_sync(self, kw: Dict[str, Any]) -> ChatResult:
        try:
            resp = self._sdk.chat.completions.create(**kw)
            if inspect.isawaitable(resp):
                resp = _BackgroundLoop.run(resp)
        except BackendError:
            raise
        except Exception as exc:
            mapped = map_sdk_exception(exc)
            if mapped is None:
                raise
            raise mapped from exc
        return response_to_result(resp, self.model)

    async def _call_async(self, kw: Dict[str, Any]) -> ChatResult:
        try:
            if self.is_async:
                resp = await self._sdk.chat.completions.create(**kw)
            else:
                resp = await asyncio.to_thread(lambda: self._sdk.chat.completions.create(**kw))
            if inspect.isawaitable(resp):
                resp = await resp
        except BackendError:
            raise
        except Exception as exc:
            mapped = map_sdk_exception(exc)
            if mapped is None:
                raise
            raise mapped from exc
        return response_to_result(resp, self.model)

    def complete(self, messages: List[dict], *, temperature: Optional[float] = 0.0,
                 max_tokens: Optional[int] = 1024, json_mode: bool = False, **extra: Any) -> ChatResult:
        kw = self._kwargs(messages, temperature, max_tokens, json_mode, extra)
        try:
            result = call_with_retries(lambda: self._call_sync(kw), self.retry,
                                       on_retry=self._stats.on_retry, what="SDK chat call")
        except BackendError:
            self._stats.add(errors=1)
            raise
        self._stats.on_result(result)
        return result

    async def acomplete(self, messages: List[dict], *, temperature: Optional[float] = 0.0,
                        max_tokens: Optional[int] = 1024, json_mode: bool = False,
                        **extra: Any) -> ChatResult:
        kw = self._kwargs(messages, temperature, max_tokens, json_mode, extra)
        try:
            result = await acall_with_retries(lambda: self._call_async(kw), self.retry,
                                              on_retry=self._stats.on_retry, what="SDK chat call")
        except BackendError:
            self._stats.add(errors=1)
            raise
        self._stats.on_result(result)
        return result


class FunctionChatAdapter:
    """Adapter for a ``chat(messages=..., ...)`` method or a plain callable.

    The callable may return a string, an OpenAI-like response (object or dict)
    or an awaitable of either.  JSON mode is not requested through this adapter.
    """

    def __init__(self, fn: Callable[..., Any], model: str = "", *, retry: Optional[RetryPolicy] = None):
        self._fn = fn
        self.model = model or str(getattr(getattr(fn, "__self__", None), "model", "") or "")
        self.provider = "function"
        self.retry = retry or RetryPolicy()
        self.supports_json_mode = False
        self._stats = _Stats()
        try:
            params = inspect.signature(fn).parameters
            self._accepts_kwargs = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
            self._names = set(params)
        except (TypeError, ValueError):
            self._accepts_kwargs, self._names = True, set()

    @property
    def stats(self) -> Dict[str, int]:
        return self._stats.snapshot()

    def _invoke(self, messages: List[dict], temperature: Optional[float], max_tokens: Optional[int]) -> Any:
        kw: Dict[str, Any] = {}
        for name, value in (("temperature", temperature), ("max_tokens", max_tokens)):
            if value is not None and (self._accepts_kwargs or name in self._names):
                kw[name] = value
        if self._accepts_kwargs or "messages" in self._names:
            return self._fn(messages=messages, **kw)
        return self._fn(messages, **kw)

    def _call_sync(self, messages: List[dict], temperature: Optional[float],
                   max_tokens: Optional[int]) -> ChatResult:
        try:
            resp = self._invoke(messages, temperature, max_tokens)
            if inspect.isawaitable(resp):
                resp = _BackgroundLoop.run(resp)
        except BackendError:
            raise
        except Exception as exc:
            mapped = map_sdk_exception(exc)
            if mapped is None:
                raise
            raise mapped from exc
        return response_to_result(resp, self.model)

    async def _call_async(self, messages: List[dict], temperature: Optional[float],
                          max_tokens: Optional[int]) -> ChatResult:
        try:
            resp = await asyncio.to_thread(self._invoke, messages, temperature, max_tokens)
            if inspect.isawaitable(resp):
                resp = await resp
        except BackendError:
            raise
        except Exception as exc:
            mapped = map_sdk_exception(exc)
            if mapped is None:
                raise
            raise mapped from exc
        return response_to_result(resp, self.model)

    def complete(self, messages: List[dict], *, temperature: Optional[float] = 0.0,
                 max_tokens: Optional[int] = 1024, json_mode: bool = False, **extra: Any) -> ChatResult:
        try:
            result = call_with_retries(lambda: self._call_sync(messages, temperature, max_tokens),
                                       self.retry, on_retry=self._stats.on_retry)
        except BackendError:
            self._stats.add(errors=1)
            raise
        self._stats.on_result(result)
        return result

    async def acomplete(self, messages: List[dict], *, temperature: Optional[float] = 0.0,
                        max_tokens: Optional[int] = 1024, json_mode: bool = False,
                        **extra: Any) -> ChatResult:
        try:
            result = await acall_with_retries(
                lambda: self._call_async(messages, temperature, max_tokens), self.retry,
                on_retry=self._stats.on_retry)
        except BackendError:
            self._stats.add(errors=1)
            raise
        self._stats.on_result(result)
        return result


def ensure_chat_client(obj: Any, model: Optional[str] = None, *,
                       retry: Optional[RetryPolicy] = None) -> Any:
    """Return something with ``complete()``/``acomplete()`` for ``obj``.

    Accepts a dspm client, an OpenAI/Groq SDK client (sync or async), an object
    with a ``chat(messages=...)`` method (e.g. a dspm <= 0.6 client) or a callable.
    """
    if obj is None:
        raise ValueError("an LLM client is required")
    if callable(getattr(obj, "complete", None)) and callable(getattr(obj, "acomplete", None)):
        return obj
    chat = getattr(obj, "chat", None)
    completions = getattr(chat, "completions", None) if chat is not None else None
    if completions is not None and callable(getattr(completions, "create", None)):
        if not model:
            logger.warning("dspm: no model given for %s; defaulting to 'gpt-4o-mini'", type(obj).__name__)
        return SDKChatClient(obj, model or "gpt-4o-mini", retry=retry)
    if callable(chat):
        return FunctionChatAdapter(chat, model or "", retry=retry)
    if callable(obj):
        return FunctionChatAdapter(obj, model or "", retry=retry)
    raise TypeError(f"unsupported llm_client of type {type(obj).__name__}: expected a dspm client, "
                    "an OpenAI/Groq SDK client, an object with .chat(messages=...), or a callable")


# --------------------------------------------------------------------------- factory
# --------------------------------------------------------------------------- keys file
KEYS_FILE_ENV = "DSPM_KEYS_FILE"
DEFAULT_KEYS_FILE = os.path.join("~", ".dspm", "keys")
_KEY_NAME_PROVIDER = (("OPENROUTER_API_KEY", "openrouter"), ("GROQ_API_KEY", "groq"),
                      ("OPENAI_API_KEY", "openai"))


def keys_file_path() -> str:
    """The keys file DSPM reads: ``DSPM_KEYS_FILE`` if set, else ``~/.dspm/keys``."""
    return os.path.expanduser((os.environ.get(KEYS_FILE_ENV) or "").strip() or DEFAULT_KEYS_FILE)


def parse_keys_text(text: str) -> Dict[str, List[str]]:
    """Keys by provider from a keys file's text.

    One key per line; blank lines and ``#`` comments are skipped.  A line is either a bare
    key (the provider comes from its prefix: ``gsk_`` Groq, ``sk-or-`` OpenRouter, ``sk-``
    OpenAI) or ``NAME=key`` with NAME such as ``GROQ_API_KEY`` or ``GROQ_API_KEY_2``
    (``export`` and quotes are allowed, so a ``.env``-style file works).  Lines that are
    neither are ignored.  Order is kept; duplicates are dropped.
    """
    out: Dict[str, List[str]] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        provider: Optional[str] = None
        if "=" in line:
            name, _, value = line.partition("=")
            name = name.strip()
            if name.lower().startswith("export "):
                name = name[7:].strip()
            value = value.strip().strip('"').strip("'")
            for prefix, prov in _KEY_NAME_PROVIDER:
                if name == prefix or re.fullmatch(re.escape(prefix) + r"_\d+", name):
                    provider = prov
                    break
            line = value
        provider = provider or _provider_from_key(line)
        if provider and line and " " not in line:
            bucket = out.setdefault(provider, [])
            if line not in bucket:
                bucket.append(line)
    return out


def read_keys_file(path: Optional[str] = None) -> Dict[str, List[str]]:
    """Keys by provider from ``path`` (default :func:`keys_file_path`); {} if missing or unreadable."""
    path = path or keys_file_path()
    try:
        with open(path, encoding="utf-8-sig") as fh:
            return parse_keys_text(fh.read())
    except (OSError, UnicodeDecodeError):
        return {}


def _env_keys(provider: str) -> List[str]:
    """Keys for ``provider``: its environment variables if any is set, else the keys file."""
    cfg = PROVIDERS[provider]
    keys = [(os.environ.get(name) or "").strip() for name in cfg["key_envs"]]
    keys = list(dict.fromkeys(k for k in keys if k))
    if keys:
        return keys
    limit = len(cfg["key_envs"]) if provider == "groq" else 1
    return read_keys_file().get(provider, [])[:max(limit, 1)]


def key_sources() -> Dict[str, Tuple[str, int]]:
    """For ``dspm doctor``: provider -> (where its keys come from, how many)."""
    out: Dict[str, Tuple[str, int]] = {}
    for provider, cfg in PROVIDERS.items():
        env = [n for n in cfg["key_envs"] if (os.environ.get(n) or "").strip()]
        if env:
            out[provider] = ("environment", len(env))
        else:
            n = len(_env_keys(provider))
            if n:
                out[provider] = (keys_file_path(), n)
    return out


def _provider_from_key(api_key: str) -> Optional[str]:
    if api_key.startswith("gsk_"):
        return "groq"
    if api_key.startswith("sk-or-"):
        return "openrouter"
    if api_key.startswith("sk-"):
        return "openai"
    return None


def _auto_pick_model(provider: str, client: OpenAICompatClient) -> str:
    cfg = PROVIDERS.get(provider, {})
    preferred = tuple(cfg.get("preferred", ()))
    try:
        ids = client.list_models()
    except FatalBackendError:
        raise                       # bad key etc.: surface it now, not on the first turn
    except BackendError as exc:
        if preferred:
            logger.warning("dspm: could not list %s models (%s); using %s", provider, exc, preferred[0])
            return preferred[0]
        raise
    available = set(ids)
    for m in preferred:
        if m in available:
            return m
    if cfg.get("score_fallback", provider == "custom"):
        chat_ids = [i for i in ids if _looks_like_chat(i)]
        if chat_ids:
            return max(chat_ids, key=lambda i: (_chat_score(i), i))
    env_hint = f"{cfg['model_env']} or DSPM_MODEL" if cfg else "DSPM_MODEL"
    raise FatalBackendError(f"none of the default models {list(preferred)} is available on {provider}; "
                            f"pass model=... (or set {env_hint})")


def make_client(provider: str = "auto", model: Optional[str] = None, *, api_key: Optional[str] = None,
                base_url: Optional[str] = None, model_override: Optional[str] = None,
                timeout: float = 60.0, retry: Optional[RetryPolicy] = None,
                extra_headers: Optional[Mapping[str, str]] = None,
                extra_body: Optional[Mapping[str, Any]] = None) -> OpenAICompatClient:
    """Create a client from arguments and environment variables.

    ``provider``: ``"auto"`` (default), ``"groq"``, ``"openrouter"``, ``"openai"`` or
    ``"custom"`` (any OpenAI-compatible ``base_url``).  ``auto`` uses ``DSPM_PROVIDER``
    if set, else the first provider with a key in the environment
    (OPENROUTER_API_KEY, then GROQ_API_KEY, then OPENAI_API_KEY).

    Model: ``model`` / ``model_override`` > ``DSPM_MODEL`` > ``GROQ_MODEL`` /
    ``OPENROUTER_MODEL`` / ``OPENAI_MODEL`` > automatic choice from the provider's
    model list (one free ``GET /models`` request).

    Groq: up to ten keys (GROQ_API_KEY, GROQ_API_KEY_2 ... GROQ_API_KEY_10) are used
    in rotation when one is rate limited.

    Keys: environment variables first; for a provider with none set, the keys file
    (``DSPM_KEYS_FILE``, default ``~/.dspm/keys``; see :func:`parse_keys_text`).
    """
    model = model or model_override or (os.environ.get("DSPM_MODEL") or "").strip() or None
    provider = (provider or "auto").strip().lower()
    if provider == "auto":
        provider = (os.environ.get("DSPM_PROVIDER") or "").strip().lower() or "auto"
    if provider == "auto":
        if base_url:
            provider = "custom"
        elif api_key:
            provider = _provider_from_key(api_key) or ""
            if not provider:
                raise ValueError("cannot infer the provider from api_key; pass provider='groq', "
                                 "'openrouter', 'openai' or 'custom' (with base_url)")
        else:
            provider = next((p for p in AUTO_PROVIDER_ORDER if _env_keys(p)), "")
            if not provider:
                raise FatalBackendError("No API key found. Run `dspm keys add`, or set GROQ_API_KEY or "
                                        "OPENROUTER_API_KEY (or OPENAI_API_KEY), or pass api_key=... "
                                        "and provider=...")

    if provider == "custom":
        if not base_url:
            raise ValueError("provider='custom' needs base_url (e.g. http://localhost:11434/v1)")
        keys = [api_key or (os.environ.get("DSPM_API_KEY") or "").strip()]
        headers = dict(extra_headers or {})
    elif provider in PROVIDERS:
        cfg = PROVIDERS[provider]
        keys = [api_key] if api_key else _env_keys(provider)
        if not keys:
            raise FatalBackendError(f"provider={provider!r} but {cfg['key_envs'][0]} is not set "
                                    f"(and {keys_file_path()} has no {provider} key); run `dspm keys add`")
        base_url = base_url or (os.environ.get(f"{provider.upper()}_BASE_URL") or "").strip() or cfg["base_url"]
        headers = {**cfg.get("headers", {}), **(extra_headers or {})}
        model = model or (os.environ.get(cfg["model_env"]) or "").strip() or None
    else:
        raise ValueError(f"unknown provider {provider!r}; expected auto, groq, openrouter, openai or custom")

    client = OpenAICompatClient(model or "pending", base_url=base_url, provider=provider,
                                api_keys=[k for k in keys if k], timeout=timeout, retry=retry,
                                extra_headers=headers, extra_body=extra_body)
    if not model:
        client.model = _auto_pick_model(provider, client)
        logger.info("dspm: using %s model %s", provider, client.model)
    return client
