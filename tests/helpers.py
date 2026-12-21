"""Shared test helpers: scripted fake LLM clients, patch builders, a local mock HTTP server."""
from __future__ import annotations

import asyncio
import json
import os
import re
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Dict, List, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dspm import ChatResult, RetryPolicy, SemanticPatch  # noqa: E402
import logging  # noqa: E402

logging.getLogger("dspm").setLevel(logging.ERROR)   # expected warnings (expanded budgets, retries) stay quiet

# Never read the developer's real keys file (~/.dspm/keys) in tests: a test that clears the
# environment must see "no key", and nothing may reach a real provider by accident.
import dspm.client as _dspm_client  # noqa: E402

_dspm_client.DEFAULT_KEYS_FILE = os.devnull
os.environ["DSPM_KEYS_FILE"] = os.devnull          # also for subprocesses that inherit the environment

_TURN_RE = re.compile(r"CURRENT TURN \(turn (\d+), speaker: ([^)]*)\)")


def P(pid: str, turn: int, ptype: str, payload: str, **kw: Any) -> SemanticPatch:
    return SemanticPatch(pid, turn, ptype, payload, **kw)


def word_counter(text: str) -> int:
    """Deterministic counter: whitespace-separated words + newlines."""
    return len(text.split()) + text.count("\n")


def items_json(*items: dict) -> str:
    return json.dumps({"items": list(items)})


def turn_of(messages: List[dict]) -> int:
    m = _TURN_RE.search(messages[-1]["content"])
    return int(m.group(1)) if m else -1


class FakeClient:
    """Scripted chat client.

    ``script`` maps turn index -> list of replies (consumed in order; the last one
    repeats).  A reply is a string (content), a ChatResult, an Exception (raised)
    or a callable ``(messages, kwargs) -> reply``.  ``default`` is used for turns
    without a script entry.
    """

    def __init__(self, script: Optional[Dict[int, List[Any]]] = None, default: Any = '{"items": []}',
                 supports_json_mode: Optional[bool] = None, delay: float = 0.0):
        self.script = {k: list(v) for k, v in (script or {}).items()}
        self.default = default
        self.supports_json_mode = supports_json_mode
        self.calls: List[Dict[str, Any]] = []
        self.delay = delay
        self._lock = threading.Lock()
        self.in_flight = 0
        self.max_in_flight = 0
        self.loops: List[Any] = []

    def _next(self, messages: List[dict], kwargs: Dict[str, Any]) -> ChatResult:
        turn = turn_of(messages)
        with self._lock:
            self.calls.append({"turn": turn, "messages": messages, **kwargs})
            replies = self.script.get(turn)
            if replies:
                reply = replies.pop(0) if len(replies) > 1 else replies[0]
            else:
                reply = self.default
        if callable(reply) and not isinstance(reply, (str, ChatResult)):
            reply = reply(messages, kwargs)
        if isinstance(reply, BaseException):
            raise reply
        if isinstance(reply, ChatResult):
            return reply
        return ChatResult(content=str(reply), usage={"prompt_tokens": 50, "completion_tokens": 10,
                                                     "total_tokens": 60}, finish_reason="stop")

    def complete(self, messages: List[dict], **kwargs: Any) -> ChatResult:
        with self._lock:
            self.in_flight += 1
            self.max_in_flight = max(self.max_in_flight, self.in_flight)
        try:
            if self.delay:
                import time
                time.sleep(self.delay)
            return self._next(messages, kwargs)
        finally:
            with self._lock:
                self.in_flight -= 1

    async def acomplete(self, messages: List[dict], **kwargs: Any) -> ChatResult:
        self.loops.append(asyncio.get_running_loop())
        with self._lock:
            self.in_flight += 1
            self.max_in_flight = max(self.max_in_flight, self.in_flight)
        try:
            await asyncio.sleep(self.delay or 0.01)
            return self._next(messages, kwargs)
        finally:
            with self._lock:
                self.in_flight -= 1


def no_sleep_policy(**kw: Any) -> RetryPolicy:
    """RetryPolicy that records waits instead of sleeping."""
    slept: List[float] = []

    async def asleep(d: float) -> None:
        slept.append(d)

    policy = RetryPolicy(sleep=slept.append, async_sleep=asleep, **kw)
    policy.slept = slept  # type: ignore[attr-defined]
    return policy


# ------------------------------------------------------------------ mock HTTP server
class MockServer:
    """Local OpenAI-compatible server on 127.0.0.1 with scripted responses.

    Each queued response is ``(status, headers, body)`` where body is a dict
    (sent as JSON), bytes/str (sent raw) or a callable ``(request) -> (status, headers, body)``.
    Requests are recorded as dicts with method, path, headers and json.
    """

    def __init__(self) -> None:
        self.queue: List[Any] = []
        self.requests: List[Dict[str, Any]] = []
        self.default: Any = (200, {}, chat_body("ok"))
        self.lock = threading.Lock()
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a: Any) -> None:
                pass

            def _handle(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length else b""
                try:
                    payload = json.loads(raw) if raw else None
                except ValueError:
                    payload = None
                req = {"method": self.command, "path": self.path,
                       "headers": {k.lower(): v for k, v in self.headers.items()}, "json": payload}
                with server.lock:
                    server.requests.append(req)
                    item = server.queue.pop(0) if server.queue else server.default
                if callable(item):
                    item = item(req)
                status, headers, body = item
                if isinstance(body, (dict, list)):
                    data = json.dumps(body).encode()
                    headers = {"Content-Type": "application/json", **headers}
                elif isinstance(body, str):
                    data = body.encode()
                else:
                    data = body or b""
                try:
                    self.send_response(status)
                    for k, v in headers.items():
                        self.send_header(k, v)
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    pass

            do_GET = _handle
            do_POST = _handle

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.httpd.daemon_threads = True
        self.port = self.httpd.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}/v1"
        self.thread = threading.Thread(target=self.httpd.serve_forever, kwargs={"poll_interval": 0.02},
                                       daemon=True)
        self.thread.start()

    def push(self, *items: Any) -> None:
        with self.lock:
            self.queue.extend(items)

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


def chat_body(content: str, finish_reason: str = "stop", model: str = "test-model",
              usage: Optional[dict] = None) -> dict:
    return {"id": "x", "object": "chat.completion", "model": model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": content},
                         "finish_reason": finish_reason}],
            "usage": usage or {"prompt_tokens": 11, "completion_tokens": 3, "total_tokens": 14}}


def error_body(message: str, code: Any = None, **extra: Any) -> dict:
    err = {"message": message, "type": "error"}
    if code is not None:
        err["code"] = code
    err.update(extra)
    return {"error": err}
