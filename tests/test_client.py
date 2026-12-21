"""HTTP client tests against a local mock server (127.0.0.1) - no real API is contacted."""
import asyncio
import email.utils
import os
import socket
import time
import unittest
import urllib.request
from types import SimpleNamespace
from unittest import mock

from helpers import MockServer, chat_body, error_body, no_sleep_policy
from dspm import (ChatResult, FatalBackendError, JSONGenerationError, OpenAICompatClient, RateLimitError,
                  RequestTooLargeError, ResponseFormatUnsupported, RetryPolicy, SDKChatClient,
                  TransientBackendError, ensure_chat_client, make_client)
from dspm.client import (FunctionChatAdapter, classify_http_error, clean_provider_message, parse_duration,
                         response_to_result)

NO_PROXY = urllib.request.build_opener(urllib.request.ProxyHandler({}))
MSG = [{"role": "user", "content": "hi"}]
SECRET = "gsk_TESTKEY_should_never_leak_123456"


class ServerTestCase(unittest.TestCase):
    def setUp(self):
        self.server = MockServer()
        self.policy = no_sleep_policy()

    def tearDown(self):
        self.server.close()

    def client(self, **kw):
        kw.setdefault("api_key", SECRET)
        kw.setdefault("retry", self.policy)
        return OpenAICompatClient("test-model", base_url=self.server.base_url, opener=NO_PROXY, **kw)


class SuccessTests(ServerTestCase):
    def test_request_shape_and_result(self):
        self.server.push((200, {}, chat_body('{"items": []}')))
        c = self.client(extra_headers={"X-Title": "dspm-memory"})
        res = c.complete(MSG, temperature=0.0, max_tokens=321, json_mode=True)
        self.assertEqual(res.content, '{"items": []}')
        self.assertEqual(res.usage, {"prompt_tokens": 11, "completion_tokens": 3, "total_tokens": 14})
        self.assertEqual(res.finish_reason, "stop")
        req = self.server.requests[0]
        self.assertEqual(req["path"], "/v1/chat/completions")
        self.assertEqual(req["headers"]["authorization"], "Bearer " + SECRET)
        self.assertTrue(req["headers"]["user-agent"].startswith("dspm-memory/"))
        self.assertEqual(req["headers"]["x-title"], "dspm-memory")
        body = req["json"]
        self.assertEqual(body["model"], "test-model")
        self.assertEqual(body["max_tokens"], 321)
        self.assertEqual(body["temperature"], 0.0)
        self.assertEqual(body["response_format"], {"type": "json_object"})
        self.assertIs(c.supports_json_mode, True)
        self.assertEqual(c.stats["calls"], 1)
        self.assertEqual(c.stats["prompt_tokens"], 11)

    def test_repr_hides_key(self):
        self.assertNotIn(SECRET, repr(self.client()))

    def test_legacy_chat_and_ping(self):
        self.server.push((200, {}, chat_body("hello")), (200, {}, chat_body(" OK ")))
        c = self.client()
        resp = c.chat(messages=MSG, temperature=0, max_tokens=5, model="ignored")
        self.assertEqual(resp.choices[0].message.content, "hello")
        self.assertEqual(c.ping(), "OK")

    def test_content_parts_and_reasoning(self):
        body = chat_body("x")
        body["choices"][0]["message"] = {"content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}],
                                         "reasoning": "thinking"}
        self.server.push((200, {}, body))
        res = self.client().complete(MSG)
        self.assertEqual((res.content, res.reasoning), ("ab", "thinking"))


class RateLimitTests(ServerTestCase):
    def test_retry_after_header_is_honoured(self):
        self.server.push((429, {"retry-after": "2"}, error_body("Rate limit reached")), (200, {}, chat_body("ok")))
        c = self.client()
        self.assertEqual(c.complete(MSG).content, "ok")
        self.assertEqual(len(self.policy.slept), 1)
        self.assertTrue(2.0 < self.policy.slept[0] <= 2.6, self.policy.slept)
        self.assertEqual(c.stats["retries"], 1)
        self.assertEqual(c.stats["rate_limited"], 1)

    def test_groq_try_again_message(self):
        msg = ("Rate limit reached for model `llama-3.3-70b-versatile` in organization `org_01hzzzzzzzzzzzz` "
               "service tier `on_demand` on tokens per minute (TPM): Limit 12000, Used 11000, Requested 1500. "
               "Please try again in 7.2s. Need more tokens?")
        self.server.push((429, {}, error_body(msg, code="rate_limit_exceeded")), (200, {}, chat_body("ok")))
        self.assertEqual(self.client().complete(MSG).content, "ok")
        self.assertTrue(7.2 < self.policy.slept[0] <= 7.8, self.policy.slept)

    def test_daily_quota_fails_fast(self):
        msg = ("Rate limit reached for model `x` on tokens per day (TPD): Limit 100000, Used 99999. "
               "Please try again in 13m31.2s.")
        self.server.push((429, {}, error_body(msg)))
        with self.assertRaises(RateLimitError) as ctx:
            self.client().complete(MSG)
        self.assertTrue(ctx.exception.daily)
        self.assertAlmostEqual(ctx.exception.retry_after, 811.2, places=3)
        self.assertEqual(self.policy.slept, [])
        self.assertEqual(len(self.server.requests), 1)
        self.assertNotIn("org_01", str(ctx.exception))

    def test_daily_without_hint_fails_fast(self):
        self.server.push((429, {}, error_body("Rate limit exceeded: free-models-per-day")))
        with self.assertRaises(RateLimitError):
            self.client().complete(MSG)
        self.assertEqual(self.policy.slept, [])

    def test_no_hint_uses_backoff(self):
        self.server.push((429, {}, error_body("Too many requests")), (200, {}, chat_body("ok")))
        self.client().complete(MSG)
        self.assertGreaterEqual(self.policy.slept[0], 1.6)

    def test_wait_longer_than_max_wait_is_not_attempted(self):
        self.server.push((429, {"retry-after": "500"}, error_body("slow down")))
        with self.assertRaises(RateLimitError) as ctx:
            self.client().complete(MSG)
        self.assertEqual(ctx.exception.retry_after, 500.0)
        self.assertEqual(self.policy.slept, [])

    def test_key_rotation_skips_wait(self):
        second = "gsk_SECOND_key_abcdefgh"
        self.server.push((429, {"retry-after": "30"}, error_body("limit")), (200, {}, chat_body("ok")))
        c = self.client(api_key=None, api_keys=[SECRET, second])
        self.assertEqual(c.complete(MSG).content, "ok")
        self.assertEqual(self.policy.slept, [])
        auths = [r["headers"]["authorization"] for r in self.server.requests]
        self.assertEqual(auths, ["Bearer " + SECRET, "Bearer " + second])

    RPD = ("Rate limit reached for model `m` on requests per day (RPD): Limit 100, Used 100, "
           "Requested 1. Please try again in 14m24s.")

    def keyed_client(self, keys):
        """Client with several keys and a fake clock that the retry policy's sleeps advance."""
        clock = [1000.0]
        c = self.client(api_key=None, api_keys=keys)
        c._clock = lambda: clock[0]

        def sleep(d):
            self.policy.slept.append(d)
            clock[0] += d
        self.policy.sleep = sleep
        return c

    def auths(self):
        return [r["headers"]["authorization"].split()[-1] for r in self.server.requests]

    def test_waits_for_the_first_key_to_recover_not_the_last(self):
        second = "gsk_SECOND_key_abcdefgh"
        self.server.push((429, {"retry-after": "2"}, error_body("tokens per minute")),
                         (429, {}, error_body(self.RPD)),
                         (200, {}, chat_body("ok")))
        c = self.keyed_client([SECRET, second])
        self.assertEqual(c.complete(MSG).content, "ok")
        self.assertEqual(self.auths(), [SECRET, second, SECRET])
        self.assertEqual(len(self.policy.slept), 1)
        self.assertTrue(2.0 <= self.policy.slept[0] < 3.0, self.policy.slept)

    def test_resting_keys_are_skipped(self):
        second, third = "gsk_SECOND_key_abcdefgh", "gsk_THIRD_key_abcdefghi"
        self.server.push((429, {}, error_body(self.RPD)),                                 # 1st call: key 1 out for the day
                         (200, {}, chat_body("one")),                                    # key 2 answers
                         (429, {"retry-after": "5"}, error_body("tokens per minute")),   # 2nd call: key 2 busy
                         (200, {}, chat_body("two")),                                    # key 3 answers
                         (429, {"retry-after": "5"}, error_body("tokens per minute")),   # 3rd call: key 3 busy
                         (200, {}, chat_body("three")))                                  # after 5s: key 2 again
        c = self.keyed_client([SECRET, second, third])
        self.assertEqual([c.complete(MSG).content for _ in range(3)], ["one", "two", "three"])
        self.assertEqual(self.auths(), [SECRET, second, second, third, third, second])
        self.assertEqual(len(self.policy.slept), 1)            # key 1 was never retried while resting

    def test_all_keys_out_for_the_day_gives_up(self):
        second = "gsk_SECOND_key_abcdefgh"
        self.server.push((429, {}, error_body(self.RPD)), (429, {}, error_body(self.RPD)))
        c = self.keyed_client([SECRET, second])
        with self.assertRaises(RateLimitError) as ctx:
            c.complete(MSG)
        self.assertTrue(ctx.exception.daily)
        self.assertGreater(ctx.exception.retry_after, 800)
        self.assertIn("all 2 API keys", str(ctx.exception))
        self.assertNotIn(second, str(ctx.exception))
        self.assertEqual(self.policy.slept, [])
        self.assertEqual(len(self.server.requests), 2)

    def test_key_without_hint_rests_briefly(self):
        second = "gsk_SECOND_key_abcdefgh"
        self.server.push((429, {}, error_body("Too many requests")), (429, {}, error_body("Too many requests")),
                         (200, {}, chat_body("ok")))
        c = self.keyed_client([SECRET, second])
        self.assertEqual(c.complete(MSG).content, "ok")
        self.assertEqual(len(self.policy.slept), 1)
        self.assertTrue(10.0 <= self.policy.slept[0] < 11.0, self.policy.slept)

    def test_openrouter_error_inside_200(self):
        self.server.push((200, {}, {"error": {"code": 429, "message": "Rate limit exceeded: free-models-per-min"}}),
                         (200, {}, chat_body("ok")))
        self.assertEqual(self.client().complete(MSG).content, "ok")
        self.assertEqual(len(self.policy.slept), 1)

    def test_openrouter_metadata_reset_header(self):
        reset_ms = int((time.time() + 5) * 1000)
        body = {"error": {"code": 429, "message": "Rate limit exceeded",
                          "metadata": {"headers": {"X-RateLimit-Reset": str(reset_ms)}}}}
        self.server.push((429, {}, body), (200, {}, chat_body("ok")))
        self.client().complete(MSG)
        self.assertTrue(3.5 < self.policy.slept[0] < 6.5, self.policy.slept)


class ErrorClassificationTests(ServerTestCase):
    def test_auth_error_is_fatal_and_key_never_leaks(self):
        self.server.push((401, {}, error_body(f"Invalid API Key: {SECRET}", code="invalid_api_key")))
        with self.assertRaises(FatalBackendError) as ctx:
            self.client().complete(MSG)
        self.assertEqual(ctx.exception.status_code, 401)
        self.assertNotIn(SECRET, str(ctx.exception))
        self.assertNotIn(SECRET, ctx.exception.provider_message)
        self.assertEqual(len(self.server.requests), 1)

    def test_5xx_retried_then_success(self):
        self.server.push((500, {}, error_body("boom")), (503, {}, "Service Unavailable"), (200, {}, chat_body("ok")))
        c = self.client()
        self.assertEqual(c.complete(MSG).content, "ok")
        self.assertEqual(len(self.policy.slept), 2)
        self.assertLess(self.policy.slept[0], self.policy.slept[1] + 1e-9 + 1.0)

    def test_5xx_gives_up_after_max_attempts(self):
        policy = no_sleep_policy(max_attempts=3)
        self.server.default = (502, {}, error_body("bad gateway"))
        with self.assertRaises(TransientBackendError):
            self.client(retry=policy).complete(MSG)
        self.assertEqual(len(self.server.requests), 3)
        self.assertEqual(len(policy.slept), 2)

    def test_malformed_and_empty_responses_retried(self):
        self.server.push((200, {}, "<html>oops</html>"), (200, {}, {"choices": []}), (200, {}, chat_body("ok")))
        self.assertEqual(self.client().complete(MSG).content, "ok")
        self.assertEqual(len(self.server.requests), 3)

    def test_groq_json_validate_failed(self):
        body = error_body("Failed to generate JSON.", code="json_validate_failed",
                          failed_generation='{"items": [ {"type": "slot"')
        self.server.push((400, {}, body))
        with self.assertRaises(JSONGenerationError) as ctx:
            self.client().complete(MSG, json_mode=True)
        self.assertIn('"items"', ctx.exception.failed_generation)
        self.assertEqual(len(self.server.requests), 1)

    def test_response_format_unsupported(self):
        self.server.push((400, {}, error_body("response_format `json_object` is not supported with this model")))
        with self.assertRaises(ResponseFormatUnsupported):
            self.client().complete(MSG, json_mode=True)

    def test_request_too_large(self):
        self.server.push((413, {}, error_body("Request too large for model on tokens per minute (TPM)")))
        with self.assertRaises(RequestTooLargeError):
            self.client().complete(MSG)
        self.server.push((400, {}, error_body("This model's maximum context length is 8192 tokens.",
                                              code="context_length_exceeded")))
        with self.assertRaises(RequestTooLargeError):
            self.client().complete(MSG)

    def test_max_completion_tokens_adaptation(self):
        self.server.push((400, {}, error_body("Unsupported parameter: 'max_tokens' is not supported with this "
                                              "model. Use 'max_completion_tokens' instead.")),
                         (200, {}, chat_body("ok")), (200, {}, chat_body("ok2")))
        c = self.client()
        self.assertEqual(c.complete(MSG, max_tokens=100).content, "ok")
        second = self.server.requests[1]["json"]
        self.assertEqual(second.get("max_completion_tokens"), 100)
        self.assertNotIn("max_tokens", second)
        c.complete(MSG, max_tokens=50)
        self.assertEqual(self.server.requests[2]["json"]["max_completion_tokens"], 50)

    def test_temperature_adaptation(self):
        self.server.push((400, {}, error_body("Unsupported value: 'temperature' does not support 0 with this model.")),
                         (200, {}, chat_body("ok")))
        self.assertEqual(self.client().complete(MSG).content, "ok")
        self.assertNotIn("temperature", self.server.requests[1]["json"])

    def test_html_403_has_hint(self):
        self.server.push((403, {}, "<!DOCTYPE html><html>error code: 1010</html>"))
        with self.assertRaises(FatalBackendError) as ctx:
            self.client().complete(MSG)
        self.assertIn("blocked", str(ctx.exception))

    def test_timeout_is_transient(self):
        def slow(req):
            time.sleep(1.0)
            return (200, {}, chat_body("late"))
        self.server.push(slow)
        c = self.client(timeout=0.3, retry=no_sleep_policy(max_attempts=1))
        with self.assertRaises(TransientBackendError) as ctx:
            c.complete(MSG)
        self.assertIn("timed out", str(ctx.exception))

    def test_connection_refused_is_transient(self):
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        s.close()
        c = OpenAICompatClient("m", api_key="k", base_url=f"http://127.0.0.1:{port}/v1", opener=NO_PROXY,
                               timeout=5, retry=no_sleep_policy(max_attempts=1))
        with self.assertRaises(TransientBackendError):
            c.complete(MSG)

    def test_async_complete_uses_async_sleep(self):
        self.server.push((503, {}, error_body("busy")), (200, {}, chat_body("ok")))
        res = asyncio.run(self.client().acomplete(MSG))
        self.assertEqual(res.content, "ok")
        self.assertEqual(len(self.policy.slept), 1)


class ParsingHelperTests(unittest.TestCase):
    def test_parse_duration(self):
        cases = {"9.28s": 9.28, "13m31.2s": 811.2, "2m59.56s": 179.56, "250ms": 0.25, "1h2m3s": 3723.0,
                 "7": 7.0, "0.5": 0.5, "1m": 60.0}
        for text, want in cases.items():
            self.assertAlmostEqual(parse_duration(text), want, places=6, msg=text)
        for bad in ("", None, "soon", "5 minutes"):
            self.assertIsNone(parse_duration(bad))

    def test_http_date_retry_after(self):
        when = email.utils.formatdate(time.time() + 10, usegmt=True)
        err = classify_http_error(429, "slow down", {"Retry-After": when})
        self.assertTrue(8 <= err.retry_after <= 11, err.retry_after)

    def test_groq_reset_headers(self):
        err = classify_http_error(429, "Rate limit reached on tokens per minute",
                                  {"x-ratelimit-reset-tokens": "7.66s", "x-ratelimit-reset-requests": "2m59.56s"})
        self.assertAlmostEqual(err.retry_after, 7.66)

    def test_redaction(self):
        text = clean_provider_message("org_01abcdefghij used key sk-or-v1-abcdefghijklmnop and gsk_zzzzzzzzzzzz")
        self.assertNotIn("org_01abcdefghij", text)
        self.assertNotIn("sk-or-v1-abcdefghijklmnop", text)
        self.assertNotIn("gsk_zzzzzzzzzzzz", text)

    def test_quota_exhausted_is_fatal(self):
        self.assertIsInstance(classify_http_error(429, "You exceeded your current quota", code="insufficient_quota"),
                              FatalBackendError)
        self.assertIsInstance(classify_http_error(402, "Insufficient credits"), FatalBackendError)

    def test_response_to_result_variants(self):
        self.assertEqual(response_to_result("plain").content, "plain")
        obj = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="x"), finish_reason="length")],
                              usage=SimpleNamespace(prompt_tokens=1, completion_tokens=2, total_tokens=None), model="m")
        res = response_to_result(obj)
        self.assertEqual((res.content, res.finish_reason, res.usage["total_tokens"]), ("x", "length", 3))
        with self.assertRaises(TransientBackendError):
            response_to_result({"choices": []})

    def test_retry_policy_limits(self):
        p = RetryPolicy(max_attempts=2)
        self.assertIsNone(p.delay(1, FatalBackendError("x")))
        self.assertIsNotNone(p.delay(1, TransientBackendError("x")))
        self.assertIsNone(p.delay(2, TransientBackendError("x")))


class FakeSDKError(Exception):
    def __init__(self, status, message, headers=None):
        super().__init__(message)
        self.status_code = status
        self.response = SimpleNamespace(status_code=status, headers=headers or {})
        self.body = {"message": message, "code": None}


class APITimeoutError(Exception):
    pass


def sdk_response(content):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content), finish_reason="stop")],
                           usage=SimpleNamespace(prompt_tokens=3, completion_tokens=1, total_tokens=4), model="sdk")


class AdapterTests(unittest.TestCase):
    def test_sync_sdk_client_with_retry(self):
        outcomes = [FakeSDKError(429, "Rate limit", {"retry-after": "1"}), APITimeoutError("timed out"),
                    sdk_response("ok")]
        calls = []

        def create(**kw):
            calls.append(kw)
            out = outcomes.pop(0)
            if isinstance(out, Exception):
                raise out
            return out

        sdk = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        policy = no_sleep_policy()
        client = ensure_chat_client(sdk, "llama-3.3-70b-versatile", retry=policy)
        self.assertIsInstance(client, SDKChatClient)
        res = client.complete(MSG, json_mode=True, max_tokens=10)
        self.assertEqual(res.content, "ok")
        self.assertEqual(len(calls), 3)
        self.assertEqual(calls[0]["model"], "llama-3.3-70b-versatile")
        self.assertEqual(calls[0]["response_format"], {"type": "json_object"})
        self.assertTrue(1.0 < policy.slept[0] <= 1.6)

    def test_unknown_sdk_exception_propagates(self):
        def create(**kw):
            raise KeyError("bug")
        sdk = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        with self.assertRaises(KeyError):
            SDKChatClient(sdk, "m").complete(MSG)

    def test_async_sdk_native_and_from_sync(self):
        loops = []

        async def create(**kw):
            loops.append(asyncio.get_running_loop())
            await asyncio.sleep(0)
            return sdk_response("async-ok")

        sdk = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        client = SDKChatClient(sdk, "m")
        self.assertTrue(client.is_async)

        async def main():
            res = await client.acomplete(MSG)
            return res, asyncio.get_running_loop()

        res, loop = asyncio.run(main())
        self.assertEqual(res.content, "async-ok")
        self.assertIs(loops[0], loop)                 # awaited natively in the caller's loop
        self.assertEqual(client.complete(MSG).content, "async-ok")   # sync use via bridge loop

    def test_function_adapters(self):
        class Legacy:
            model = "legacy-model"

            def chat(self, max_retries=5, **kw):
                return sdk_response("legacy:" + kw["messages"][-1]["content"])

        c = ensure_chat_client(Legacy())
        self.assertIsInstance(c, FunctionChatAdapter)
        self.assertEqual(c.complete(MSG).content, "legacy:hi")
        self.assertEqual(c.model, "legacy-model")
        self.assertEqual(ensure_chat_client(lambda messages: "plain").complete(MSG).content, "plain")

        async def coro_fn(messages, temperature=None, max_tokens=None):
            return {"choices": [{"message": {"content": "from-coro"}}]}

        fa = ensure_chat_client(coro_fn)
        self.assertEqual(fa.complete(MSG).content, "from-coro")
        self.assertEqual(asyncio.run(fa.acomplete(MSG)).content, "from-coro")

    def test_ensure_chat_client_passthrough_and_errors(self):
        c = OpenAICompatClient("m", api_key="k", base_url="http://127.0.0.1:9/v1")
        self.assertIs(ensure_chat_client(c), c)
        with self.assertRaises(TypeError):
            ensure_chat_client(42)
        with self.assertRaises(ValueError):
            ensure_chat_client(None)


class MakeClientTests(unittest.TestCase):
    def setUp(self):
        self.server = MockServer()
        self.models = {"object": "list", "data": [{"id": "whisper-large-v3"}, {"id": "llama-3.1-8b-instant"},
                                                  {"id": "llama-3.3-70b-versatile"}, {"id": "llama-guard-4-12b"}]}
        self.no_proxy = mock.patch("urllib.request.getproxies", return_value={})
        self.no_proxy.start()

    def tearDown(self):
        self.no_proxy.stop()
        self.server.close()

    def env(self, **values):
        return mock.patch.dict(os.environ, values, clear=True)

    def test_no_keys(self):
        with self.env():
            with self.assertRaises(FatalBackendError):
                make_client()

    def test_bad_arguments(self):
        with self.env():
            with self.assertRaises(ValueError):
                make_client("nonsense")
            with self.assertRaises(ValueError):
                make_client("custom")
            with self.assertRaises(ValueError):
                make_client(api_key="unknown-prefix-key")

    def test_groq_from_env_picks_preferred_model(self):
        self.server.push((200, {}, self.models))
        with self.env(GROQ_API_KEY="gsk_aaaaaaaaaaaa", GROQ_API_KEY_2="gsk_bbbbbbbbbbbb",
                      GROQ_BASE_URL=self.server.base_url):
            c = make_client()
        self.assertEqual((c.provider, c.model), ("groq", "llama-3.3-70b-versatile"))
        self.assertEqual(len(c._keys), 2)
        self.assertEqual(self.server.requests[0]["path"], "/v1/models")

    def test_groq_reads_up_to_ten_keys_from_env(self):
        values = {"GROQ_API_KEY" if i == 1 else f"GROQ_API_KEY_{i}": f"gsk_env{i:02d}abcdefgh"
                  for i in range(1, 11)}
        with self.env(GROQ_BASE_URL=self.server.base_url, **values):
            c = make_client("groq", "openai/gpt-oss-120b")
        self.assertEqual(len(c._keys), 10)
        self.assertEqual(self.server.requests, [])

    def test_explicit_model_skips_listing(self):
        with self.env(OPENROUTER_API_KEY="sk-or-v1-xxxxxxxxxxxx", OPENROUTER_BASE_URL=self.server.base_url):
            c = make_client("openrouter", "meta-llama/llama-3.3-70b-instruct")
        self.assertEqual(c.model, "meta-llama/llama-3.3-70b-instruct")
        self.assertEqual(c.extra_headers.get("X-Title"), "dspm-memory")
        self.assertEqual(self.server.requests, [])

    def test_env_model_and_provider(self):
        with self.env(DSPM_PROVIDER="groq", DSPM_MODEL="qwen/qwen3-32b", GROQ_API_KEY="gsk_cccccccccccc",
                      OPENROUTER_API_KEY="sk-or-v1-yyyyyyyyyyyy", GROQ_BASE_URL=self.server.base_url):
            c = make_client()
        self.assertEqual((c.provider, c.model), ("groq", "qwen/qwen3-32b"))

    def test_openrouter_never_guesses_unknown_models(self):
        self.server.push((200, {}, {"data": [{"id": "some/expensive-405b"}]}))
        with self.env(OPENROUTER_API_KEY="sk-or-v1-zzzzzzzzzzzz", OPENROUTER_BASE_URL=self.server.base_url):
            with self.assertRaises(FatalBackendError):
                make_client("openrouter")

    def test_bad_key_detected_at_creation(self):
        self.server.push((401, {}, error_body("Invalid API Key")))
        with self.env(GROQ_API_KEY="gsk_badbadbadbad", GROQ_BASE_URL=self.server.base_url):
            with self.assertRaises(FatalBackendError):
                make_client("groq")

    def test_custom_provider_and_key_prefix(self):
        self.server.push((200, {}, self.models))
        with self.env():
            c = make_client("custom", base_url=self.server.base_url)
        self.assertEqual(c.model, "llama-3.3-70b-versatile")
        self.assertNotIn("authorization", self.server.requests[0]["headers"])
        with self.env(GROQ_BASE_URL=self.server.base_url):
            c2 = make_client(api_key="gsk_prefix_inferred", model="m")
        self.assertEqual(c2.provider, "groq")

    def test_end_to_end_call_through_factory(self):
        self.server.push((200, {}, chat_body("pong")))
        with self.env(GROQ_API_KEY="gsk_eeeeeeeeeeee", GROQ_BASE_URL=self.server.base_url):
            c = make_client("groq", "llama-3.3-70b-versatile")
            self.assertEqual(c.complete(MSG).content, "pong")



class RateLimitBudgetTests(unittest.TestCase):
    """Waits with a provider reset time are bounded by total time, not by max_attempts."""

    def flaky(self, failures, exc_factory):
        state = {"n": 0}

        def fn():
            state["n"] += 1
            if state["n"] <= failures:
                raise exc_factory()
            return "ok"
        return fn, state

    def test_many_short_per_minute_waits_do_not_use_up_attempts(self):
        from dspm.client import RateLimitError, call_with_retries
        slept = []
        policy = RetryPolicy(max_attempts=3, sleep=slept.append)
        fn, state = self.flaky(12, lambda: RateLimitError("tpm", retry_after=4.0))
        self.assertEqual(call_with_retries(fn, policy), "ok")
        self.assertEqual(state["n"], 13)
        self.assertTrue(all(4.0 <= d <= 4.5 for d in slept))

    def test_total_rate_limit_wait_is_capped(self):
        from dspm.client import RateLimitError, call_with_retries
        slept = []
        policy = RetryPolicy(max_rate_limit_wait=20.0, sleep=slept.append)
        fn, _ = self.flaky(100, lambda: RateLimitError("tpm", retry_after=6.0))
        with self.assertRaises(RateLimitError):
            call_with_retries(fn, policy)
        self.assertLessEqual(sum(slept), 20.0)
        self.assertEqual(len(slept), 3)

    def test_long_reset_still_fails_fast(self):
        from dspm.client import RateLimitError, call_with_retries
        policy = RetryPolicy(max_wait=60.0, sleep=lambda d: self.fail("must not wait"))
        fn, _ = self.flaky(1, lambda: RateLimitError("rpd", retry_after=864.0, daily=True))
        with self.assertRaises(RateLimitError):
            call_with_retries(fn, policy)

    def test_errors_without_a_reset_time_still_count_attempts(self):
        from dspm.client import TransientBackendError, call_with_retries
        policy = no_sleep_policy(max_attempts=3)
        fn, state = self.flaky(10, lambda: TransientBackendError("502"))
        with self.assertRaises(TransientBackendError):
            call_with_retries(fn, policy)
        self.assertEqual(state["n"], 3)

    def test_async_follows_the_same_budget(self):
        from dspm.client import RateLimitError, acall_with_retries
        waits = []

        async def fake_sleep(d):
            waits.append(d)
        policy = RetryPolicy(max_attempts=2, async_sleep=fake_sleep)
        state = {"n": 0}

        async def fn():
            state["n"] += 1
            if state["n"] <= 5:
                raise RateLimitError("tpm", retry_after=1.0)
            return "ok"
        self.assertEqual(asyncio.run(acall_with_retries(fn, policy)), "ok")
        self.assertEqual(len(waits), 5)


if __name__ == "__main__":
    unittest.main()
