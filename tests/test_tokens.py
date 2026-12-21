import os
import unittest
from unittest import mock

import helpers  # noqa: F401  (sets sys.path)
from dspm import tokens
from dspm.tokens import CachedCounter, count_tokens, estimate_tokens, get_default_counter, set_default_counter


class EstimatorTests(unittest.TestCase):
    def test_empty_and_basic(self):
        self.assertEqual(estimate_tokens(""), 0)
        self.assertEqual(estimate_tokens("hello"), 1)
        self.assertEqual(estimate_tokens("hello world"), 2)

    def test_numbers_split_in_groups_of_three(self):
        self.assertEqual(estimate_tokens("123"), 1)
        self.assertEqual(estimate_tokens("1234567"), 3)

    def test_contractions_counted_once(self):
        self.assertEqual(estimate_tokens("don't"), estimate_tokens("don") + 1)

    def test_long_words_cost_more(self):
        self.assertGreater(estimate_tokens("internationalization"), estimate_tokens("national"))

    def test_non_ascii_is_conservative(self):
        hindi = "मरीज़ को पेनिसिलिन से एलर्जी है"
        self.assertGreaterEqual(estimate_tokens(hindi), len(hindi.split()))

    def test_deterministic_and_non_negative(self):
        samples = ["", " ", "\n\n", "a.b,c;d", "🙂🙂", "x" * 500, "[CON] Max fee 0.5%."]
        for s in samples:
            n = estimate_tokens(s)
            self.assertGreaterEqual(n, 0)
            self.assertEqual(n, estimate_tokens(s))

    def test_roughly_cl100k_scale(self):
        text = "The quick brown fox jumps over the lazy dog. " * 10
        n = estimate_tokens(text)
        self.assertTrue(90 <= n <= 140, n)   # cl100k gives 100


class DefaultCounterTests(unittest.TestCase):
    def tearDown(self):
        set_default_counter(None)

    def test_override_and_reset(self):
        set_default_counter(lambda s: 7)
        self.assertEqual(count_tokens("anything"), 7)
        set_default_counter(None)
        self.assertIsNotNone(get_default_counter())

    def test_env_forces_estimator(self):
        with mock.patch.dict(os.environ, {"DSPM_TOKENIZER": "estimate"}):
            self.assertIsNone(tokens._load_tiktoken())
            set_default_counter(None)
            self.assertIs(get_default_counter(), estimate_tokens)

    def test_count_tokens_handles_none(self):
        self.assertEqual(count_tokens(None), 0)


class CachedCounterTests(unittest.TestCase):
    def test_cache_hits(self):
        calls = []

        def counter(s):
            calls.append(s)
            return len(s)

        c = CachedCounter(counter, maxsize=2)
        self.assertEqual(c("abc"), 3)
        self.assertEqual(c("abc"), 3)
        self.assertEqual(calls, ["abc"])
        c("d"), c("ef"), c("abc")
        self.assertEqual(calls.count("abc"), 2)   # evicted then recounted

    def test_negative_count_rejected(self):
        with self.assertRaises(ValueError):
            CachedCounter(lambda s: -1)("x")


if __name__ == "__main__":
    unittest.main()
