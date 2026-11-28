"""Pure parser tests; no fake inference service or latency generator."""
import unittest
from real_engine import cached_tokens, generated_choice, prefix_hits


class Measurements(unittest.TestCase):
    def test_first_token_excludes_usage_and_finish_only_events(self):
        self.assertFalse(generated_choice({'usage': {'completion_tokens': 2}, 'choices': []}))
        self.assertFalse(generated_choice({'choices': [{'text': '', 'finish_reason': 'stop'}]}))
        self.assertTrue(generated_choice({'choices': [{'text': '', 'token_ids': [42]}]}))
        self.assertTrue(generated_choice({'choices': [{'text': 'hello'}]}))

    def test_cache_hit_signals(self):
        self.assertEqual(cached_tokens({'prompt_tokens_details': {'cached_tokens': 32}}), 32)
        self.assertIsNone(cached_tokens({'prompt_tokens': 40}))
        self.assertIsNone(cached_tokens({'prompt_tokens_details': None}))
        self.assertEqual(prefix_hits('vllm:prefix_cache_hits_total{model="a"} 32\nvllm:prefix_cache_hits_total{model="b"} 16\n'), 48)
        self.assertIsNone(prefix_hits('unrelated 9'))


if __name__ == '__main__':
    unittest.main()
