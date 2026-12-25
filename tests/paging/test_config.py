"""Checks for the paged-cache configuration."""

from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from transformers import Qwen3Config

from illm.config import Config


class ProvidedConfigTests(unittest.TestCase):
    def make_config(self, **kwargs):
        model_config = Qwen3Config(max_position_embeddings=64)
        with TemporaryDirectory() as model, patch(
            "illm.config.AutoConfig.from_pretrained", return_value=model_config
        ):
            return Config(model, **kwargs)

    def test_default_capacity_and_small_prefill_budget_are_independent(self):
        config = self.make_config(
            max_model_len=33, max_num_seqs=3, block_size=16,
            max_num_batched_tokens=2,
        )
        self.assertEqual(config.num_kv_blocks, 9)
        self.assertEqual(config.max_num_batched_tokens, 2)
        self.assertTrue(config.enable_prefix_caching)

    def test_explicit_capacity_and_block_size_are_checked(self):
        for block_size in (0, 3, 128):
            with self.subTest(block_size=block_size), self.assertRaises(ValueError):
                self.make_config(block_size=block_size)
        with self.assertRaises(ValueError):
            self.make_config(max_model_len=33, block_size=16, num_kv_blocks=2)
        config = self.make_config(
            max_model_len=33, max_num_seqs=10, block_size=16,
            num_kv_blocks=3, enable_prefix_caching=False,
        )
        self.assertEqual(config.num_kv_blocks, 3)
        self.assertFalse(config.enable_prefix_caching)


if __name__ == "__main__":
    unittest.main()
