import unittest
from types import SimpleNamespace
from typing import Any, cast

import torch

from illm.engine.model_runner import ModelRunner
from illm.layers.attention import Attention


class _FakeModel:
    def __init__(self, layers):
        self.layers = layers

    def modules(self):
        return iter(self.layers)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
class ModelRunnerCudaPublicTests(unittest.TestCase):

    def test_init_kv_cache_uses_cuda_and_attaches_layer_views(self):
        """Exercise the real CUDA allocator without loading model weights."""

        torch.cuda.current_device()
        torch.cuda.empty_cache()

        dtype = torch.float16
        num_layers = 2
        num_blocks = 11
        block_size = 16
        num_kv_heads = 2
        head_dim = 4
        hf_config = SimpleNamespace(
            num_hidden_layers=num_layers,
            num_key_value_heads=num_kv_heads,
            num_attention_heads=4,
            hidden_size=16,
            head_dim=head_dim,
            dtype=dtype,
        )
        config = SimpleNamespace(
            hf_config=hf_config,
            num_kv_blocks=num_blocks,
        )
        layers = [
            Attention(4, head_dim, head_dim ** -0.5, num_kv_heads)
            for _ in range(num_layers)
        ]
        runner = cast(Any, object.__new__(ModelRunner))
        runner.config = config
        runner.block_size = block_size
        runner.model = _FakeModel(layers)
        runner.kv_cache = None
        try:
            runner.init_kv_cache()
            kv_cache = runner.kv_cache
            self.assertIsNotNone(kv_cache)
            assert kv_cache is not None

            self.assertTrue(kv_cache.is_cuda)
            self.assertEqual(
                kv_cache.device.index,
                torch.cuda.current_device(),
            )
            self.assertEqual(kv_cache.dtype, dtype)
            self.assertEqual(
                tuple(kv_cache.shape),
                (
                    2,
                    num_layers,
                    num_blocks,
                    block_size,
                    num_kv_heads,
                    head_dim,
                ),
            )

            expected_layer_shape = (
                num_blocks,
                block_size,
                num_kv_heads,
                head_dim,
            )
            for layer_id, layer in enumerate(layers):
                self.assertIsNotNone(layer.k_cache)
                self.assertIsNotNone(layer.v_cache)
                assert layer.k_cache is not None
                assert layer.v_cache is not None
                self.assertTrue(layer.k_cache.is_cuda)
                self.assertTrue(layer.v_cache.is_cuda)
                self.assertEqual(tuple(layer.k_cache.shape), expected_layer_shape)
                self.assertEqual(tuple(layer.v_cache.shape), expected_layer_shape)
                self.assertEqual(
                    layer.k_cache.data_ptr(),
                    kv_cache[0, layer_id].data_ptr(),
                )
                self.assertEqual(
                    layer.v_cache.data_ptr(),
                    kv_cache[1, layer_id].data_ptr(),
                )
        finally:
            for layer in layers:
                layer.k_cache = None
                layer.v_cache = None
            runner.kv_cache = None
            torch.cuda.empty_cache()


if __name__ == "__main__":
    unittest.main()
