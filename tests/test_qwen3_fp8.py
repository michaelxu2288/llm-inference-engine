import tempfile
import unittest
from pathlib import Path

import torch
from transformers import Qwen3Config, Qwen3MoeConfig

from illm.layers.linear import (
    QKVLinear,
    block_fp8_linear,
    fp8_quantization_config,
)
from illm.layers.moe import FusedMoE, grouped_block_fp8_linear, route_tokens
from illm.models.qwen3 import (
    Qwen3ForCausalLM,
    Qwen3MoeDecoderLayer,
    Qwen3MoeForCausalLM,
    create_qwen3_model,
)
from illm.utils.loader import load_checkpoint_tensor, load_model


FP8_CONFIG = {
    "quant_method": "fp8",
    "activation_scheme": "dynamic",
    "fmt": "e4m3",
    "weight_block_size": [128, 128],
}


def tiny_moe_config() -> Qwen3MoeConfig:
    return Qwen3MoeConfig(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=1,
        num_attention_heads=1,
        num_key_value_heads=1,
        head_dim=128,
        max_position_embeddings=128,
        moe_intermediate_size=128,
        num_experts=4,
        num_experts_per_tok=2,
        norm_topk_prob=True,
        attention_bias=False,
        tie_word_embeddings=False,
        quantization_config=FP8_CONFIG,
    )


class FineGrainedFP8LinearTests(unittest.TestCase):

    def test_qkv_checkpoint_shapes_pack_on_block_boundaries(self):
        layer = QKVLinear(
            hidden_size=2048,
            head_size=128,
            num_heads=32,
            num_kv_heads=4,
            quant_config=FP8_CONFIG,
        )
        self.assertEqual(tuple(layer.weight.shape), (5120, 2048))
        self.assertEqual(layer.weight.dtype, torch.float8_e4m3fn)
        weight_scale_inv = layer.weight_scale_inv
        self.assertIsNotNone(weight_scale_inv)
        assert weight_scale_inv is not None
        self.assertEqual(tuple(weight_scale_inv.shape), (40, 16))
        self.assertEqual(weight_scale_inv.dtype, torch.float32)

        q_scale = torch.full((32, 16), 1.0)
        k_scale = torch.full((4, 16), 2.0)
        v_scale = torch.full((4, 16), 3.0)
        layer.weight_loader(weight_scale_inv, q_scale, "q")
        layer.weight_loader(weight_scale_inv, k_scale, "k")
        layer.weight_loader(weight_scale_inv, v_scale, "v")
        self.assertTrue(torch.equal(weight_scale_inv[:32], q_scale))
        self.assertTrue(torch.equal(weight_scale_inv[32:36], k_scale))
        self.assertTrue(torch.equal(weight_scale_inv[36:], v_scale))

    def test_rejects_quantization_formats_that_would_corrupt_logits(self):
        config = tiny_moe_config()
        config.quantization_config = {"quant_method": "awq"}
        with self.assertRaisesRegex(ValueError, "only fine-grained FP8"):
            fp8_quantization_config(config)
        config.quantization_config = {
            **FP8_CONFIG,
            "weight_block_size": [64, 128],
        }
        with self.assertRaisesRegex(ValueError, "128x128"):
            fp8_quantization_config(config)


class FineGrainedFP8CudaTests(unittest.TestCase):

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_single_row_decode_scale_has_native_scaled_mm_layout(self):
        if torch.cuda.get_device_capability() < (8, 9):
            self.skipTest("FP8 scaled matrix multiplication requires SM 8.9+")
        generator = torch.Generator(device="cuda").manual_seed(2026)
        x = torch.randn(
            1,
            256,
            generator=generator,
            device="cuda",
            dtype=torch.bfloat16,
        )
        weight = torch.randn(
            128,
            256,
            generator=generator,
            device="cuda",
            dtype=torch.bfloat16,
        ).to(torch.float8_e4m3fn)
        scales = torch.ones(1, 2, device="cuda", dtype=torch.float32)

        output = block_fp8_linear(x, weight, scales)

        self.assertEqual(tuple(output.shape), (1, 128))
        self.assertEqual(output.dtype, torch.bfloat16)
        self.assertTrue(torch.isfinite(output).all().item())


class Qwen3MoeTests(unittest.TestCase):

    def test_factory_keeps_dense_qwen3_support_and_selects_moe(self):
        dense_config = Qwen3Config(
            vocab_size=256,
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=1,
            num_attention_heads=1,
            num_key_value_heads=1,
            head_dim=128,
            max_position_embeddings=128,
            attention_bias=False,
            tie_word_embeddings=False,
        )
        self.assertIsInstance(create_qwen3_model(dense_config), Qwen3ForCausalLM)
        self.assertIsInstance(
            create_qwen3_model(tiny_moe_config()), Qwen3MoeForCausalLM
        )

    def test_stacked_expert_layout_matches_official_checkpoint(self):
        moe = FusedMoE(128, 128, num_experts=4, top_k=2, normalize=True)
        self.assertEqual(tuple(moe.gate_up_proj.shape), (4, 256, 128))
        self.assertEqual(tuple(moe.gate_up_proj_scale_inv.shape), (4, 2, 1))
        self.assertEqual(tuple(moe.down_proj.shape), (4, 128, 128))
        self.assertEqual(tuple(moe.down_proj_scale_inv.shape), (4, 1, 1))

        gate = torch.full((128, 128), 1.0, dtype=torch.float8_e4m3fn)
        up = torch.full((128, 128), 2.0, dtype=torch.float8_e4m3fn)
        gate_scale = torch.full((1, 1), 3.0)
        up_scale = torch.full((1, 1), 4.0)
        moe.load_expert_weight(2, "gate_proj", "weight", gate)
        moe.load_expert_weight(2, "up_proj", "weight", up)
        moe.load_expert_weight(2, "gate_proj", "weight_scale_inv", gate_scale)
        moe.load_expert_weight(2, "up_proj", "weight_scale_inv", up_scale)
        self.assertTrue(torch.equal(moe.gate_up_proj[2, :128], gate))
        self.assertTrue(torch.equal(moe.gate_up_proj[2, 128:], up))
        self.assertTrue(
            torch.equal(moe.gate_up_proj_scale_inv[2, :1], gate_scale)
        )
        self.assertTrue(
            torch.equal(moe.gate_up_proj_scale_inv[2, 1:], up_scale)
        )
        moe.prepare_expanded_scales()
        gate_up_scales = moe._gate_up_expanded_scales
        down_scales = moe._down_expanded_scales
        self.assertIsNotNone(gate_up_scales)
        self.assertIsNotNone(down_scales)
        assert gate_up_scales is not None and down_scales is not None
        self.assertEqual(tuple(gate_up_scales.shape), (1, 4, 256))
        self.assertEqual(tuple(down_scales.shape), (1, 4, 128))
        moe.load_expert_weight(2, "gate_proj", "weight_scale_inv", gate_scale)
        self.assertIsNone(moe._gate_up_expanded_scales)

    def test_routing_is_normalized_grouped_and_preserves_empty_experts(self):
        logits = torch.tensor(
            [
                [4.0, 1.0, 3.0, 0.0],
                [0.0, 5.0, 1.0, 4.0],
            ],
            dtype=torch.bfloat16,
        )
        tokens, weights, offsets, restore = route_tokens(
            logits, top_k=2, normalize=True
        )
        self.assertEqual(tokens.tolist(), [0, 1, 0, 1])
        self.assertEqual(offsets.tolist(), [1, 2, 3, 4])
        self.assertEqual(restore.tolist(), [0, 2, 1, 3])
        per_token = torch.zeros(2)
        per_token.index_add_(0, tokens, weights.float())
        self.assertTrue(torch.allclose(per_token, torch.ones(2), atol=2e-3))

        sparse_logits = torch.tensor([[4.0, 3.0, 0.0, -1.0]])
        _, _, sparse_offsets, _ = route_tokens(
            sparse_logits, top_k=1, normalize=True
        )
        self.assertEqual(sparse_offsets.tolist(), [1, 1, 1, 1])

    def test_cpu_execution_fails_instead_of_silently_dequantizing(self):
        x = torch.zeros(1, 128, dtype=torch.bfloat16)
        weight = torch.zeros(4, 128, 128, dtype=torch.float8_e4m3fn)
        scales = torch.ones(4, 1, 1)
        offsets = torch.tensor([1, 1, 1, 1], dtype=torch.int32)
        with self.assertRaisesRegex(RuntimeError, "requires a CUDA tensor"):
            grouped_block_fp8_linear(x, weight, scales, offsets)


class Qwen3CheckpointLoaderTests(unittest.TestCase):

    def test_exact_attention_and_expert_names_load_into_packed_parameters(self):
        model = create_qwen3_model(tiny_moe_config())
        self.assertIsInstance(model, Qwen3MoeForCausalLM)
        assert isinstance(model, Qwen3MoeForCausalLM)
        layer = model.model.layers[0]
        self.assertIsInstance(layer, Qwen3MoeDecoderLayer)
        assert isinstance(layer, Qwen3MoeDecoderLayer)
        self.assertIsInstance(layer.mlp, FusedMoE)
        assert isinstance(layer.mlp, FusedMoE)

        q = torch.full((128, 128), 1.0, dtype=torch.float8_e4m3fn)
        k = torch.full((128, 128), 2.0, dtype=torch.float8_e4m3fn)
        v = torch.full((128, 128), 3.0, dtype=torch.float8_e4m3fn)
        for name, tensor in (("q_proj", q), ("k_proj", k), ("v_proj", v)):
            load_checkpoint_tensor(
                model,
                f"model.layers.0.self_attn.{name}.weight",
                tensor,
            )
        self.assertTrue(torch.equal(layer.self_attn.qkv_proj.weight[:128], q))
        self.assertTrue(torch.equal(layer.self_attn.qkv_proj.weight[128:256], k))
        self.assertTrue(torch.equal(layer.self_attn.qkv_proj.weight[256:], v))

        expert_gate = torch.full((128, 128), 4.0, dtype=torch.float8_e4m3fn)
        expert_scale = torch.full((1, 1), 0.25)
        load_checkpoint_tensor(
            model,
            "model.layers.0.mlp.experts.3.gate_proj.weight",
            expert_gate,
        )
        load_checkpoint_tensor(
            model,
            "model.layers.0.mlp.experts.3.gate_proj.weight_scale_inv",
            expert_scale,
        )
        self.assertTrue(torch.equal(layer.mlp.gate_up_proj[3, :128], expert_gate))
        self.assertTrue(
            torch.equal(layer.mlp.gate_up_proj_scale_inv[3, :1], expert_scale)
        )

    def test_missing_checkpoint_is_an_error(self):
        model = create_qwen3_model(tiny_moe_config())
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(FileNotFoundError, "no .safetensors"):
                load_model(model, directory)
        with self.assertRaisesRegex(KeyError, "no model parameter"):
            load_checkpoint_tensor(model, "model.not_a_parameter", torch.ones(1))


if __name__ == "__main__":
    unittest.main()
