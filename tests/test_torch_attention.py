"""Regression tests for paged cache writes and attention-layer dispatch."""

import ast
import math
import unittest
from pathlib import Path
from unittest import mock

import torch

from illm.layers.attention import Attention, store_kvcache
from illm.layers.paged_attention import (
    paged_decode_attention_reference,
    paged_prefill_attention,
)
from illm.utils.context import Context, use_context


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class TorchAttentionTests(unittest.TestCase):

    def test_store_kvcache_writes_flat_physical_page_addresses(self):
        key = torch.arange(24, dtype=torch.float64).reshape(4, 2, 3)
        value = key + 100
        k_cache = torch.full((2, 3, 2, 3), -7.0, dtype=torch.float64)
        v_cache = torch.full((2, 3, 2, 3), -11.0, dtype=torch.float64)

        store_kvcache(
            key,
            value,
            k_cache,
            v_cache,
            torch.tensor([0, 2, 4, 5], dtype=torch.int32),
        )

        flat_k_cache = k_cache.flatten(0, 1)
        flat_v_cache = v_cache.flatten(0, 1)
        for destination, source in zip((0, 2, 4, 5), range(4)):
            self.assertTrue(
                torch.equal(flat_k_cache[destination], key[source])
            )
            self.assertTrue(
                torch.equal(flat_v_cache[destination], value[source])
            )
        untouched = torch.tensor([1, 3])
        self.assertTrue(torch.all(flat_k_cache[untouched] == -7))
        self.assertTrue(torch.all(flat_v_cache[untouched] == -11))

    def test_attention_forward_requires_initialized_kv_cache(self):
        attention = Attention(num_heads=2, head_dim=3, scale=1.0, num_kv_heads=1)
        query = torch.zeros(1, 2, 3)
        key = torch.zeros(1, 1, 3)
        value = torch.zeros_like(key)
        context = Context(
            is_prefill=True,
            slot_mapping=torch.tensor([0], dtype=torch.int32),
            block_tables=torch.tensor([[0]], dtype=torch.int32),
            query_lengths=(1,),
            sequence_lengths=(1,),
        )
        with use_context(context):
            with self.assertRaises(RuntimeError):
                attention(query, key, value)

    def test_paged_prefill_forward_stores_rows_and_follows_block_tables(self):
        generator = torch.Generator().manual_seed(2026)
        num_heads = 4
        num_kv_heads = 2
        head_dim = 3
        block_size = 2
        scale = 1 / math.sqrt(head_dim)
        query_lengths = (2, 3)
        sequence_lengths = (2, 3)
        total_tokens = sum(query_lengths)
        query = torch.randn(
            total_tokens,
            num_heads,
            head_dim,
            generator=generator,
            dtype=torch.float64,
        )
        key = torch.randn(
            total_tokens,
            num_kv_heads,
            head_dim,
            generator=generator,
            dtype=torch.float64,
        )
        value = torch.randn(
            total_tokens,
            num_kv_heads,
            head_dim,
            generator=generator,
            dtype=torch.float64,
        )
        block_tables = torch.tensor(
            [[3, -1], [1, 2]],
            dtype=torch.int32,
        )
        slot_mapping = torch.tensor(
            [6, 7, 2, 3, 4],
            dtype=torch.int32,
        )

        attention = Attention(num_heads, head_dim, scale, num_kv_heads)
        attention.k_cache = torch.zeros(
            4,
            block_size,
            num_kv_heads,
            head_dim,
            dtype=query.dtype,
        )
        attention.v_cache = torch.zeros_like(attention.k_cache)
        expected_k_cache = attention.k_cache.clone()
        expected_v_cache = attention.v_cache.clone()
        store_kvcache(
            key,
            value,
            expected_k_cache,
            expected_v_cache,
            slot_mapping,
        )
        expected = paged_prefill_attention(
            query,
            expected_k_cache,
            expected_v_cache,
            block_tables,
            query_lengths,
            sequence_lengths,
            scale,
        )
        context = Context(
            is_prefill=True,
            slot_mapping=slot_mapping,
            block_tables=block_tables,
            query_lengths=query_lengths,
            sequence_lengths=sequence_lengths,
        )

        with use_context(context):
            actual = attention(query, key, value)

        self.assertTrue(
            torch.allclose(actual, expected, atol=1e-10, rtol=1e-10)
        )
        self.assertTrue(torch.equal(attention.k_cache, expected_k_cache))
        self.assertTrue(torch.equal(attention.v_cache, expected_v_cache))

    def test_eager_helpers_never_dispatch_to_pytorch_sdpa(self):
        query = torch.tensor(
            [
                [[1.0, 0.0], [0.0, 1.0]],
                [[0.5, 0.5], [1.0, -1.0]],
            ],
            dtype=torch.float64,
        )
        cache_k = torch.tensor(
            [[[[1.0, 0.0]], [[0.0, 1.0]]]],
            dtype=torch.float64,
        )
        cache_v = cache_k + 1
        block_tables = torch.tensor([[0]], dtype=torch.int32)
        lengths = torch.tensor([2], dtype=torch.int32)

        with mock.patch(
            "torch.nn.functional.scaled_dot_product_attention",
            side_effect=AssertionError("SDPA must not be called"),
        ):
            prefill = paged_prefill_attention(
                query,
                cache_k,
                cache_v,
                block_tables,
                [2],
                [2],
                1 / math.sqrt(2),
            )
            decode = paged_decode_attention_reference(
                query[-1:],
                cache_k,
                cache_v,
                block_tables,
                lengths,
                1 / math.sqrt(2),
            )

        self.assertEqual(prefill.shape, query.shape)
        self.assertEqual(decode.shape, query[-1:].shape)
        self.assertEqual(prefill.dtype, query.dtype)
        self.assertEqual(decode.dtype, query.dtype)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
class PagedAttentionCudaIntegrationTests(unittest.TestCase):

    def test_attention_decode_dispatch_matches_eager_paged_reference(self):
        torch.manual_seed(2026)
        num_heads = 4
        num_kv_heads = 2
        head_dim = 8
        block_size = 4
        scale = 1 / math.sqrt(head_dim)
        query = torch.randn(
            2,
            num_heads,
            head_dim,
            device="cuda",
            dtype=torch.bfloat16,
        )
        current_k = torch.randn(
            2,
            num_kv_heads,
            head_dim,
            device="cuda",
            dtype=torch.bfloat16,
        )
        current_v = torch.randn_like(current_k)
        k_cache = torch.randn(
            6,
            block_size,
            num_kv_heads,
            head_dim,
            device="cuda",
            dtype=torch.bfloat16,
        )
        v_cache = torch.randn_like(k_cache)
        block_tables = torch.tensor(
            [[3, -1], [4, 0]],
            device="cuda",
            dtype=torch.int32,
        )
        context_lengths = torch.tensor(
            [3, 6],
            device="cuda",
            dtype=torch.int32,
        )
        slot_mapping = torch.tensor(
            [3 * block_size + 2, 1],
            device="cuda",
            dtype=torch.int32,
        )

        expected_k_cache = k_cache.clone()
        expected_v_cache = v_cache.clone()
        store_kvcache(
            current_k,
            current_v,
            expected_k_cache,
            expected_v_cache,
            slot_mapping,
        )
        expected = paged_decode_attention_reference(
            query,
            expected_k_cache,
            expected_v_cache,
            block_tables,
            context_lengths,
            scale,
        )
        attention = Attention(num_heads, head_dim, scale, num_kv_heads).cuda()
        attention.k_cache = k_cache
        attention.v_cache = v_cache
        context = Context(
            is_prefill=False,
            slot_mapping=slot_mapping,
            block_tables=block_tables,
            context_lengths=context_lengths,
            query_lengths=(1, 1),
            sequence_lengths=(3, 6),
        )

        with use_context(context):
            actual = attention(query, current_k, current_v)
        torch.cuda.synchronize()

        self.assertTrue(torch.isfinite(actual).all())
        self.assertTrue(
            torch.allclose(actual, expected, atol=0.04, rtol=0.04),
            msg=(
                "maximum error: "
                f"{(actual.float() - expected.float()).abs().max().item()}"
            ),
        )
        self.assertTrue(torch.equal(attention.k_cache, expected_k_cache))
        self.assertTrue(torch.equal(attention.v_cache, expected_v_cache))


def dotted_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Call):
        return dotted_name(node.func)
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = dotted_name(node.value)
        return f"{parent}.{node.attr}" if parent else node.attr
    return None


class SourceAuditTests(unittest.TestCase):

    def test_runtime_has_no_disallowed_attention_dependencies(self):
        violations: list[str] = []
        forbidden_attention_apis = (
            "scaled_dot_product_attention",
            "_scaled_dot_product",
            "SDPBackend",
            "sdpa_kernel",
            "MultiheadAttention",
            "multi_head_attention_forward",
            "flex_attention",
            "flash_attention",
            "efficient_attention",
        )
        for path in sorted((PROJECT_ROOT / "illm").rglob("*.py")):
            tree = ast.parse(path.read_text(), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    imported = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom):
                    module = node.module or ""
                    imported = [
                        f"{module}.{alias.name}" for alias in node.names
                    ]
                else:
                    imported = []
                line_number = getattr(node, "lineno", 0)
                for name in imported:
                    if any(api in name for api in forbidden_attention_apis):
                        violations.append(
                            f"{path.relative_to(PROJECT_ROOT)}:{line_number} "
                            f"imports forbidden attention API {name}"
                        )
                    if name == "flash_attn" or name.startswith("flash_attn."):
                        violations.append(
                            f"{path.relative_to(PROJECT_ROOT)}:{line_number} "
                            f"imports {name}"
                        )
                    if (
                        name.startswith("transformers.")
                        and "finegrained_fp8" in name
                    ):
                        violations.append(
                            f"{path.relative_to(PROJECT_ROOT)}:{line_number} "
                            f"imports {name}"
                        )
                if isinstance(
                    node,
                    (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef),
                ):
                    for decorator in node.decorator_list:
                        if dotted_name(decorator) == "torch.compile":
                            violations.append(
                                f"{path.relative_to(PROJECT_ROOT)}:"
                                f"{decorator.lineno} uses @torch.compile"
                            )
                if isinstance(node, ast.Call):
                    called = dotted_name(node)
                    if called and any(
                        api in called for api in forbidden_attention_apis
                    ):
                        violations.append(
                            f"{path.relative_to(PROJECT_ROOT)}:{node.lineno} "
                            f"calls forbidden attention API {called}"
                        )

        self.assertEqual(violations, [], "\n" + "\n".join(violations))


if __name__ == "__main__":
    unittest.main()
