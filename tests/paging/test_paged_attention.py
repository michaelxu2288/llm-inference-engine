import math
import unittest

import torch

from illm.layers.paged_attention import (
    paged_decode_attention,
    paged_decode_attention_reference,
    paged_prefill_attention,
)


def _logical_row(
    cache: torch.Tensor,
    block_table: torch.Tensor,
    logical_position: int,
    kv_head: int,
) -> torch.Tensor:
    """Read one row by spelling out the logical-to-physical translation."""

    block_size = cache.shape[1]
    physical_block = int(block_table[logical_position // block_size].item())
    return cache[physical_block, logical_position % block_size, kv_head]


def _scalar_decode_reference(
    query: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_tables: torch.Tensor,
    context_lengths: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Slow scalar-loop oracle independent from the implementation helper."""

    output = torch.empty_like(query)
    group_size = query.shape[1] // k_cache.shape[2]
    for request in range(query.shape[0]):
        length = int(context_lengths[request].item())
        for query_head in range(query.shape[1]):
            kv_head = query_head // group_size
            keys = torch.stack(
                [
                    _logical_row(
                        k_cache, block_tables[request], position, kv_head
                    )
                    for position in range(length)
                ]
            )
            values = torch.stack(
                [
                    _logical_row(
                        v_cache, block_tables[request], position, kv_head
                    )
                    for position in range(length)
                ]
            )
            scores = torch.mv(keys, query[request, query_head]) * scale
            output[request, query_head] = torch.softmax(scores, dim=0) @ values
    return output


def _scalar_chunked_prefill_reference(
    query: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_tables: torch.Tensor,
    query_lengths: list[int],
    sequence_lengths: list[int],
    scale: float,
) -> torch.Tensor:
    """Scalar oracle for packed chunks at nonzero causal offsets."""

    output = torch.empty_like(query)
    group_size = query.shape[1] // k_cache.shape[2]
    packed_start = 0
    for request, (query_length, sequence_length) in enumerate(
        zip(query_lengths, sequence_lengths)
    ):
        prefix_length = sequence_length - query_length
        for chunk_position in range(query_length):
            absolute_position = prefix_length + chunk_position
            packed_position = packed_start + chunk_position
            for query_head in range(query.shape[1]):
                kv_head = query_head // group_size
                keys = torch.stack(
                    [
                        _logical_row(
                            k_cache, block_tables[request], position, kv_head
                        )
                        for position in range(absolute_position + 1)
                    ]
                )
                values = torch.stack(
                    [
                        _logical_row(
                            v_cache, block_tables[request], position, kv_head
                        )
                        for position in range(absolute_position + 1)
                    ]
                )
                dtype = torch.float64 if query.dtype == torch.float64 else torch.float32
                scores = torch.mv(keys.to(dtype), query[packed_position, query_head].to(dtype)) * scale
                output[packed_position, query_head] = (
                    torch.softmax(scores, dim=0) @ values.to(dtype)
                )
        packed_start += query_length
    return output


class PagedAttentionEagerTests(unittest.TestCase):
    def test_decode_follows_fragmented_and_shared_page_tables_with_gqa(self):
        generator = torch.Generator().manual_seed(4982)
        block_size = 4
        num_physical_blocks = 9
        num_query_heads = 6
        num_kv_heads = 2
        head_dim = 5
        scale = 1 / math.sqrt(head_dim)
        query = torch.randn(
            3, num_query_heads, head_dim, generator=generator, dtype=torch.float64
        )
        k_cache = torch.randn(
            num_physical_blocks,
            block_size,
            num_kv_heads,
            head_dim,
            generator=generator,
            dtype=torch.float64,
        )
        v_cache = torch.randn(
            num_physical_blocks,
            block_size,
            num_kv_heads,
            head_dim,
            generator=generator,
            dtype=torch.float64,
        )
        # Requests 0 and 1 share physical block 7. Their later pages are
        # intentionally fragmented and do not follow numeric order.
        block_tables = torch.tensor(
            [[7, 1, 8, -1], [7, 5, 2, 6], [3, 0, -1, -1]], dtype=torch.int64
        )
        context_lengths = torch.tensor([7, 10, 4], dtype=torch.int64)

        expected = _scalar_decode_reference(
            query, k_cache, v_cache, block_tables, context_lengths, scale
        )
        actual = paged_decode_attention_reference(
            query, k_cache, v_cache, block_tables, context_lengths, scale
        )

        self.assertTrue(torch.allclose(actual, expected, atol=1e-11, rtol=1e-11))

    def test_chunked_prefill_uses_total_length_to_set_causal_offset(self):
        generator = torch.Generator().manual_seed(1225)
        block_size = 2
        num_query_heads = 4
        num_kv_heads = 2
        head_dim = 4
        query_lengths = [2, 3, 1]
        sequence_lengths = [5, 3, 6]
        scale = 1 / math.sqrt(head_dim)
        query = torch.randn(
            sum(query_lengths),
            num_query_heads,
            head_dim,
            generator=generator,
            dtype=torch.float64,
        )
        k_cache = torch.randn(
            10,
            block_size,
            num_kv_heads,
            head_dim,
            generator=generator,
            dtype=torch.float64,
        )
        v_cache = torch.randn(
            10,
            block_size,
            num_kv_heads,
            head_dim,
            generator=generator,
            dtype=torch.float64,
        )
        # The first block is shared, and every row is fragmented. Unused
        # entries are invalid sentinels to ensure validation ignores them.
        block_tables = torch.tensor(
            [[8, 1, 6, -1], [8, 4, -1, -1], [2, 9, 0, -1]],
            dtype=torch.int32,
        )

        expected = _scalar_chunked_prefill_reference(
            query,
            k_cache,
            v_cache,
            block_tables,
            query_lengths,
            sequence_lengths,
            scale,
        )
        actual = paged_prefill_attention(
            query,
            k_cache,
            v_cache,
            block_tables,
            query_lengths,
            sequence_lengths,
            scale,
        )

        self.assertTrue(torch.allclose(actual, expected, atol=1e-11, rtol=1e-11))

    def test_prefill_full_prompt_is_the_zero_prefix_special_case(self):
        query = torch.tensor(
            [[[1.0, 0.0]], [[0.0, 1.0]], [[1.0, 1.0]]], dtype=torch.float64
        )
        k_cache = torch.tensor(
            [[[[1.0, 0.0]], [[0.0, 1.0]]], [[[1.0, 1.0]], [[99.0, 99.0]]]],
            dtype=torch.float64,
        )
        v_cache = k_cache * 2
        block_tables = torch.tensor([[0, 1]], dtype=torch.int64)
        actual = paged_prefill_attention(
            query, k_cache, v_cache, block_tables, [3], [3], 1.0
        )
        expected = _scalar_chunked_prefill_reference(
            query, k_cache, v_cache, block_tables, [3], [3], 1.0
        )
        self.assertTrue(torch.allclose(actual, expected, atol=1e-12, rtol=1e-12))

    def test_unused_sentinels_are_allowed_but_used_invalid_pages_are_rejected(self):
        query = torch.zeros(1, 2, 3)
        k_cache = torch.zeros(2, 2, 1, 3)
        v_cache = torch.zeros_like(k_cache)
        lengths = torch.tensor([2])

        paged_decode_attention_reference(
            query,
            k_cache,
            v_cache,
            torch.tensor([[1, -1]]),
            lengths,
            1.0,
        )
        with self.assertRaisesRegex(ValueError, "outside the physical KV cache"):
            paged_decode_attention_reference(
                query,
                k_cache,
                v_cache,
                torch.tensor([[-1, 0]]),
                lengths,
                1.0,
            )

    def test_prefill_rejects_inconsistent_host_metadata(self):
        query = torch.zeros(2, 2, 4)
        cache = torch.zeros(2, 2, 1, 4)
        tables = torch.tensor([[0], [1]], dtype=torch.int32)
        cases = [
            ([1, 1], [1], "same batch"),
            ([2, 1], [2, 1], "packed query"),
            ([1, 1], [0, 1], "shorter than its chunk"),
        ]
        for chunks, totals, message in cases:
            with self.subTest(chunks=chunks, totals=totals):
                with self.assertRaisesRegex(ValueError, message):
                    paged_prefill_attention(
                        query, cache, cache, tables, chunks, totals, 1.0
                    )

    def test_triton_entrypoint_has_no_cpu_fallback(self):
        query = torch.zeros(1, 2, 4)
        cache = torch.zeros(1, 2, 1, 4)
        tables = torch.tensor([[0]], dtype=torch.int32)
        lengths = torch.tensor([1], dtype=torch.int32)
        with self.assertRaisesRegex(ValueError, "requires CUDA"):
            paged_decode_attention(
                query, cache, cache, tables, lengths, scale=0.5
            )


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for Triton tests")
class PagedAttentionTritonTests(unittest.TestCase):
    def test_bfloat16_chunked_prefill_matches_float32_reference(self):
        generator = torch.Generator(device="cuda").manual_seed(49820)
        query_lengths = [5, 4]
        sequence_lengths = [19, 9]
        query = torch.randn(
            sum(query_lengths),
            32,
            128,
            device="cuda",
            dtype=torch.bfloat16,
            generator=generator,
        )
        k_cache = torch.randn(
            8,
            16,
            4,
            128,
            device="cuda",
            dtype=torch.bfloat16,
            generator=generator,
        )
        v_cache = torch.randn(
            8,
            16,
            4,
            128,
            device="cuda",
            dtype=torch.bfloat16,
            generator=generator,
        )
        block_tables = torch.tensor(
            [[7, 2], [7, 3]],
            device="cuda",
            dtype=torch.int32,
        )
        scale = 1 / math.sqrt(128)

        expected = _scalar_chunked_prefill_reference(
            query,
            k_cache,
            v_cache,
            block_tables,
            query_lengths,
            sequence_lengths,
            scale,
        )
        actual = paged_prefill_attention(
            query,
            k_cache,
            v_cache,
            block_tables,
            query_lengths,
            sequence_lengths,
            scale,
        )

        self.assertTrue(torch.allclose(actual, expected, atol=3e-2, rtol=3e-2))

    def _compare_kernel(
        self,
        *,
        dtype: torch.dtype,
        context_lengths: list[int],
        num_query_heads: int,
        num_kv_heads: int,
        head_dim: int,
        block_size: int,
        strided_query: bool = False,
    ) -> None:
        generator = torch.Generator(device="cuda").manual_seed(7301)
        batch_size = len(context_lengths)
        max_blocks = (max(context_lengths) + block_size - 1) // block_size
        num_physical_blocks = max_blocks + batch_size + 7
        if strided_query:
            query_storage = torch.randn(
                batch_size,
                num_query_heads,
                head_dim * 2,
                device="cuda",
                dtype=dtype,
                generator=generator,
            )
            query = query_storage[..., ::2]
        else:
            query = torch.randn(
                batch_size,
                num_query_heads,
                head_dim,
                device="cuda",
                dtype=dtype,
                generator=generator,
            )
        k_cache = torch.randn(
            num_physical_blocks,
            block_size,
            num_kv_heads,
            head_dim,
            device="cuda",
            dtype=dtype,
            generator=generator,
        )
        v_cache = torch.randn(
            num_physical_blocks,
            block_size,
            num_kv_heads,
            head_dim,
            device="cuda",
            dtype=dtype,
            generator=generator,
        )
        # Modular strides yield non-monotonic page order and deliberate page
        # sharing across rows while keeping every used ID valid.
        rows = []
        for request in range(batch_size):
            rows.append(
                [
                    (logical_block * 7 + request * 3) % num_physical_blocks
                    for logical_block in range(max_blocks)
                ]
            )
        if batch_size > 1:
            rows[1][0] = rows[0][0]
        block_tables = torch.tensor(rows, device="cuda", dtype=torch.int32)
        lengths = torch.tensor(context_lengths, device="cuda", dtype=torch.int32)
        scale = 1 / math.sqrt(head_dim)

        expected = paged_decode_attention_reference(
            query, k_cache, v_cache, block_tables, lengths, scale
        )
        actual = paged_decode_attention(
            query, k_cache, v_cache, block_tables, lengths, scale
        )
        torch.cuda.synchronize()

        if dtype == torch.float32:
            atol, rtol = 3e-4, 3e-4
        else:
            atol, rtol = 3e-2, 3e-2
        self.assertTrue(
            torch.allclose(actual, expected, atol=atol, rtol=rtol),
            msg=(
                f"dtype={dtype}, max error="
                f"{(actual.float() - expected.float()).abs().max().item()}"
            ),
        )

    def test_fragmented_shared_pages_gqa_and_partial_blocks(self):
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                self._compare_kernel(
                    dtype=dtype,
                    context_lengths=[1, 19, 63, 131],
                    num_query_heads=8,
                    num_kv_heads=2,
                    head_dim=64,
                    block_size=16,
                )

    def test_long_context_large_head_and_strided_query(self):
        self._compare_kernel(
            dtype=torch.float16,
            context_lengths=[7, 257, 513],
            num_query_heads=12,
            num_kv_heads=3,
            head_dim=128,
            block_size=16,
            strided_query=True,
        )

    def test_target_qwen_geometry_at_context_limits(self):
        self._compare_kernel(
            dtype=torch.bfloat16,
            context_lengths=[15, 4095, 5120],
            num_query_heads=32,
            num_kv_heads=4,
            head_dim=128,
            block_size=16,
        )

    def test_kernel_rejects_wrong_metadata_dtype(self):
        query = torch.zeros(1, 2, 8, device="cuda")
        cache = torch.zeros(1, 4, 1, 8, device="cuda")
        with self.assertRaisesRegex(ValueError, "block_tables must use torch.int32"):
            paged_decode_attention(
                query,
                cache,
                cache,
                torch.zeros(1, 1, device="cuda", dtype=torch.int64),
                torch.ones(1, device="cuda", dtype=torch.int32),
                1.0,
            )

    def test_kernel_rejects_a_too_small_known_max_context_length(self):
        query = torch.zeros(1, 2, 8, device="cuda")
        cache = torch.zeros(2, 4, 1, 8, device="cuda")
        with self.assertRaisesRegex(ValueError, "shorter than an actual"):
            paged_decode_attention(
                query,
                cache,
                cache,
                torch.tensor([[0, 1]], device="cuda", dtype=torch.int32),
                torch.tensor([5], device="cuda", dtype=torch.int32),
                1.0,
                max_context_length=4,
            )


if __name__ == "__main__":
    unittest.main()
