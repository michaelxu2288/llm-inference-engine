"""Triton kernels against independent dense causal attention."""

import math
import unittest

import torch

from illm.layers.attention_examples import naive_decode_attention
from illm.layers.paged_attention import paged_prefill_attention


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for Triton examples")
class AttentionExampleTests(unittest.TestCase):
    def test_paged_prefill_geometries_strides_causal_offsets_and_shared_pages(self):
        torch.manual_seed(498)
        cases = [
            (torch.float32, 5, 3, 6, 2, [1, 17, 33], [1, 35, 67]),
            (torch.float16, 64, 16, 8, 2, [31, 2, 65], [31, 66, 131]),
            (torch.bfloat16, 128, 16, 32, 4, [17, 9, 1], [4095, 5120, 16]),
            (torch.float32, 256, 32, 2, 2, [16, 33, 1], [65, 33, 129]),
        ]
        for dtype, dim, page, heads, kv_heads, chunks, totals in cases:
            with self.subTest(dtype=dtype, dim=dim):
                width = math.ceil(max(totals) / page)
                blocks = width * 3 + 5
                def rand(*shape):
                    return torch.randn(*shape, dim * 2, device="cuda", dtype=dtype)[..., ::2]
                query = rand(sum(chunks), heads)
                key, value = rand(blocks, page, kv_heads), rand(blocks, page, kv_heads)
                tables = torch.full((3, width * 2), -1, device="cuda", dtype=torch.int32)[:, ::2]
                for row, total in enumerate(totals):
                    used = math.ceil(total / page)
                    tables[row, :used] = torch.randperm(blocks, device="cuda")[:used]
                tables[1, 0] = tables[0, 0]
                expected = []
                begin = 0
                for row, (chunk, total) in enumerate(zip(chunks, totals)):
                    tokens = torch.arange(total, device="cuda")
                    ids = tables[row, tokens // page].long()
                    k = key[ids, tokens % page].float().repeat_interleave(heads // kv_heads, 1)
                    v = value[ids, tokens % page].float().repeat_interleave(heads // kv_heads, 1)
                    q = query[begin:begin + chunk].float()
                    scores = torch.einsum("qhd,khd->hqk", q, k) / math.sqrt(dim)
                    causal = tokens[None, :] <= (total - chunk + torch.arange(chunk, device="cuda"))[:, None]
                    scores.masked_fill_(~causal, -torch.inf)
                    expected.append(torch.einsum("hqk,khd->qhd", scores.softmax(-1), v).to(dtype))
                    begin += chunk
                actual = paged_prefill_attention(query, key, value, tables, chunks, totals, dim ** -0.5)
                tolerance = 3e-5 if dtype == torch.float32 else (2e-3 if dtype == torch.float16 else 2e-2)
                torch.testing.assert_close(actual, torch.cat(expected), atol=tolerance, rtol=tolerance)

    def test_naive_decode_strided_contiguous_histories(self):
        torch.manual_seed(123)
        for dtype, dim, heads, kv_heads in ((torch.float32, 5, 6, 2),
                                           (torch.float16, 64, 8, 2),
                                           (torch.bfloat16, 128, 32, 4),
                                           (torch.float32, 256, 2, 2)):
            with self.subTest(dtype=dtype, dim=dim):
                q = torch.randn(3, heads, dim * 2, device="cuda", dtype=dtype)[..., ::2]
                k = torch.randn(3, 513, kv_heads, dim * 2, device="cuda", dtype=dtype)[..., ::2]
                v = torch.randn_like(k)
                lengths = torch.tensor([1, -1, 33, -1, 513, -1], device="cuda", dtype=torch.int32)[::2]
                expected = []
                for row, count in enumerate(lengths.tolist()):
                    keys = k[row, :count].float().repeat_interleave(heads // kv_heads, 1)
                    values = v[row, :count].float().repeat_interleave(heads // kv_heads, 1)
                    scores = torch.einsum("hd,khd->hk", q[row].float(), keys) / math.sqrt(dim)
                    expected.append(torch.einsum("hk,khd->hd", scores.softmax(-1), values))
                actual = naive_decode_attention(q, k, v, lengths, dim ** -0.5)
                torch.testing.assert_close(actual, torch.stack(expected).to(dtype), atol=2e-3, rtol=2e-3)

    def test_prefill_rejects_inconsistent_device_metadata(self):
        query = torch.zeros(1, 2, 16, device="cuda")
        cache = torch.zeros(1, 16, 1, 16, device="cuda")
        tables = torch.zeros(1, 1, device="cuda", dtype=torch.int32)
        with self.assertRaisesRegex(ValueError, "differs from host"):
            paged_prefill_attention(query, cache, cache, tables, [1], [1], 1.0,
                                    query_start_loc=torch.tensor([0, 2], device="cuda", dtype=torch.int32))
