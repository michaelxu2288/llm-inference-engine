import statistics
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from illm.layers.paged_attention import (
    paged_decode_attention,
    paged_decode_attention_reference,
    paged_decode_attention_split,
)


def time_cuda(kernel):
    for _ in range(10):
        kernel()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    start.record()
    for _ in range(50):
        kernel()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / 50


def run_case(batch, context):
    blocks = context // 16
    query = torch.randn(batch, 32, 128, dtype=torch.bfloat16, device="cuda")
    k_cache = torch.randn(batch * blocks, 16, 4, 128, dtype=torch.bfloat16, device="cuda")
    v_cache = torch.randn_like(k_cache)
    tables = torch.randperm(batch * blocks, device="cuda").reshape(batch, blocks).int()
    lengths = torch.full((batch,), context, dtype=torch.int32, device="cuda")
    inputs = (query, k_cache, v_cache, tables, lengths, 128 ** -0.5)

    def paged():
        return paged_decode_attention(*inputs, max_context_length=context, validate_page_ids=False)

    def split():
        return paged_decode_attention_split(*inputs, 256, context)

    reference = paged_decode_attention_reference(*inputs)
    assert torch.allclose(paged(), reference, atol=2e-2, rtol=2e-2)
    assert torch.allclose(split(), reference, atol=2e-2, rtol=2e-2)
    return time_cuda(paged), time_cuda(split)


times = {}
for _ in range(5):
    for batch in [1, 2, 4, 8, 16]:
        for context in [128, 1024, 2048, 4096, 5120]:
            paged_ms, split_ms = run_case(batch, context)
            paged_times, split_times = times.setdefault((batch, context), ([], []))
            paged_times.append(paged_ms)
            split_times.append(split_ms)

print("batch context paged_ms split_ms speedup")
for (batch, context), (paged_times, split_times) in times.items():
    paged_ms = statistics.median(paged_times)
    split_ms = statistics.median(split_times)
    print(batch, context, round(paged_ms, 3), round(split_ms, 3), round(paged_ms / split_ms, 2))
