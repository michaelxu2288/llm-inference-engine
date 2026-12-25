"""Triton kernels: paged prefill and contiguous-cache decode.

The GPU arena and every physical page ID are assigned before these kernels run.
The prefill example demonstrates page translation, causal tiles and GQA. The
decode example demonstrates one-query online softmax with a contiguous history.
_paged_decode_kernel in paged_attention.py combines those ideas.
"""

import math

import torch
import triton
import triton.language as tl


@triton.jit
def _paged_prefill_kernel(
    Q, K, V, Tables, Starts, Lengths, Out, scale,
    sqt: tl.constexpr, sqh: tl.constexpr, sqd: tl.constexpr,
    skb: tl.constexpr, skt: tl.constexpr, skh: tl.constexpr, skd: tl.constexpr,
    svb: tl.constexpr, svt: tl.constexpr, svh: tl.constexpr, svd: tl.constexpr,
    stb: tl.constexpr, stp: tl.constexpr,
    sot: tl.constexpr, soh: tl.constexpr, sod: tl.constexpr,
    PAGE: tl.constexpr, GROUPS: tl.constexpr, D: tl.constexpr,
    BD: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
):
    tile, request, head = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    begin = tl.load(Starts + request)
    qlen = tl.load(Starts + request + 1) - begin
    total = tl.load(Lengths + request)
    if tile * BM >= qlen:
        return
    kv_head = head // GROUPS
    rows = tile * BM + tl.arange(0, BM)
    dims = tl.arange(0, BD)
    lanes = tl.arange(0, BN)
    q = tl.load(Q + (begin + rows[:, None]) * sqt + head * sqh + dims[None, :] * sqd,
                (rows[:, None] < qlen) & (dims[None, :] < D), 0)
    absolute_rows = total - qlen + rows
    maximum = tl.full((BM,), -float('inf'), tl.float32)
    denominator = tl.zeros((BM,), tl.float32)
    numerator = tl.zeros((BM, BD), tl.float32)
    # A query tile never needs keys beyond the end of its last causal row.
    end = tl.minimum(total, total - qlen + (tile + 1) * BM)
    for start in range(0, end, BN):
        tokens = start + lanes
        pages = tl.load(Tables + request * stb + (tokens // PAGE) * stp,
                        tokens < total, 0)
        offsets = tokens % PAGE
        k = tl.load(K + pages[None, :] * skb + offsets[None, :] * skt
                    + kv_head * skh + dims[:, None] * skd,
                    (dims[:, None] < D) & (tokens[None, :] < total), 0)
        scores = tl.dot(q, k, input_precision='ieee') * scale
        mask = (tokens[None, :] <= absolute_rows[:, None]) & (tokens[None, :] < total)
        scores = tl.where(mask, scores, -float('inf'))
        new_maximum = tl.maximum(maximum, tl.max(scores, 1))
        correction = tl.exp(maximum - new_maximum)
        probabilities = tl.exp(scores - new_maximum[:, None])
        v = tl.load(V + pages[:, None] * svb + offsets[:, None] * svt
                    + kv_head * svh + dims[None, :] * svd,
                    (tokens[:, None] < total) & (dims[None, :] < D), 0)
        numerator = numerator * correction[:, None]
        numerator += tl.dot(probabilities.to(v.dtype), v, input_precision='ieee')
        denominator = denominator * correction + tl.sum(probabilities, 1)
        maximum = new_maximum
    output = numerator / denominator[:, None]
    tl.store(Out + (begin + rows[:, None]) * sot + head * soh + dims[None, :] * sod,
             output, (rows[:, None] < qlen) & (dims[None, :] < D))


def launch_paged_prefill(query, k_cache, v_cache, block_tables, starts, lengths,
                         max_query_length, scale):
    """Launch after the public wrapper has validated geometry and host lengths."""
    output = torch.empty_like(query)
    block_m, block_n = 16, 32
    dim = query.shape[-1]
    _paged_prefill_kernel[(triton.cdiv(max_query_length, block_m),
                           block_tables.shape[0], query.shape[1])](
        query, k_cache, v_cache, block_tables, starts, lengths, output, scale,
        *query.stride(), *k_cache.stride(), *v_cache.stride(),
        *block_tables.stride(), *output.stride(),
        PAGE=k_cache.shape[1], GROUPS=query.shape[1] // k_cache.shape[2],
        D=dim, BD=max(16, triton.next_power_of_2(dim)), BM=block_m, BN=block_n,
        num_warps=4,
    )
    return output


@triton.jit
def _naive_decode_kernel(
    Q, K, V, Lengths, Out, scale,
    sqb: tl.constexpr, sqh: tl.constexpr, sqd: tl.constexpr,
    skb: tl.constexpr, skt: tl.constexpr, skh: tl.constexpr, skd: tl.constexpr,
    svb: tl.constexpr, svt: tl.constexpr, svh: tl.constexpr, svd: tl.constexpr,
    sob: tl.constexpr, soh: tl.constexpr, sod: tl.constexpr,
    slb: tl.constexpr,
    GROUPS: tl.constexpr, D: tl.constexpr, BD: tl.constexpr, BN: tl.constexpr,
):
    """One query/head per program, with no page table or history gather."""
    request, head = tl.program_id(0), tl.program_id(1)
    kv_head = head // GROUPS
    length = tl.load(Lengths + request * slb)
    dims = tl.arange(0, BD)
    lanes = tl.arange(0, BN)
    q = tl.load(Q + request * sqb + head * sqh + dims * sqd, dims < D, 0).to(tl.float32)
    maximum = -float('inf')
    denominator = 0.0
    numerator = tl.zeros((BD,), tl.float32)
    for start in range(0, length, BN):
        tokens = start + lanes
        mask = (tokens[:, None] < length) & (dims[None, :] < D)
        # Contiguous logical token addressing: no physical-page lookup here.
        k = tl.load(K + request * skb + tokens[:, None] * skt
                    + kv_head * skh + dims[None, :] * skd, mask, 0).to(tl.float32)
        scores = tl.sum(k * q[None, :], 1) * scale
        scores = tl.where(tokens < length, scores, -float('inf'))
        new_maximum = tl.maximum(maximum, tl.max(scores, 0))
        correction = tl.exp(maximum - new_maximum)
        probabilities = tl.exp(scores - new_maximum)
        v = tl.load(V + request * svb + tokens[:, None] * svt
                    + kv_head * svh + dims[None, :] * svd, mask, 0).to(tl.float32)
        numerator = numerator * correction + tl.sum(probabilities[:, None] * v, 0)
        denominator = denominator * correction + tl.sum(probabilities, 0)
        maximum = new_maximum
    tl.store(Out + request * sob + head * soh + dims * sod,
             numerator / denominator, dims < D)


def naive_decode_attention(query, key, value, context_lengths, scale):
    """Contiguous-cache Triton decode example.

    Q: [requests, query_heads, D]; K/V: [requests, capacity, kv_heads, D].
    Lengths include the current input token. Unlike the paged kernel, every
    request has its own contiguous history. Used as an example, not by serving.
    """
    from illm.layers.paged_attention import _validate_query_and_cache

    _validate_query_and_cache(query, key, value)
    if (not query.is_cuda or query.dtype not in (torch.float16, torch.bfloat16, torch.float32)
            or key.shape[0] != query.shape[0] or query.shape[-1] > 256):
        raise ValueError("naive decode requires supported CUDA tensors and matching batches")
    if (context_lengths.shape != (query.shape[0],) or context_lengths.dtype != torch.int32
            or context_lengths.device != query.device):
        raise ValueError("lengths must be int32 CUDA metadata with one entry per request")
    if bool(((context_lengths <= 0) | (context_lengths > key.shape[1])).any().item()):
        raise ValueError("length is outside the contiguous cache")
    if not math.isfinite(float(scale)):
        raise ValueError("attention scale must be finite")
    output = torch.empty_like(query)
    dim = query.shape[-1]
    _naive_decode_kernel[(query.shape[0], query.shape[1])](
        query, key, value, context_lengths, output, float(scale),
        *query.stride(), *key.stride(), *value.stride(), *output.stride(),
        context_lengths.stride(0),
        GROUPS=query.shape[1] // key.shape[2], D=dim,
        BD=triton.next_power_of_2(dim), BN=32, num_warps=4,
    )
    return output
