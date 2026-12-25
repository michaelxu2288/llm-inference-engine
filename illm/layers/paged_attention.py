"""Paged KV-cache attention helpers.

The cache layout is ``[physical_blocks, block_size, kv_heads, head_dim]``.
Page tables translate a request's logical block numbers into physical cache
blocks.  Consequently, a request's logical token ``t`` lives at
``cache[block_tables[request, t // block_size], t % block_size]``.

``paged_decode_attention`` is the CUDA path used for one-token decode.  It is
implemented by a custom Triton kernel and intentionally has no eager fallback:
invalid or unsupported inputs fail at the wrapper boundary. Paged prefill uses
its own Triton kernel on CUDA. Eager references are here for testing.
"""

from collections.abc import Sequence
import math

import torch
import triton
import triton.language as tl


_SUPPORTED_KERNEL_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def _validate_query_and_cache(
    query: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
) -> None:
    """Validate tensor geometry shared by eager and Triton implementations."""

    if query.ndim != 3:
        raise ValueError("query must have shape [tokens_or_batch, heads, head_dim]")
    if query.shape[0] <= 0:
        raise ValueError("query must contain at least one token")
    if k_cache.ndim != 4 or k_cache.shape != v_cache.shape:
        raise ValueError(
            "K/V caches must have matching shapes "
            "[blocks, block_size, kv_heads, head_dim]"
        )
    if k_cache.shape[0] <= 0 or k_cache.shape[1] <= 0:
        raise ValueError("the paged cache must contain non-empty physical blocks")
    if query.shape[1] <= 0 or k_cache.shape[2] <= 0 or query.shape[2] <= 0:
        raise ValueError("attention head counts and head dimension must be positive")
    if query.shape[-1] != k_cache.shape[-1]:
        raise ValueError("query and cache head dimensions must match")
    if query.shape[1] % k_cache.shape[2]:
        raise ValueError("query heads must be divisible by KV heads for GQA")
    if query.device != k_cache.device or k_cache.device != v_cache.device:
        raise ValueError("query and K/V caches must be on the same device")
    if query.dtype != k_cache.dtype or k_cache.dtype != v_cache.dtype:
        raise ValueError("query and K/V caches must have the same dtype")
    if not query.is_floating_point():
        raise ValueError("query and K/V caches must use a floating-point dtype")


def _validate_scale(scale: float) -> float:
    value = float(scale)
    if not math.isfinite(value):
        raise ValueError("attention scale must be finite")
    return value


def _validate_page_table(
    block_tables: torch.Tensor,
    sequence_lengths: torch.Tensor,
    *,
    batch_size: int,
    cache: torch.Tensor,
    require_cuda_int32: bool,
    known_max_length: int | None = None,
    validate_page_ids: bool = True,
) -> tuple[int, int]:
    """Validate page metadata and return ``(block_size, max_length)``.

    Page IDs beyond a request's used logical blocks are ignored and may use a
    sentinel such as ``-1``.  Every page ID that can actually be read is
    checked here, before either implementation indexes the cache.
    """

    if block_tables.ndim != 2 or block_tables.shape[0] != batch_size:
        raise ValueError("block_tables must have shape [batch, max_blocks]")
    if sequence_lengths.ndim != 1 or sequence_lengths.shape[0] != batch_size:
        raise ValueError("sequence_lengths must have shape [batch]")
    if block_tables.device != cache.device or sequence_lengths.device != cache.device:
        raise ValueError("page metadata and cache must be on the same device")

    if require_cuda_int32:
        if not cache.is_cuda:
            raise ValueError("paged decode requires CUDA query, cache, and metadata")
        if block_tables.dtype != torch.int32:
            raise ValueError("block_tables must use torch.int32 for the Triton kernel")
        if sequence_lengths.dtype != torch.int32:
            raise ValueError(
                "sequence_lengths must use torch.int32 for the Triton kernel"
            )
    else:
        integer_dtypes = (torch.int32, torch.int64)
        if block_tables.dtype not in integer_dtypes:
            raise ValueError("block_tables must use an integer dtype")
        if sequence_lengths.dtype not in integer_dtypes:
            raise ValueError("sequence_lengths must use an integer dtype")

    block_size = int(cache.shape[1])
    if block_tables.shape[1] == 0:
        raise ValueError("block_tables must provide at least one logical block")
    capacity = int(block_tables.shape[1]) * block_size
    if known_max_length is None:
        if bool(torch.any(sequence_lengths <= 0).item()):
            raise ValueError("every sequence length must be positive")
        if bool(torch.any(sequence_lengths > capacity).item()):
            raise ValueError("a sequence length exceeds its page-table capacity")
        max_length = int(sequence_lengths.max().item())
    else:
        max_length = int(known_max_length)
        if max_length <= 0 or max_length > capacity:
            raise ValueError("known_max_length is outside the page-table capacity")
        if validate_page_ids:
            if bool(torch.any(sequence_lengths <= 0).item()):
                raise ValueError("every sequence length must be positive")
            if bool(torch.any(sequence_lengths > max_length).item()):
                raise ValueError(
                    "known_max_length is shorter than an actual sequence length"
                )

    # Validate only entries that belong to the logical prefix of a request.
    if validate_page_ids:
        logical_blocks = torch.arange(
            block_tables.shape[1], device=block_tables.device
        ).unsqueeze(0)
        blocks_needed = torch.div(
            sequence_lengths.to(torch.int64) + block_size - 1,
            block_size,
            rounding_mode="floor",
        )
        used = logical_blocks < blocks_needed.unsqueeze(1)
        used_page_ids = block_tables[used]
        invalid = (used_page_ids < 0) | (used_page_ids >= cache.shape[0])
        if bool(torch.any(invalid).item()):
            raise ValueError("a used page-table entry is outside the physical KV cache")
    return block_size, max_length






def paged_decode_attention_reference(
    query: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_tables: torch.Tensor,
    context_lengths: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Explicit eager reference for one-token paged decode attention.

    ``query`` contains one token per request and has shape
    ``[batch, query_heads, head_dim]``.  ``context_lengths`` includes that
    current token, whose K/V row must already have been written into the paged
    cache.  Page tables may be fragmented and physical pages may be shared by
    requests.  This reference runs on either CPU or CUDA and never calls a
    fused attention operator.
    """

    _validate_query_and_cache(query, k_cache, v_cache)
    scale = _validate_scale(scale)
    _validate_page_table(
        block_tables,
        context_lengths,
        batch_size=query.shape[0],
        cache=k_cache,
        require_cuda_int32=False,
    )

    # Independent oracle for the Triton kernel.
    work_dtype = torch.float64 if query.dtype == torch.float64 else torch.float32
    block_size = k_cache.shape[1]
    kv_heads = k_cache.shape[2]
    groups = query.shape[1] // kv_heads
    outputs = []
    for request_index in range(query.shape[0]):
        length = int(context_lengths[request_index].item())
        num_blocks = (length + block_size - 1) // block_size
        pages = block_tables[request_index, :num_blocks].to(torch.int64)
        key = k_cache.index_select(0, pages).flatten(0, 1)[:length]
        value = v_cache.index_select(0, pages).flatten(0, 1)[:length]
        grouped_query = query[request_index].to(work_dtype).reshape(kv_heads, groups, 1, -1)
        grouped_key = key.to(work_dtype).transpose(0, 1).unsqueeze(1)
        grouped_value = value.to(work_dtype).transpose(0, 1).unsqueeze(1)
        scores = torch.matmul(grouped_query, grouped_key.transpose(-1, -2)) * scale
        output = torch.matmul(torch.softmax(scores, dim=-1), grouped_value)
        outputs.append(output.reshape(query.shape[1], query.shape[2]))
    return torch.stack(outputs).to(query.dtype)


@triton.jit
def _paged_decode_kernel(
    query_ptr,
    k_cache_ptr,
    v_cache_ptr,
    block_tables_ptr,
    context_lengths_ptr,
    output_ptr,
    scale,
    stride_q_batch: tl.constexpr,
    stride_q_head: tl.constexpr,
    stride_q_dim: tl.constexpr,
    stride_cache_block: tl.constexpr,
    stride_cache_token: tl.constexpr,
    stride_cache_head: tl.constexpr,
    stride_cache_dim: tl.constexpr,
    stride_v_block: tl.constexpr,
    stride_v_token: tl.constexpr,
    stride_v_head: tl.constexpr,
    stride_v_dim: tl.constexpr,
    stride_table_batch: tl.constexpr,
    stride_table_block: tl.constexpr,
    stride_o_batch: tl.constexpr,
    stride_o_head: tl.constexpr,
    stride_o_dim: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    QUERIES_PER_KV_HEAD: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    MAX_CONTEXT_LENGTH: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """One program computes one request/query-head output."""
    # The wrapper supplies a 1-D grid of batch_size * NUM_QUERY_HEADS.
    pid = tl.program_id(0)
    request = pid // NUM_QUERY_HEADS
    head = pid % NUM_QUERY_HEADS
    kv_head = head // QUERIES_PER_KV_HEAD
    length = tl.load(context_lengths_ptr + request)
    dims = tl.arange(0, BLOCK_D)
    lanes = tl.arange(0, BLOCK_N)
    dim_mask = dims < HEAD_DIM
    q_ptrs = query_ptr + request * stride_q_batch + head * stride_q_head + dims * stride_q_dim
    q = tl.load(q_ptrs, dim_mask, 0).to(tl.float32)
    table_ptr = block_tables_ptr + request * stride_table_batch
    k_base = k_cache_ptr + kv_head * stride_cache_head
    v_base = v_cache_ptr + kv_head * stride_v_head
    maximum = -float("inf")
    denominator = 0.0
    numerator = tl.zeros((BLOCK_D,), tl.float32)
    for start in range(0, length, BLOCK_N):
        tokens = start + lanes
        token_mask = tokens < length
        pages = tl.load(table_ptr + (tokens // BLOCK_SIZE) * stride_table_block, token_mask, 0)
        offsets = tokens % BLOCK_SIZE
        mask = token_mask[:, None] & dim_mask[None, :]
        k_ptrs = (k_base + pages[:, None] * stride_cache_block
                  + offsets[:, None] * stride_cache_token + dims[None, :] * stride_cache_dim)
        k = tl.load(k_ptrs, mask, 0).to(tl.float32)
        scores = tl.sum(k * q[None, :], 1) * scale
        scores = tl.where(token_mask, scores, -float("inf"))
        new_maximum = tl.maximum(maximum, tl.max(scores, 0))
        correction = tl.exp(maximum - new_maximum)
        probabilities = tl.exp(scores - new_maximum)
        v_ptrs = (v_base + pages[:, None] * stride_v_block
                  + offsets[:, None] * stride_v_token + dims[None, :] * stride_v_dim)
        v = tl.load(v_ptrs, mask, 0).to(tl.float32)
        numerator = numerator * correction + tl.sum(probabilities[:, None] * v, 0)
        denominator = denominator * correction + tl.sum(probabilities, 0)
        maximum = new_maximum
    o_ptrs = output_ptr + request * stride_o_batch + head * stride_o_head + dims * stride_o_dim
    tl.store(o_ptrs, numerator / denominator, dim_mask)


def paged_decode_attention(
    query: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_tables: torch.Tensor,
    context_lengths: torch.Tensor,
    scale: float,
    *,
    max_context_length: int | None = None,
    validate_page_ids: bool = True,
) -> torch.Tensor:
    """Run one-token paged decode with a custom Triton CUDA kernel.

    All tensors must be CUDA tensors.  Page tables and lengths must be
    ``torch.int32``; Q/K/V must share one of FP16, BF16, or FP32.  The kernel
    computes scores, tiled online softmax, and the value reduction in FP32,
    supports grouped-query attention, and follows each request's page table
    independently. ``max_context_length`` and ``validate_page_ids=False`` let
    the model runner reuse host-validated metadata without synchronizing once
    per layer. Direct callers should keep the strict defaults. Unsupported
    inputs raise an exception instead of silently selecting an eager path.
    """

    _validate_query_and_cache(query, k_cache, v_cache)
    scale = _validate_scale(scale)
    block_size, max_context_length = _validate_page_table(
        block_tables,
        context_lengths,
        batch_size=query.shape[0],
        cache=k_cache,
        require_cuda_int32=True,
        known_max_length=max_context_length,
        validate_page_ids=validate_page_ids,
    )
    if query.dtype not in _SUPPORTED_KERNEL_DTYPES:
        raise ValueError("the Triton kernel supports FP16, BF16, and FP32 only")
    head_dim = int(query.shape[-1])
    if head_dim > 256:
        raise ValueError("the Triton kernel supports head_dim <= 256")

    output = torch.empty_like(query)
    block_n = 32
    block_d = triton.next_power_of_2(head_dim)
    # Specialize by power-of-two buckets instead of compiling a new kernel at
    # every 32-token decode boundary. This keeps one running request to
    # O(log(max_model_len)) variants while masking the unused tail lanes.
    rounded_context_length = max(block_n, triton.next_power_of_2(max_context_length))
    num_query_heads = int(query.shape[1])
    queries_per_kv_head = num_query_heads // int(k_cache.shape[2])
    num_warps = 4 if block_d <= 64 else 8

    _paged_decode_kernel[  # pyright: ignore[reportIndexIssue]
        (query.shape[0] * num_query_heads,)
    ](
        query,
        k_cache,
        v_cache,
        block_tables,
        context_lengths,
        output,
        scale,
        query.stride(0),
        query.stride(1),
        query.stride(2),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        k_cache.stride(3),
        v_cache.stride(0),
        v_cache.stride(1),
        v_cache.stride(2),
        v_cache.stride(3),
        block_tables.stride(0),
        block_tables.stride(1),
        output.stride(0),
        output.stride(1),
        output.stride(2),
        NUM_QUERY_HEADS=num_query_heads,
        QUERIES_PER_KV_HEAD=queries_per_kv_head,
        BLOCK_SIZE=block_size,
        HEAD_DIM=head_dim,
        MAX_CONTEXT_LENGTH=rounded_context_length,
        BLOCK_N=block_n,
        BLOCK_D=block_d,
        num_warps=num_warps,  # pyright: ignore[reportCallIssue]
        num_stages=2,  # pyright: ignore[reportCallIssue]
    )
    return output


@triton.jit
def _split_attention_kernel(
    query_ptr,
    k_cache_ptr,
    v_cache_ptr,
    block_tables_ptr,
    context_lengths_ptr,
    slice_value_ptr,
    slice_score_ptr,
    slice_weight_ptr,
    scale,
    stride_q_batch: tl.constexpr,
    stride_q_head: tl.constexpr,
    stride_q_dim: tl.constexpr,
    stride_cache_block: tl.constexpr,
    stride_cache_token: tl.constexpr,
    stride_cache_head: tl.constexpr,
    stride_cache_dim: tl.constexpr,
    stride_table_batch: tl.constexpr,
    stride_table_block: tl.constexpr,
    QUERY_HEADS: tl.constexpr,
    QUERIES_PER_KV_HEAD: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    SPLIT_TOKENS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    split = tl.program_id(1)
    request = row // QUERY_HEADS
    query_head = row % QUERY_HEADS
    kv_head = query_head // QUERIES_PER_KV_HEAD
    context_length = tl.load(context_lengths_ptr + request)
    slice_start = split * SPLIT_TOKENS
    slice_end = tl.minimum(slice_start + SPLIT_TOKENS, context_length)

    dims = tl.arange(0, BLOCK_D)
    dim_mask = dims < HEAD_DIM
    query_offset = request * stride_q_batch + query_head * stride_q_head
    query = tl.load(query_ptr + query_offset + dims * stride_q_dim, dim_mask, 0).to(tl.float32)
    table_ptr = block_tables_ptr + request * stride_table_batch

    best_score = -float("inf")
    weight_sum = 0.0
    value_sum = tl.zeros((BLOCK_D,), tl.float32)
    for start in range(slice_start, slice_end, BLOCK_N):
        tokens = start + tl.arange(0, BLOCK_N)
        token_mask = tokens < slice_end
        mask = token_mask[:, None] & dim_mask[None, :]
        pages = tl.load(table_ptr + (tokens // BLOCK_SIZE) * stride_table_block, token_mask, 0)
        token_offset = pages * stride_cache_block + (tokens % BLOCK_SIZE) * stride_cache_token
        cache_offset = token_offset[:, None] + kv_head * stride_cache_head + dims[None, :] * stride_cache_dim
        key = tl.load(k_cache_ptr + cache_offset, mask, 0).to(tl.float32)
        value = tl.load(v_cache_ptr + cache_offset, mask, 0).to(tl.float32)

        scores = tl.sum(key * query[None, :], 1) * scale
        scores = tl.where(token_mask, scores, -float("inf"))
        new_best = tl.maximum(best_score, tl.max(scores, 0))
        rescale = tl.exp(best_score - new_best)
        weights = tl.exp(scores - new_best)
        value_sum = value_sum * rescale + tl.sum(weights[:, None] * value, 0)
        weight_sum = weight_sum * rescale + tl.sum(weights, 0)
        best_score = new_best

    slot = row * NUM_SPLITS + split
    tl.store(slice_score_ptr + slot, best_score)
    tl.store(slice_weight_ptr + slot, weight_sum)
    tl.store(slice_value_ptr + slot * BLOCK_D + dims, value_sum, dim_mask)


@triton.jit
def _merge_slices_kernel(
    slice_value_ptr,
    slice_score_ptr,
    slice_weight_ptr,
    output_ptr,
    stride_o_batch: tl.constexpr,
    stride_o_head: tl.constexpr,
    stride_o_dim: tl.constexpr,
    QUERY_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    request = row // QUERY_HEADS
    query_head = row % QUERY_HEADS
    splits = tl.arange(0, BLOCK_S)
    dims = tl.arange(0, BLOCK_D)
    split_mask = splits < NUM_SPLITS
    dim_mask = dims < HEAD_DIM
    slots = row * NUM_SPLITS + splits

    best_scores = tl.load(slice_score_ptr + slots, split_mask, -float("inf"))
    weight_sums = tl.load(slice_weight_ptr + slots, split_mask, 0.0)
    value_ptrs = slice_value_ptr + slots[:, None] * BLOCK_D + dims[None, :]
    value_sums = tl.load(value_ptrs, split_mask[:, None] & dim_mask[None, :], 0.0)
    rescale = tl.exp(best_scores - tl.max(best_scores, 0))
    weight_sum = tl.sum(weight_sums * rescale, 0)
    value_sum = tl.sum(value_sums * rescale[:, None], 0)

    output_offset = request * stride_o_batch + query_head * stride_o_head
    tl.store(output_ptr + output_offset + dims * stride_o_dim, value_sum / weight_sum, dim_mask)


def paged_decode_attention_split(
    query, k_cache, v_cache, block_tables, context_lengths, scale, split_tokens, max_context_length,
):
    batch_size, query_heads, head_dim = query.shape
    _, block_size, kv_heads, _ = k_cache.shape
    num_rows = batch_size * query_heads
    num_splits = triton.cdiv(triton.next_power_of_2(max_context_length), split_tokens)
    block_d = triton.next_power_of_2(head_dim)
    num_slots = num_rows * num_splits
    slice_value = torch.empty(num_slots, block_d, dtype=torch.float32, device=query.device)
    slice_score = torch.empty(num_slots, dtype=torch.float32, device=query.device)
    slice_weight = torch.empty(num_slots, dtype=torch.float32, device=query.device)
    output = torch.empty_like(query)
    _split_attention_kernel[(num_rows, num_splits)](
        query,
        k_cache,
        v_cache,
        block_tables,
        context_lengths,
        slice_value,
        slice_score,
        slice_weight,
        float(scale),
        *query.stride(),
        *k_cache.stride(),
        *block_tables.stride(),
        QUERY_HEADS=query_heads,
        QUERIES_PER_KV_HEAD=query_heads // kv_heads,
        BLOCK_SIZE=block_size,
        HEAD_DIM=head_dim,
        SPLIT_TOKENS=split_tokens,
        NUM_SPLITS=num_splits,
        BLOCK_N=32,
        BLOCK_D=block_d,
        num_warps=8,
        num_stages=2,
    )
    _merge_slices_kernel[(num_rows,)](
        slice_value,
        slice_score,
        slice_weight,
        output,
        *output.stride(),
        QUERY_HEADS=query_heads,
        HEAD_DIM=head_dim,
        NUM_SPLITS=num_splits,
        BLOCK_S=triton.next_power_of_2(num_splits),
        BLOCK_D=block_d,
        num_warps=4,
    )
    return output


def _validate_prefill_inputs(
    query: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_tables: torch.Tensor,
    query_lengths: Sequence[int],
    sequence_lengths: Sequence[int],
    scale: float,
    *,
    validate_page_ids: bool = True,
):
    """Shared validation for the Triton path and independent oracle."""

    _validate_query_and_cache(query, k_cache, v_cache)
    scale = _validate_scale(scale)
    chunks = tuple(int(length) for length in query_lengths)
    totals = tuple(int(length) for length in sequence_lengths)
    if not chunks or len(chunks) != len(totals):
        raise ValueError(
            "query_lengths and sequence_lengths must describe the same batch"
        )
    if any(length <= 0 for length in chunks):
        raise ValueError("every prefill query chunk must be non-empty")
    if any(total < chunk for chunk, total in zip(chunks, totals)):
        raise ValueError("a total sequence length cannot be shorter than its chunk")
    if sum(chunks) != query.shape[0]:
        raise ValueError("query_lengths do not match the packed query token count")
    if block_tables.shape[0] != len(chunks):
        raise ValueError("page metadata must contain one row per query chunk")

    if validate_page_ids:
        length_tensor = torch.tensor(
            totals, dtype=torch.int64, device=block_tables.device
        )
        _validate_page_table(
            block_tables,
            length_tensor,
            batch_size=len(chunks),
            cache=k_cache,
            require_cuda_int32=False,
        )
    else:
        if block_tables.ndim != 2 or block_tables.shape[0] != len(chunks):
            raise ValueError("block_tables must have shape [batch, max_blocks]")
        if block_tables.device != k_cache.device:
            raise ValueError("page metadata and cache must be on the same device")
        if block_tables.dtype not in (torch.int32, torch.int64):
            raise ValueError("block_tables must use an integer dtype")
        capacity = int(block_tables.shape[1]) * int(k_cache.shape[1])
        if max(totals) > capacity:
            raise ValueError("a sequence length exceeds its page-table capacity")

    return chunks, totals, scale


def paged_prefill_attention_reference(
    query, k_cache, v_cache, block_tables, query_lengths, sequence_lengths, scale,
    *, validate_page_ids=True,
):
    """Eager oracle, using FP32 arithmetic for reduced-precision inputs."""
    chunks, totals, scale = _validate_prefill_inputs(
        query, k_cache, v_cache, block_tables, query_lengths, sequence_lengths,
        scale, validate_page_ids=validate_page_ids,
    )
    output_dtype = query.dtype
    work_dtype = torch.float64 if query.dtype == torch.float64 else torch.float32
    query, k_cache, v_cache = (tensor.to(work_dtype) for tensor in (query, k_cache, v_cache))
    outputs = []
    query_start = 0
    block_size = k_cache.shape[1]
    kv_heads = k_cache.shape[2]
    groups = query.shape[1] // kv_heads
    for index, (q, n) in enumerate(zip(chunks, totals)):
        pages = block_tables[index, :(n + block_size - 1) // block_size].to(torch.int64)
        key = k_cache.index_select(0, pages).flatten(0, 1)[:n]
        value = v_cache.index_select(0, pages).flatten(0, 1)[:n]
        request_query = query[query_start:query_start + q].transpose(0, 1)
        grouped_query = request_query.reshape(kv_heads, groups, q, -1)
        grouped_key = key.transpose(0, 1).unsqueeze(1)
        grouped_value = value.transpose(0, 1).unsqueeze(1)
        scores = torch.matmul(grouped_query, grouped_key.transpose(-1, -2)) * scale
        query_positions = torch.arange(n - q, n, device=query.device)
        key_positions = torch.arange(n, device=query.device)
        scores.masked_fill_(key_positions[None, :] > query_positions[:, None], float('-inf'))
        softmax_dtype = torch.float32 if scores.dtype in (torch.float16, torch.bfloat16) else scores.dtype
        probabilities = torch.softmax(scores.to(softmax_dtype), dim=-1).to(query.dtype)
        output = torch.matmul(probabilities, grouped_value)
        outputs.append(output.reshape(query.shape[1], q, query.shape[2]).transpose(0, 1))
        query_start += q
    return torch.cat(outputs, dim=0).to(output_dtype)


def paged_prefill_attention(
    query: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor,
    block_tables: torch.Tensor, query_lengths: Sequence[int],
    sequence_lengths: Sequence[int], scale: float, *, validate_page_ids=True,
    query_start_loc: torch.Tensor | None = None,
    context_lengths: torch.Tensor | None = None,
) -> torch.Tensor:
    """Prefill: Triton on CUDA; eager oracle for CPU component checks.

    Query rows occupy absolute positions n-q through n-1. The engine passes
    device metadata prepared once by the runner; direct callers may omit it.
    CUDA never calls the eager oracle or gathers a contiguous K/V history.
    """
    chunks, totals, scale = _validate_prefill_inputs(
        query, k_cache, v_cache, block_tables, query_lengths, sequence_lengths,
        scale, validate_page_ids=validate_page_ids,
    )
    if not query.is_cuda:
        return paged_prefill_attention_reference(
            query, k_cache, v_cache, block_tables, chunks, totals, scale,
            validate_page_ids=validate_page_ids,
        )
    if query.dtype not in _SUPPORTED_KERNEL_DTYPES or query.shape[-1] > 256:
        raise ValueError("Triton prefill requires FP16/BF16/FP32 and head_dim <= 256")
    starts = [0]
    for length in chunks:
        starts.append(starts[-1] + length)
    if query_start_loc is None:
        query_start_loc = torch.tensor(starts, dtype=torch.int32, device=query.device)
    if context_lengths is None:
        context_lengths = torch.tensor(totals, dtype=torch.int32, device=query.device)
    for tensor, expected in ((query_start_loc, starts), (context_lengths, totals)):
        if (tensor.shape != (len(expected),) or tensor.dtype != torch.int32
                or tensor.device != query.device or not tensor.is_contiguous()):
            raise ValueError("prefill metadata must be contiguous int32 CUDA vectors")
        if validate_page_ids and tensor.tolist() != list(expected):
            raise ValueError("device prefill metadata differs from host lengths")
    from illm.layers.attention_examples import launch_paged_prefill
    return launch_paged_prefill(query, k_cache, v_cache, block_tables,
                                query_start_loc, context_lengths, max(chunks), scale)


__all__ = [
    "paged_decode_attention",
    "paged_decode_attention_reference",
    "paged_decode_attention_split",
    "paged_prefill_attention",
    "paged_prefill_attention_reference",
]
