from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

import torch


@dataclass(slots=True, frozen=True)
class Context:
    """Metadata shared by all model layers during one prefill or decode call."""

    # True for prefill; False for decode.
    is_prefill: bool

    # One flattened physical KV-cache destination for each input token, stored
    # as an int32 CUDA tensor. For physical block b and offset o, the address is
    # b * block_size + o. Both prefill and decode require this field.
    slot_mapping: torch.Tensor | None = None

    # Prefill only: packed-input row indices whose chunks complete a prompt and
    # therefore need logits/sampling. Intermediate chunks are intentionally not
    # projected or sampled. This is an int64 CUDA tensor and may be empty.
    sample_indices: torch.Tensor | None = None

    # Padded physical block tables in batch order, stored as an int32 CUDA
    # tensor [batch, max_blocks_per_sequence]. Unused entries contain -1.
    block_tables: torch.Tensor | None = None

    # Total valid KV length after this call's writes, stored as an int32 CUDA
    # tensor with one element per request. Decode PagedAttention consumes this
    # directly so no layer performs a host/device metadata transfer.
    context_lengths: torch.Tensor | None = None

    # Prefill packed offsets [0, q0, q0+q1, ...], int32 CUDA [batch+1].
    # Built once by the runner and reused by all Triton prefill layers.
    query_start_loc: torch.Tensor | None = None

    # Host metadata reused by the paged-prefill wrapper. query_lengths is
    # the number of input rows contributed by each request; sequence_lengths is
    # the total valid KV length after those rows are written.
    query_lengths: tuple[int, ...] = ()
    sequence_lengths: tuple[int, ...] = ()
    decode_split_tokens: int = 0


_CURRENT_CONTEXT: ContextVar[Context | None] = ContextVar(
    "illm_current_context",
    default=None,
)


def get_context() -> Context:
    """Return the context scoped to the current model call."""
    context = _CURRENT_CONTEXT.get()
    if context is None:
        raise RuntimeError("no active model-call context")
    return context


@contextmanager
def use_context(context: Context) -> Generator[Context, None, None]:
    """Make ``context`` visible during one model call, then restore its caller."""
    token = _CURRENT_CONTEXT.set(context)
    try:
        yield context
    finally:
        _CURRENT_CONTEXT.reset(token)
