"""Paged KV-cache writes and attention dispatch."""

import torch
from torch import nn

from illm.layers.paged_attention import (
    paged_decode_attention,
    paged_decode_attention_split,
    paged_prefill_attention,
)
from illm.utils.context import get_context


def store_kvcache(
    key: torch.Tensor,
    value: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> None:
    """K/V writes through flat physical addresses.

    key/value: [tokens, kv_heads, head_dim].
    caches: [blocks, block_size, kv_heads, head_dim].
    slot_mapping: one integer physical row per input token.
    Run on CPU or CUDA. Write only the selected rows and return None.
    Check compatible shapes, devices, and dtypes. Input rows must have
    distinct destinations. This operation does not compute attention.
    """
    # Geometry checks. The runner supplies distinct, in-range addresses.
    if key.ndim != 3 or key.shape != value.shape:
        raise ValueError("key/value must have matching [tokens, kv_heads, head_dim] shapes")
    if k_cache.ndim != 4 or k_cache.shape != v_cache.shape or key.shape[1:] != k_cache.shape[2:]:
        raise ValueError("cache and input head shapes must match")
    if slot_mapping.ndim != 1 or slot_mapping.numel() != key.shape[0]:
        raise ValueError("slot_mapping must contain one physical address per token")
    if len({key.device, value.device, k_cache.device, v_cache.device, slot_mapping.device}) != 1:
        raise ValueError("inputs, cache, and slot_mapping must share a device")
    if len({key.dtype, value.dtype, k_cache.dtype, v_cache.dtype}) != 1:
        raise ValueError("input and cache dtypes must match")
    if slot_mapping.dtype not in (torch.int32, torch.int64):
        raise ValueError("slot_mapping must have integer dtype")
    destinations = slot_mapping.to(torch.int64)
    k_cache.view(-1, *k_cache.shape[2:]).index_copy_(0, destinations, key)
    v_cache.view(-1, *v_cache.shape[2:]).index_copy_(0, destinations, value)

class Attention(nn.Module):

    def __init__(
        self,
        num_heads,
        head_dim,
        scale,
        num_kv_heads,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scale = scale
        self.num_kv_heads = num_kv_heads
        self.k_cache = self.v_cache = torch.tensor([])

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> torch.Tensor:
        """Store new K/V, then run paged prefill or decode.

        Read the active Context. Require installed caches and phase metadata.
        Store current rows before attention so the current token is visible.
        The runner validates host page IDs: pass validate_page_ids=False.
        For decode, pass max(context.sequence_lengths) as max_context_length
        to avoid a device-to-host length read in every layer.
        """
        context = get_context()
        if self.k_cache.numel() == 0 or self.v_cache.numel() == 0:
            raise RuntimeError("attention requires initialized K/V caches")
        if context.slot_mapping is None or context.block_tables is None:
            raise RuntimeError("attention requires physical write addresses and page tables")
        if not context.is_prefill and (context.context_lengths is None or not context.sequence_lengths):
            raise RuntimeError("decode requires context lengths")
        store_kvcache(key, value, self.k_cache, self.v_cache, context.slot_mapping)
        if context.is_prefill:
            return paged_prefill_attention(
                query, self.k_cache, self.v_cache, context.block_tables,
                context.query_lengths, context.sequence_lengths, self.scale,
                validate_page_ids=False,
                query_start_loc=context.query_start_loc,
                context_lengths=context.context_lengths,
            )
        if context.decode_split_tokens > 0:
            return paged_decode_attention_split(
                query, self.k_cache, self.v_cache, context.block_tables,
                context.context_lengths, self.scale,
                context.decode_split_tokens, max(context.sequence_lengths),
            )
        return paged_decode_attention(
            query, self.k_cache, self.v_cache, context.block_tables,
            context.context_lengths, self.scale,
            max_context_length=max(context.sequence_lengths), validate_page_ids=False,
        )
